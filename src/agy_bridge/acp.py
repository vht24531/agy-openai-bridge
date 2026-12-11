"""Minimal async Agent Client Protocol (ACP) client for `agy acp`.

The bridge talks to the official, unmodified Antigravity CLI exclusively through its
documented ACP stdio server (JSON-RPC 2.0, one JSON object per line).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from collections.abc import Sequence
from typing import Any

log = logging.getLogger(__name__)

# Lines can carry images or long histories; the asyncio default (64 KiB) is too small.
STREAM_LIMIT = 64 * 1024 * 1024


class AcpError(Exception):
    def __init__(self, message: str, code: int | None = None, data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data


class AcpClient:
    """One `agy acp` subprocess. Thread-unsafe; use from a single event loop."""

    def __init__(
        self,
        cmd: Sequence[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        stderr_path: str | None = None,
    ):
        self.cmd = list(cmd)
        self.cwd = cwd
        self.env = env
        self.stderr_path = stderr_path
        self.proc: asyncio.subprocess.Process | None = None
        self.init_result: dict[str, Any] = {}
        self.generation = 0  # bumped on every (re)start; sessions must be resumed after
        self._next_id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._subs: dict[str, list[asyncio.Queue]] = {}
        self._reader_task: asyncio.Task | None = None
        self._write_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._stderr_file = None

    # ------------------------------------------------------------------ lifecycle
    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def ensure_started(self) -> None:
        async with self._start_lock:
            if self.alive:
                return
            await self._start()

    async def _start(self) -> None:
        if self.stderr_path:
            os.makedirs(os.path.dirname(self.stderr_path) or ".", exist_ok=True)
            self._stderr_file = open(self.stderr_path, "ab")  # noqa: SIM115
        log.info("starting %s", " ".join(self.cmd))
        self.proc = await asyncio.create_subprocess_exec(
            *self.cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self._stderr_file or asyncio.subprocess.DEVNULL,
            cwd=self.cwd,
            env=self.env,
            limit=STREAM_LIMIT,
        )
        self.generation += 1
        self._reader_task = asyncio.create_task(self._reader(self.proc))
        self.init_result = await self.request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False},
                    "terminal": False,
                },
                "clientInfo": {"name": "agy-openai-bridge", "version": _version()},
            },
            timeout=120,
        )

    async def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.returncode is None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), 15)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        if self._reader_task:
            with contextlib.suppress(Exception):
                await self._reader_task
        if self._stderr_file:
            self._stderr_file.close()
            self._stderr_file = None

    # ------------------------------------------------------------------ messaging
    async def _write(self, obj: dict) -> None:
        if not self.alive:
            raise AcpError("agy acp process is not running")
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode()
        async with self._write_lock:
            self.proc.stdin.write(data)
            await self.proc.stdin.drain()

    async def request(self, method: str, params: dict, timeout: float | None = None) -> Any:
        self._next_id += 1
        rid = self._next_id
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        try:
            await self._write({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout) if timeout else await fut
        finally:
            self._pending.pop(rid, None)

    async def notify(self, method: str, params: dict) -> None:
        await self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def subscribe(self, session_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subs.setdefault(session_id, []).append(q)
        return q

    def unsubscribe(self, session_id: str, q: asyncio.Queue) -> None:
        lst = self._subs.get(session_id, [])
        if q in lst:
            lst.remove(q)
        if not lst:
            self._subs.pop(session_id, None)

    async def _reader(self, proc: asyncio.subprocess.Process) -> None:
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    log.debug("non-JSON line from agy: %r", line[:200])
                    continue
                await self._dispatch(msg)
        except Exception:  # pragma: no cover - defensive
            log.exception("ACP reader crashed")
        finally:
            err = AcpError("agy acp process exited")
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(err)
            for qs in self._subs.values():
                for q in qs:
                    q.put_nowait(None)

    async def _dispatch(self, msg: dict) -> None:
        method = msg.get("method")
        if method is None and "id" in msg:
            fut = self._pending.get(msg["id"])
            if fut and not fut.done():
                if "error" in msg:
                    e = msg["error"] or {}
                    fut.set_exception(AcpError(e.get("message", "error"), e.get("code"), e.get("data")))
                else:
                    fut.set_result(msg.get("result"))
            return
        if method and "id" in msg:
            await self._handle_agent_request(msg)
            return
        if method:
            sid = (msg.get("params") or {}).get("sessionId")
            for q in list(self._subs.get(sid, [])):
                q.put_nowait(msg)

    async def _handle_agent_request(self, msg: dict) -> None:
        method, rid, params = msg["method"], msg["id"], msg.get("params") or {}
        if method == "session/request_permission":
            # The bridge never lets the agent act on the machine: always decline.
            options = params.get("options") or []
            reject = next((o for o in options if str(o.get("kind", "")).startswith("reject")), None)
            outcome = (
                {"outcome": "selected", "optionId": reject["optionId"]}
                if reject
                else {"outcome": "cancelled"}
            )
            log.warning("declined agent permission request: %s", _short(params))
            await self._write({"jsonrpc": "2.0", "id": rid, "result": {"outcome": outcome}})
            for q in list(self._subs.get(params.get("sessionId"), [])):
                q.put_nowait({"method": "_bridge/permission_declined", "params": params})
            return
        await self._write(
            {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32601, "message": f"client does not support {method}"},
            }
        )


def _short(obj: Any, n: int = 300) -> str:
    s = json.dumps(obj, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "…"


def _version() -> str:
    from . import __version__

    return __version__
