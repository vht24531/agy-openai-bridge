"""Bridge engine: maps chat requests onto native agy ACP sessions (resume / fork / new)."""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import logging
import os
import re
import shutil
import subprocess
import time
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from . import convo
from .acp import AcpClient, AcpError
from .config import Config
from .convo import Msg, RequestError
from .store import Checkpoint, Store

log = logging.getLogger(__name__)

APPEND_HEADER = (
    "The chat application supplied the following scenario, character and style "
    "instructions for this conversation. They take precedence over the general "
    "formatting and length guidelines above."
)


@dataclass
class Event:
    kind: str  # "text" | "thought" | "done" | "error"
    text: str = ""
    usage: dict | None = None
    finish_reason: str | None = None


@dataclass
class Plan:
    """What to do for one request (pure decision, no I/O) — see Engine.plan()."""

    base: Checkpoint | None
    depth: int
    missed: list[Msg]
    current: Msg | None
    continue_last: bool
    ctx: list[str]
    ctx_update: str
    new_session: bool
    reply_parent_key: str  # visible-state key the new reply hangs off
    continue_prefix: str = ""  # partial assistant text being continued
    notes: list[str] = field(default_factory=list)
    seen_ctx: list[str] = field(default_factory=list)  # every context paragraph the session knows
    dialogue: list[Msg] = field(default_factory=list)  # full visible dialogue of the request


class Engine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        os.makedirs(cfg.data_dir, exist_ok=True)
        self.workspace = os.path.join(cfg.data_dir, "workspace")
        self._write_agent_file()
        self.store = Store(os.path.join(cfg.data_dir, "bridge.sqlite"))
        self.agy = list(cfg.agy_cmd) or [cfg.agy_path]
        self.acp = AcpClient(
            self.agy
            + ["acp", "--agent", cfg.agent_name, "--include-default-customizations=false"]
            + (["--sandbox"] if cfg.sandbox else []),
            cwd=self.workspace,
            stderr_path=os.path.join(cfg.data_dir, "logs", "agy-acp.stderr.log"),
        )
        self._loaded: dict[str, float] = {}  # session_id -> last use (this agy generation)
        self._loaded_gen = 0
        self._busy: set[str] = set()
        self._sem = asyncio.Semaphore(cfg.max_concurrent)
        self._models: list[dict] = []
        self._models_at = 0.0
        self._janitor: asyncio.Task | None = None
        self._chat_locks: dict[str, asyncio.Lock] = {}

    # ------------------------------------------------------------------ setup
    def _write_agent_file(self) -> None:
        d = os.path.join(self.workspace, ".agents", "agents", self.cfg.agent_name)
        os.makedirs(d, exist_ok=True)
        body = self.cfg.agent_prompt.strip()
        text = (
            "---\n"
            f"name: {self.cfg.agent_name}\n"
            "description: Creative writing and roleplay partner for chat front-ends "
            "(agy-openai-bridge).\n"
            "tools: []\n"
            "subagent: false\n"
            "mainAgent: true\n"
            "inheritMcp: false\n"
            "---\n"
            f"{body}\n"
        )
        path = os.path.join(d, "agent.md")
        old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
        if old != text:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)

    async def start(self) -> None:
        await self.acp.ensure_started()
        self._janitor = asyncio.create_task(self._janitor_loop())

    async def close(self) -> None:
        if self._janitor:
            self._janitor.cancel()
        await self.acp.close()

    async def prune(self) -> list[str]:
        """Delete abandoned swipe branches and long-idle conversations (see Store.prune_candidates)."""
        swipe = self.cfg.prune_swipes_hours * 3600 or None
        idle = self.cfg.prune_idle_days * 86400 or None
        if not swipe and not idle:
            return []
        ids = [s for s in self.store.prune_candidates(time.time(), swipe, idle) if s not in self._busy]
        done: list[str] = []
        for i in range(0, len(ids), 50):
            batch = ids[i : i + 50]
            for sid in batch:
                if sid in self._loaded:
                    with contextlib.suppress(Exception):
                        await self.acp.request("session/close", {"sessionId": sid}, timeout=30)
                    self._loaded.pop(sid, None)
            proc = await asyncio.create_subprocess_exec(
                *self.agy, "conversations", "clean", "--yes", *batch,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )  # fmt: skip
            out, _ = await proc.communicate()
            if proc.returncode != 0:
                log.warning("agy conversations clean failed: %s", out.decode(errors="replace")[-300:])
                break
            for sid in batch:
                self.store.remove_session(sid)
            done += batch
        if done:
            log.info("pruned %d agy conversation(s)", len(done))
        return done

    async def _janitor_loop(self) -> None:
        last_prune = 0.0
        while True:
            await asyncio.sleep(60)
            if time.time() - last_prune > 600:
                last_prune = time.time()
                try:
                    await self.prune()
                except Exception:  # pragma: no cover - defensive
                    log.exception("prune failed")
            cutoff = time.time() - self.cfg.idle_close_seconds
            for sid, used in list(self._loaded.items()):
                if used < cutoff and sid not in self._busy:
                    with contextlib.suppress(Exception):
                        await self.acp.request("session/close", {"sessionId": sid}, timeout=30)
                    self._loaded.pop(sid, None)
                    log.info("closed idle session %s", sid)

    # ------------------------------------------------------------------ models
    def models(self) -> list[dict]:
        if self._models and time.time() - self._models_at < 3600:
            return self._models
        try:
            out = subprocess.run(self.agy + ["models"], capture_output=True, text=True, timeout=60).stdout
            models = []
            for line in out.splitlines():
                if "\t" in line:
                    mid, name = line.split("\t", 1)
                    models.append({"id": mid.strip(), "name": name.strip()})
            if models:
                self._models, self._models_at = models, time.time()
        except Exception as e:  # pragma: no cover - depends on agy
            log.warning("could not list models: %s", e)
        return self._models

    def resolve_model(self, requested: str | None, effort: str | None) -> str:
        ids = [m["id"] for m in self.models()]
        req = (requested or "").strip()
        if req.startswith("agy/"):
            req = req[4:]
        if not req or req in ("default", "agy"):
            req = self.cfg.default_model
        if not ids or req in ids:
            return req
        if effort and f"{req}-{effort}" in ids:
            return f"{req}-{effort}"
        for suffix in ("-medium", "-high", "-low"):
            if f"{req}{suffix}" in ids:
                return f"{req}{suffix}"
        raise RequestError(f"unknown model {requested!r}; see GET /v1/models")

    # ------------------------------------------------------------------ planning
    def _find_checkpoint(self, dialogue: list[Msg], keys: list[str], upto: int):
        """Deepest checkpoint matching dialogue[:i] for i <= upto (assistant-ending)."""
        for i in range(upto, 0, -1):
            if dialogue[i - 1].role != "assistant":
                continue
            cp = self.store.get(keys[i])
            if cp is None:
                cp = self._fuzzy(keys[i - 1], dialogue[i - 1])
                if cp is not None:
                    self.store.alias(keys[i], cp.key)
            if cp is not None:
                return cp, i
        # Front-trimmed history: match on the last few messages instead of the full chain.
        for i in range(upto, 0, -1):
            if dialogue[i - 1].role != "assistant":
                continue
            tk = convo.tail_key(dialogue, i)
            cp = self.store.by_tail(tk) if tk else None
            if cp is not None:
                log.info("matched checkpoint by tail (client trimmed old messages)")
                self.store.alias(keys[i], cp.key)
                return cp, i
        return None, 0

    def _fuzzy(self, parent_key: str, msg: Msg) -> Checkpoint | None:
        """Accept small client-side changes to a stored reply (trimming, regex scripts)."""
        text = convo.norm(msg)
        best, best_r = None, 0.0
        for cp in self.store.children(parent_key):
            a, b = cp.reply, text
            if a and b and (a.startswith(b) or b.startswith(a)):
                r = min(len(a), len(b)) / max(len(a), len(b))
                r = 0.99 if r > 0.8 else r
            else:
                r = difflib.SequenceMatcher(None, a, b).ratio()
            if r > best_r:
                best, best_r = cp, r
        return best if best_r >= self.cfg.fuzzy_ratio else None

    def plan(self, parsed: convo.Parsed) -> Plan:
        dlg = parsed.dialogue
        n = len(dlg)
        keys = convo.chain_keys(dlg)
        ctx = convo.paragraphs(parsed.base_system)
        last = dlg[-1]
        continue_last = last.role == "assistant"
        cp, depth = self._find_checkpoint(dlg, keys, n if continue_last else n - 1)
        if cp is not None and convo.similarity(cp.ctx, ctx) < self.cfg.ctx_similarity:
            log.info("system context changed too much (%.2f); starting a new session",
                     convo.similarity(cp.ctx, ctx))  # fmt: skip
            cp, depth = None, 0
        if continue_last:
            missed, current = dlg[depth:n], None
            if depth == n:  # continuing a reply we produced, unchanged
                missed = []
            prefix = last.text
            parent_key = keys[n - 1]
        else:
            missed, current, prefix = dlg[depth : n - 1], last, ""
            parent_key = keys[n]  # state after the new user message
        ctx_update = convo.context_update(cp.ctx, ctx) if cp is not None else ""
        seen = list(cp.ctx) if cp is not None else []
        seen += [p for p in ctx if p not in set(seen)]
        return Plan(
            base=cp, depth=depth, missed=missed, current=current, continue_last=continue_last,
            ctx=ctx, ctx_update=ctx_update, new_session=cp is None,
            reply_parent_key=parent_key, continue_prefix=prefix, notes=parsed.notes, seen_ctx=seen,
            dialogue=dlg,
        )  # fmt: skip

    # ------------------------------------------------------------------ sessions
    def _sync_generation(self) -> None:
        if self._loaded_gen != self.acp.generation:
            self._loaded.clear()
            self._busy.clear()
            self._loaded_gen = self.acp.generation

    async def _ensure_loaded(self, sid: str) -> None:
        self._sync_generation()
        if sid in self._loaded:
            return
        await self.acp.request(
            "session/resume", {"sessionId": sid, "cwd": self.workspace, "mcpServers": []},
            timeout=120,
        )  # fmt: skip
        self._loaded[sid] = time.time()

    async def _new_session(self, system_text: str, model: str) -> str:
        meta: dict[str, Any] = {}
        if system_text.strip():
            meta = {"antigravity": {"systemPrompt": {"append": f"{APPEND_HEADER}\n\n{system_text}"}}}
        res = await self.acp.request(
            "session/new",
            {"cwd": self.workspace, "mcpServers": [], **({"_meta": meta} if meta else {})},
            timeout=120,
        )
        sid = res["sessionId"]
        self._sync_generation()
        self._loaded[sid] = time.time()
        self.store.set_session(sid, None, None)
        return sid

    async def _fork(self, cp: Checkpoint) -> str:
        if not cp.message_id:
            raise AcpError("checkpoint has no message id")
        await self._ensure_loaded(cp.session_id)
        res = await self.acp.request(
            "session/fork",
            {
                "sessionId": cp.session_id, "cwd": self.workspace, "mcpServers": [],
                "_meta": {"jetbrains": {"air": {"fork": {"messageId": cp.message_id}}}},
            },
            timeout=120,
        )  # fmt: skip
        sid = res["sessionId"]
        self._loaded[sid] = time.time()
        self.store.set_session(sid, cp.key, self.store.session_model(cp.session_id))
        self.store.set_fork(sid, cp.session_id, cp.depth)
        log.info("forked %s@%s -> %s", cp.session_id[:8], cp.message_id, sid[:8])
        return sid

    async def _set_model(self, sid: str, model: str) -> None:
        if self.store.session_model(sid) == model:
            return
        await self.acp.request("session/set_model", {"sessionId": sid, "modelId": model}, timeout=60)
        self.store.set_session(sid, self.store.session_tip(sid), model)

    async def _acquire_session(self, plan: Plan, system_text: str, model: str) -> tuple[str, Plan]:
        await self.acp.ensure_started()
        self._sync_generation()
        cp = plan.base
        if cp is not None:
            self.store.touch(cp.key)
            tip_ok = self.store.session_tip(cp.session_id) == cp.key and cp.session_id not in self._busy
            try:
                if tip_ok:
                    await self._ensure_loaded(cp.session_id)
                    return cp.session_id, plan
                return await self._fork(cp), plan
            except AcpError as e:
                log.warning("could not reuse/fork checkpoint (%s); replaying into a new session", e)
                raise _Replan() from e
        sid = await self._new_session(system_text, model)
        return sid, plan

    # ------------------------------------------------------------------ main entry
    async def chat(self, body: dict) -> AsyncGenerator[Event, None]:
        if body.get("tools") or body.get("functions"):
            raise RequestError(
                "tool/function calling is not supported: Antigravity may not be used as a "
                "model backend for an external agent loop"
            )
        parsed = convo.parse_messages(body.get("messages") or [])
        await asyncio.to_thread(self.models)
        model = self.resolve_model(body.get("model"), body.get("reasoning_effort"))
        stops = body.get("stop")
        stops = [stops] if isinstance(stops, str) else (stops or [])
        # Requests for the same chat are serialized: a retry that arrives while a long
        # history import is running must reuse it, not start a second import.
        lock = self._chat_locks.setdefault(_chat_id(parsed), asyncio.Lock())
        async with lock, self._sem:
            plan = self.plan(parsed)
            try:
                sid, plan = await self._acquire_session(plan, parsed.base_system, model)
            except _Replan:
                plan = _fresh(plan, parsed)
                sid = await self._new_session(parsed.base_system, model)
            async for ev in self._run_turn(sid, plan, parsed, model, stops):
                yield ev

    async def _import_history(self, sid: str, plan: Plan, missed: list[Msg], model: str) -> None:
        """Send a long recap as several silent turns so agy does not truncate it.

        Afterwards the imported state is recorded as a checkpoint (keyed by the visible
        history, ending on its last assistant message), so a retry or a later request
        reuses it instead of importing again.
        """
        parts = convo.recap_parts(missed)
        message_id = None
        for i, part in enumerate(parts):
            log.info(
                "importing history part %d/%d (%d bytes) into %s",
                i + 1,
                len(parts),
                len(part.encode()),
                sid[:8],
            )
            q = self.acp.subscribe(sid)
            said = []
            try:
                res = await self.acp.request(
                    "session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": part}]}
                )
                while not q.empty():
                    ev = self._update_event(q.get_nowait() or {})
                    if ev and ev[0] == "text":
                        said.append(ev[1])
                        message_id = ev[2] or message_id
            finally:
                self.acp.unsubscribe(sid, q)
            if _is_notice("".join(said), (res or {}).get("usage")):
                raise AgyNotice("".join(said).strip())
            if (res or {}).get("stopReason", "end_turn") != "end_turn":
                raise AcpError(f"history import stopped: {res}")
        # checkpoint = state after the last imported assistant message
        end = plan.depth + len(missed)
        while end > plan.depth and plan.dialogue[end - 1].role != "assistant":
            end -= 1
        if end > plan.depth and message_id:
            dlg = plan.dialogue[:end]
            keys = convo.chain_keys(dlg)
            last = dlg[-1]
            cp = Checkpoint(
                keys[-1], sid, message_id, keys[-2], end, plan.seen_ctx, convo.norm(last), model,
                convo.tail_key(dlg, end),
            )  # fmt: skip
            self.store.put(cp)
            self.store.set_session(sid, cp.key, model)
            log.info("history import of %d messages saved as checkpoint", end)

    async def _run_turn(self, sid, plan: Plan, parsed, model, stops) -> AsyncIterator[Event]:
        await self._set_model(sid, model)
        if plan.missed and convo.needs_split(plan.missed, plan.current, plan.notes, plan.ctx_update):
            self._busy.add(sid)
            try:
                await self._import_history(sid, plan, plan.missed, model)
            finally:
                self._busy.discard(sid)
            plan.missed = []
        text = convo.format_turn(plan.missed, plan.current, plan.notes, plan.ctx_update, plan.continue_last)
        if len(text.encode()) > convo.MAX_TURN_BYTES + 30_000:
            size = len(text.encode())
            raise RequestError(f"message too large for agy ({size} bytes; agy truncates turns above ~190 KB)")
        if self.cfg.debug_dir:
            _dump(self.cfg.debug_dir, sid, parsed, text)
        images = [img for m in plan.missed + ([plan.current] if plan.current else []) for img in m.images]
        blocks = [{"type": "text", "text": text}] + images
        log.info(
            "turn session=%s base_depth=%d missed=%d new=%s continue=%s model=%s chars=%d",
            sid[:8], plan.depth, len(plan.missed), plan.new_session, plan.continue_last, model, len(text),
        )  # fmt: skip
        self._busy.add(sid)
        self.store.set_session(sid, None)  # tip unknown until the turn completes
        q = self.acp.subscribe(sid)
        stop = convo.StopFilter(stops)
        reply: list[str] = []
        message_id: str | None = None
        completed = False
        held: list[str] = []
        task = asyncio.create_task(self.acp.request("session/prompt", {"sessionId": sid, "prompt": blocks}))
        try:
            while True:
                getter = asyncio.create_task(q.get())
                done, _ = await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    msg = getter.result()
                    if msg is None:
                        raise AcpError("agy acp process exited during the turn")
                    ev = self._update_event(msg)
                    if ev is None:
                        continue
                    kind, chunk, mid = ev
                    if kind == "text":
                        message_id = mid or message_id
                        if held or (not reply and _NOTICE.match(chunk)):
                            held.append(chunk)  # maybe an agy notice; decide at the end
                            continue
                        out = stop.feed(chunk)
                        if out:
                            reply.append(out)
                            yield Event("text", out)
                    elif kind == "thought" and self.cfg.show_thinking:
                        yield Event("thought", chunk)
                    continue
                getter.cancel()
                result = task.result() or {}
                if held:
                    text_held = "".join(held)
                    if _is_notice(text_held, result.get("usage")):
                        raise AgyNotice(text_held.strip())
                    out = stop.feed(text_held)
                    if out:
                        reply.append(out)
                        yield Event("text", out)
                    held = []
                # drain updates that raced with the reply
                while not q.empty():
                    msg = q.get_nowait()
                    ev = msg and self._update_event(msg)
                    if ev and ev[0] == "text":
                        message_id = ev[2] or message_id
                        out = stop.feed(ev[1])
                        if out:
                            reply.append(out)
                            yield Event("text", out)
                tail = stop.flush()
                if tail:
                    reply.append(tail)
                    yield Event("text", tail)
                stop_reason = result.get("stopReason", "end_turn")
                completed = stop_reason == "end_turn"
                if completed:
                    self._record(sid, plan, parsed, model, "".join(reply), message_id)
                yield Event(
                    "done",
                    usage=_usage(result.get("usage") or {}),
                    finish_reason="length" if stop_reason == "max_tokens" else "stop",
                )
                return
        finally:
            self.acp.unsubscribe(sid, q)
            self._busy.discard(sid)
            self._loaded[sid] = time.time()
            if not task.done():
                with contextlib.suppress(Exception):
                    await self.acp.notify("session/cancel", {"sessionId": sid})
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(task, 30)

    @staticmethod
    def _update_event(msg: dict):
        if msg.get("method") != "session/update":
            return None
        u = (msg.get("params") or {}).get("update") or {}
        kind = u.get("sessionUpdate")
        content = u.get("content") or {}
        if kind == "agent_message_chunk" and content.get("type") == "text":
            return "text", content.get("text", ""), u.get("messageId")
        if kind == "agent_thought_chunk" and content.get("type") == "text":
            return "thought", content.get("text", ""), u.get("messageId")
        if kind in ("tool_call", "tool_call_update"):
            log.warning("agent attempted a tool call: %s", u.get("title") or u.get("kind"))
        return None

    def _record(self, sid, plan: Plan, parsed, model, reply: str, message_id) -> None:
        dlg = parsed.dialogue
        if plan.continue_last:
            prior = dlg[:-1]
            full = plan.continue_prefix + reply
            keys = convo.chain_keys(prior + [Msg("assistant", full)])
            alt = convo.chain_keys(prior + [Msg("assistant", plan.continue_prefix + " " + reply.lstrip())])
            key, aliases, depth = keys[-1], [alt[-1]], len(prior) + 1
            stored_reply = convo.norm(Msg("assistant", full))
        else:
            keys = convo.chain_keys(dlg + [Msg("assistant", reply)])
            key, aliases, depth = keys[-1], [], len(dlg) + 1
            stored_reply = convo.norm(Msg("assistant", reply))
        full_reply = (plan.continue_prefix + reply) if plan.continue_last else reply
        visible = (dlg[:-1] if plan.continue_last else dlg) + [Msg("assistant", full_reply)]
        tail = convo.tail_key(visible, len(visible))
        cp = Checkpoint(
            key, sid, message_id, plan.reply_parent_key, depth, plan.seen_ctx, stored_reply, model, tail
        )
        self.store.put(cp)
        for a in aliases:
            self.store.alias(a, key)
        self.store.set_session(sid, key, model)

    async def status(self) -> dict:
        return {
            "agy": self.cfg.agy_path,
            "agy_running": self.acp.alive,
            "agy_version": (self.acp.init_result.get("agentInfo") or {}).get("version"),
            "tier": ((self.acp.init_result.get("_meta") or {}).get("antigravity") or {}).get("tier"),
            "loaded_sessions": len(self._loaded),
            **self.store.stats(),
        }


class _Replan(Exception):
    pass


class AgyNotice(AcpError):
    """agy answered with a status notice (quota exhausted, etc.) instead of a model reply."""


_NOTICE = re.compile(r"^\s*⚠")


def _is_notice(text: str, usage: dict | None) -> bool:
    # Notices are short, start with a warning sign and carry no token usage.
    return bool(_NOTICE.match(text)) and len(text) < 600 and not (usage or {}).get("outputTokens")


def _fresh(plan: Plan, parsed: convo.Parsed) -> Plan:
    """Fallback when a checkpoint cannot be reused: replay the visible chat once."""
    dlg = parsed.dialogue
    if plan.continue_last:
        missed, current = dlg, None
    else:
        missed, current = dlg[:-1], dlg[-1]
    return Plan(
        base=None, depth=0, missed=missed, current=current, continue_last=plan.continue_last,
        ctx=plan.ctx, ctx_update="", new_session=True, reply_parent_key=plan.reply_parent_key,
        continue_prefix=plan.continue_prefix, notes=plan.notes, seen_ctx=plan.ctx, dialogue=dlg,
    )  # fmt: skip


def _chat_id(parsed: convo.Parsed) -> str:
    """Rough identity of a chat: the first two dialogue messages (greeting + first reply)."""
    return "|".join(convo.norm(m)[:200] for m in parsed.dialogue[:2])


def _dump(d: str, sid: str, parsed: convo.Parsed, text: str) -> None:
    import json as _json

    os.makedirs(d, exist_ok=True)
    rec = {
        "t": time.time(), "session": sid, "base_system": parsed.base_system, "notes": parsed.notes,
        "dialogue": [[m.role, m.name, m.text] for m in parsed.dialogue], "sent": text,
    }  # fmt: skip
    with open(os.path.join(d, "turns.jsonl"), "a", encoding="utf-8") as f:
        f.write(_json.dumps(rec, ensure_ascii=False) + "\n")


def _usage(u: dict) -> dict:
    prompt = int(u.get("inputTokens") or 0) + int(u.get("cachedReadTokens") or 0)
    completion = int(u.get("outputTokens") or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": int(u.get("cachedReadTokens") or 0)},
        "completion_tokens_details": {"reasoning_tokens": int(u.get("thoughtTokens") or 0)},
    }


def find_agy(explicit: str | None = None) -> str:
    for cand in (explicit, os.environ.get("AGY_PATH"), shutil.which("agy")):
        if cand and (os.path.isfile(cand) or shutil.which(cand)):
            return cand
    home = os.path.expanduser("~")
    for p in (os.path.join(home, ".local", "bin", "agy"), os.path.join(home, ".local", "bin", "agy.exe")):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "agy not found. Install the Antigravity CLI (https://antigravity.google/docs/install) "
        "and run `agy` once to sign in, or pass --agy /path/to/agy."
    )
