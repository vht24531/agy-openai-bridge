"""OpenAI-compatible HTTP surface (aiohttp)."""

from __future__ import annotations

import json
import logging
import secrets
import time
import uuid

from aiohttp import web

from . import __version__
from .acp import AcpError
from .convo import RequestError
from .engine import Engine

log = logging.getLogger(__name__)

ENGINE = web.AppKey("engine", Engine)
API_KEY = web.AppKey("api_key", str)

IGNORED_PARAMS = (
    "temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty",
    "repetition_penalty", "max_tokens", "max_completion_tokens", "seed", "logit_bias", "n",
)  # fmt: skip


def _err(status: int, message: str, etype: str = "invalid_request_error") -> web.Response:
    return web.json_response({"error": {"message": message, "type": etype}}, status=status)


@web.middleware
async def auth_mw(request: web.Request, handler):
    if request.method == "OPTIONS":
        return web.Response(headers=_cors())
    key = request.app[API_KEY]
    if key and request.path.startswith("/v1/"):
        got = request.headers.get("Authorization", "")
        got = got[7:] if got.lower().startswith("bearer ") else request.headers.get("x-api-key", "")
        if not secrets.compare_digest(got.strip(), key):
            return _err(401, "invalid API key", "authentication_error")
    resp = await handler(request)
    if not isinstance(resp, web.StreamResponse) or not resp.prepared:
        resp.headers.update(_cors())
    return resp


def _cors() -> dict:
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    }


async def models(request: web.Request) -> web.Response:
    eng = request.app[ENGINE]
    import asyncio

    ms = await asyncio.to_thread(eng.models)
    now = int(time.time())
    data = [{"id": m["id"], "object": "model", "created": now, "owned_by": "antigravity",
             "name": m["name"]} for m in ms]  # fmt: skip
    return web.json_response({"object": "list", "data": data})


async def health(request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "version": __version__, **await request.app[ENGINE].status()})


async def chat_completions(request: web.Request) -> web.StreamResponse:
    eng: Engine = request.app[ENGINE]
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return _err(400, "invalid JSON body")
    ignored = [p for p in IGNORED_PARAMS if body.get(p) is not None]
    if ignored:
        log.debug("ignoring unsupported sampling params: %s", ", ".join(ignored))
    stream = bool(body.get("stream"))
    cid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())
    model_name = body.get("model") or eng.cfg.default_model
    gen = eng.chat(body)
    if not stream:
        text, thoughts, usage, finish = [], [], None, "stop"
        try:
            async for ev in gen:
                if ev.kind == "text":
                    text.append(ev.text)
                elif ev.kind == "thought":
                    thoughts.append(ev.text)
                elif ev.kind == "done":
                    usage, finish = ev.usage, ev.finish_reason
        except RequestError as e:
            return _err(400, str(e))
        except AcpError as e:
            log.error("agy error: %s", e)
            return _err(502, f"agy error: {e}", "upstream_error")
        msg = {"role": "assistant", "content": "".join(text)}
        if thoughts:
            msg["reasoning_content"] = "".join(thoughts)
        return web.json_response({
            "id": cid, "object": "chat.completion", "created": created, "model": model_name,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": usage or {},
        })  # fmt: skip

    # streaming: validate before committing to a 200 response
    try:
        first = await gen.__anext__()
    except StopAsyncIteration:
        first = None
    except RequestError as e:
        return _err(400, str(e))
    except AcpError as e:
        log.error("agy error: %s", e)
        return _err(502, f"agy error: {e}", "upstream_error")
    headers = {"Content-Type": "text/event-stream", "Cache-Control": "no-cache", **_cors()}
    resp = web.StreamResponse(headers=headers)
    await resp.prepare(request)

    async def send(delta: dict, finish=None, usage=None):
        chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}  # fmt: skip
        if usage is not None:
            chunk["usage"] = usage
        await resp.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())

    async def emit(ev):
        if ev.kind == "text":
            await send({"content": ev.text})
        elif ev.kind == "thought":
            await send({"reasoning_content": ev.text})
        elif ev.kind == "done":
            await send({}, ev.finish_reason or "stop", ev.usage)

    try:
        await send({"role": "assistant", "content": ""})
        if first is not None:
            await emit(first)
        async for ev in gen:
            await emit(ev)
    except (ConnectionResetError, RuntimeError):
        log.info("client disconnected; cancelling turn")
        await gen.aclose()
        return resp
    except AcpError as e:
        log.error("agy error mid-stream: %s", e)
        await resp.write(f"data: {json.dumps({'error': {'message': str(e)}})}\n\n".encode())
    await resp.write(b"data: [DONE]\n\n")
    return resp


def make_app(engine: Engine) -> web.Application:
    app = web.Application(middlewares=[auth_mw], client_max_size=64 * 1024 * 1024)
    app[ENGINE] = engine
    app[API_KEY] = engine.cfg.api_key or ""

    async def on_startup(app):
        await engine.start()

    async def on_cleanup(app):
        await engine.close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat_completions)
    app.router.add_post("/chat/completions", chat_completions)
    app.router.add_get("/models", models)
    return app
