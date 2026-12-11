"""Command line entry point: `agy-bridge`."""

from __future__ import annotations

import argparse
import logging
import os
import sys

from . import __version__
from .config import Config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="agy-bridge",
        description="OpenAI-compatible chat endpoint (for SillyTavern etc.) backed by the "
        "official Antigravity CLI (`agy acp`), running under your own login.",
    )
    p.add_argument("--host", help="bind address (default 127.0.0.1)")
    p.add_argument("--port", type=int, help="port (default 8765)")
    p.add_argument("--api-key", help="require this Bearer key on /v1/* (env AGY_BRIDGE_API_KEY)")
    p.add_argument("--agy", help="path to the agy binary (default: from PATH)")
    p.add_argument("--data-dir", help="state directory (checkpoints, workspace, logs)")
    p.add_argument("--model", help="default model id (see `agy models`)")
    p.add_argument("--show-thinking", action="store_true", help="stream thoughts as reasoning_content")
    p.add_argument("--max-concurrent", type=int, help="max simultaneous turns (default 2)")
    p.add_argument("--no-sandbox", action="store_true", help="do not pass --sandbox to agy")
    p.add_argument(
        "--allow-remote", action="store_true",
        help="allow binding to a non-loopback address (requires --api-key; for your own devices only)",
    )  # fmt: skip
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--version", action="version", version=f"agy-bridge {__version__}")
    p.add_argument(
        "--prune", metavar="DAYS", type=float,
        help="delete bridge-created agy conversations unused for DAYS days, then exit",
    )  # fmt: skip
    a = p.parse_args(argv)

    cfg = Config()
    for attr, val in (
        ("host", a.host), ("port", a.port), ("api_key", a.api_key), ("agy_path", a.agy),
        ("data_dir", a.data_dir), ("default_model", a.model), ("max_concurrent", a.max_concurrent),
    ):  # fmt: skip
        if val is not None:
            setattr(cfg, attr, val)
    cfg.show_thinking = cfg.show_thinking or a.show_thinking
    cfg.sandbox = not a.no_sandbox
    cfg.allow_remote = a.allow_remote

    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if cfg.host not in ("127.0.0.1", "localhost", "::1"):
        if not cfg.allow_remote:
            print("refusing to bind to a non-loopback address without --allow-remote", file=sys.stderr)
            return 2
        if not cfg.api_key:
            print("--allow-remote requires --api-key", file=sys.stderr)
            return 2

    from aiohttp import web

    from .engine import Engine, find_agy
    from .server import make_app

    try:
        cfg.agy_path = find_agy(cfg.agy_path or None)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    os.makedirs(cfg.data_dir, exist_ok=True)
    if a.prune is not None:
        from .prune import prune

        return prune(cfg, a.prune)
    engine = Engine(cfg)
    print(
        f"agy-bridge {__version__}: http://{cfg.host}:{cfg.port}/v1  (agy: {cfg.agy_path}, "
        f"data: {cfg.data_dir})",
        flush=True,
    )
    web.run_app(make_app(engine), host=cfg.host, port=cfg.port, print=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
