"""Configuration (CLI flags > environment > defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_AGENT_PROMPT = """\
You are a creative writing and roleplay partner inside a chat application such as \
SillyTavern. You write the replies of the character(s) and/or narrator described in the \
scenario instructions that follow, and you continue the story with the user.

- Stay in character and in the story's voice. Do not describe yourself as an AI, a \
coding assistant or Antigravity unless the scenario asks for it.
- Never use tools, files, terminals, browsers or artifacts; just write the reply.
- Write only your own reply: do not write the user's actions, dialogue or thoughts unless \
the instructions allow it, and do not add labels such as "Assistant:" or the character \
name in front of the reply.
- Follow the scenario's formatting conventions (e.g. *actions* in asterisks, quotes for \
speech) and its length and style preferences.
- Text between <instructions_for_this_reply> tags is guidance from the chat application \
for the next reply only; follow it but never mention it. <conversation_so_far> blocks \
contain earlier chat history you have not seen yet; treat them as having already \
happened. <context_update> blocks change the scenario notes from that point on.
"""


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"AGY_BRIDGE_{name}", default)


def default_data_dir() -> str:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "agy-openai-bridge")
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "agy-openai-bridge")


@dataclass
class Config:
    host: str = field(default_factory=lambda: _env("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(_env("PORT", "8765")))
    api_key: str | None = field(default_factory=lambda: _env("API_KEY"))
    agy_path: str = field(default_factory=lambda: _env("AGY", "") or "")
    data_dir: str = field(default_factory=lambda: _env("DATA_DIR") or default_data_dir())
    default_model: str = field(default_factory=lambda: _env("MODEL", "gemini-4-neon-medium"))
    agy_cmd: list[str] = field(default_factory=list)  # overrides [agy_path] (tests, wrappers)
    agent_name: str = "st-bridge"
    agent_prompt: str = DEFAULT_AGENT_PROMPT
    show_thinking: bool = field(default_factory=lambda: _env("SHOW_THINKING", "0") == "1")
    sandbox: bool = True
    max_concurrent: int = field(default_factory=lambda: int(_env("MAX_CONCURRENT", "2")))
    idle_close_seconds: int = 1800
    fuzzy_ratio: float = 0.9
    ctx_similarity: float = 0.5
    allow_remote: bool = False
    # automatic cleanup of agy conversations created by the bridge (0 disables)
    prune_swipes_hours: float = field(default_factory=lambda: float(_env("PRUNE_SWIPES_HOURS", "6")))
    prune_idle_days: float = field(default_factory=lambda: float(_env("PRUNE_IDLE_DAYS", "30")))
    debug_dir: str | None = field(default_factory=lambda: _env("DEBUG_DIR"))  # dumps parsed turns
