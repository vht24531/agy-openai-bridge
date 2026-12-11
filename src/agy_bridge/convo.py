"""Turn OpenAI chat-completion requests into incremental turns of a native agy conversation.

SillyTavern (and most chat UIs) resend the whole chat on every request. agy keeps its
own conversation state, so the bridge never replays the full history: it finds the
deepest stored checkpoint whose visible dialogue matches the request and sends only
what is new since then. Swipes, edits and branches become forks of earlier checkpoints.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

ROOT_KEY = "root"


@dataclass
class Msg:
    role: str  # "user" | "assistant"
    text: str
    name: str | None = None
    images: list[dict] = field(default_factory=list)  # ACP image blocks


@dataclass
class Parsed:
    base_system: str  # leading system messages (card, persona, scenario, lore...)
    dialogue: list[Msg]  # user/assistant messages in order
    notes: list[str]  # system messages after the dialogue started (author's note, jailbreak)


class RequestError(ValueError):
    """Client request that the bridge cannot or will not serve (maps to HTTP 400)."""


# --------------------------------------------------------------------------- parsing
def _content_to_text_and_images(content: Any) -> tuple[str, list[dict]]:
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        raise RequestError("message content must be a string or a list of parts")
    texts: list[str] = []
    images: list[dict] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        t = part.get("type")
        if t == "text":
            texts.append(str(part.get("text", "")))
        elif t == "image_url":
            url = (part.get("image_url") or {}).get("url", "")
            m = re.match(r"data:(image/[\w.+-]+);base64,(.*)", url, re.S)
            if m:
                images.append({"type": "image", "mimeType": m.group(1), "data": m.group(2)})
            else:
                texts.append("[image omitted: only inline base64 images are supported]")
        # other part types (audio, files) are ignored on purpose
    return "\n".join(texts), images


def parse_messages(messages: list[dict]) -> Parsed:
    if not messages:
        raise RequestError("messages must not be empty")
    base: list[str] = []
    dialogue: list[Msg] = []
    notes: list[str] = []
    for m in messages:
        role = m.get("role")
        if role in ("tool", "function") or m.get("tool_calls") or m.get("function_call"):
            raise RequestError(
                "tool/function calling is not supported: Antigravity may not be used as a "
                "model backend for an external agent loop"
            )
        text, images = _content_to_text_and_images(m.get("content"))
        if role in ("system", "developer"):
            if not text.strip():
                continue
            (notes if dialogue else base).append(text.strip())
        elif role in ("user", "assistant"):
            dialogue.append(Msg(role, text, m.get("name") or None, images))
        else:
            raise RequestError(f"unsupported message role: {role!r}")
    if not dialogue:
        # A system-only request (e.g. a connection test): treat the last system text as user.
        if not base:
            raise RequestError("no user message")
        dialogue.append(Msg("user", base.pop()))
    # de-duplicate notes, keep order
    seen: set[str] = set()
    uniq = [n for n in notes if not (n in seen or seen.add(n))]
    return Parsed("\n\n".join(base), dialogue, uniq)


# --------------------------------------------------------------------------- hashing
_NAME_PREFIX = re.compile(r"^[^\n:]{1,40}:\s+")
_WS = re.compile(r"\s+")


def norm(msg: Msg) -> str:
    t = _WS.sub(" ", msg.text).strip()
    if msg.role == "assistant":
        # SillyTavern may prefix replies with "Char: " depending on settings; strip one
        # leading name label symmetrically so stored and resent replies still match.
        t = _NAME_PREFIX.sub("", t, count=1)
    return t


def chain_keys(dialogue: list[Msg]) -> list[str]:
    """keys[i] identifies the visible state after the first i dialogue messages."""
    keys = [ROOT_KEY]
    for m in dialogue:
        h = hashlib.sha256()
        h.update(keys[-1].encode())
        h.update(b"\x00" + m.role.encode() + b"\x00")
        h.update(norm(m).encode())
        keys.append(h.hexdigest()[:32])
    return keys


TAIL_LEN = 4


def tail_key(dialogue: list[Msg], end: int) -> str | None:
    """Hash of the TAIL_LEN messages ending at dialogue[end-1] (independent of older history).

    Lets a checkpoint be found again after the client dropped the oldest messages to fit
    its context window (SillyTavern does this on long chats).
    """
    if end < TAIL_LEN:
        return None
    h = hashlib.sha256(b"tail")
    for m in dialogue[end - TAIL_LEN : end]:
        h.update(b"\x00" + m.role.encode() + b"\x00" + norm(m).encode())
    return h.hexdigest()[:32]


# --------------------------------------------------------------------------- context
def paragraphs(text: str) -> list[str]:
    """Split system context into order-independent units (non-empty lines, de-duplicated).

    Lines, not paragraphs: SillyTavern re-orders example dialogues inside one block
    between requests, which must not look like a changed scenario.
    """
    out, seen = [], set()
    for line in (text or "").splitlines():
        line = _WS.sub(" ", line).strip()
        if line and line not in seen:
            seen.add(line)
            out.append(line)
    return out


def similarity(stored: list[str], cur: list[str]) -> float:
    """How much the system context still matches (0..1, character-weighted).

    Uses the better of both directions so that blocks being *added* (example dialogues
    appearing later) or *dropped* (lore trimmed for budget) do not count as a different
    scenario, while swapping the character card does.
    """

    def covered(a: list[str], b: list[str]) -> float:
        total = sum(len(p) for p in a)
        if not total:
            return 1.0
        bs = set(b)
        return sum(len(p) for p in a if p in bs) / total

    if not stored or not cur:
        return 1.0 if stored == cur else 0.0
    return max(covered(stored, cur), covered(cur, stored))


def context_update(prev: list[str], cur: list[str]) -> str:
    """Describe how the system context changed since the checkpoint.

    Removals are ignored on purpose: chat front-ends routinely drop example dialogues,
    lore entries and similar optional blocks when the context budget gets tight, which
    does not mean they stopped applying.
    """
    prev_set = set(prev)
    added = [p for p in cur if p not in prev_set]
    if not added:
        return ""
    body = "\n".join(added)
    return (
        "<context_update>\nThe following scenario/character notes are now also in effect:"
        f"\n\n{body}\n</context_update>"
    )


def _clip(s: str, n: int) -> str:
    s = _WS.sub(" ", s).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


# --------------------------------------------------------------------------- prompt text
def _label(m: Msg) -> str:
    return m.name or ("you" if m.role == "assistant" else "user")


def format_turn(
    missed: list[Msg],
    current: Msg | None,
    notes: list[str],
    ctx_update: str = "",
    continue_last: bool = False,
) -> str:
    """Build the text of one agy user turn.

    missed: dialogue messages the agy conversation has not seen yet (sent once).
    current: the new user message (None when continuing the last assistant message).
    """
    parts: list[str] = []
    if ctx_update:
        parts.append(ctx_update)
    if missed:
        lines = [
            "<conversation_so_far>",
            "Earlier messages of this chat that you have not seen yet, oldest first. "
            "Messages labelled 'you' were written by you.",
        ]
        for m in missed:
            lines.append(f"[{_label(m)}]: {m.text.strip()}")
        lines.append("</conversation_so_far>")
        parts.append("\n\n".join(lines))
    if current is not None:
        parts.append(current.text.strip() if missed or ctx_update else current.text)
    if continue_last:
        parts.append(
            "(OOC: Continue your last message exactly where it stopped. Output only the "
            "continuation text, without repeating anything already written.)"
        )
    if notes:
        joined = "\n\n".join(notes)
        parts.append(f"<instructions_for_this_reply>\n{joined}\n</instructions_for_this_reply>")
    return "\n\n".join(p for p in parts if p)


# --------------------------------------------------------------------------- stop strings
class StopFilter:
    """Streaming-safe truncation at OpenAI `stop` sequences."""

    def __init__(self, stops: list[str] | None):
        self.stops = [s for s in (stops or []) if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buf = ""
        self.stopped = False

    def feed(self, text: str) -> str:
        if self.stopped:
            return ""
        if not self.stops:
            return text
        self.buf += text
        idx = min((i for i in (self.buf.find(s) for s in self.stops) if i >= 0), default=-1)
        if idx >= 0:
            out, self.buf, self.stopped = self.buf[:idx], "", True
            return out
        if len(self.buf) > self.hold:
            out, self.buf = self.buf[: len(self.buf) - self.hold], self.buf[len(self.buf) - self.hold :]
            return out
        return ""

    def flush(self) -> str:
        out, self.buf = ("" if self.stopped else self.buf), ""
        return out


# --------------------------------------------------------------------------- long recaps
# agy truncates a single user turn at roughly 190 KB ("<truncated N bytes>"), dropping the
# end of the message. Recaps larger than this are imported over several turns instead.
MAX_TURN_BYTES = 150_000


def _bytes(s: str) -> int:
    return len(s.encode("utf-8"))


def _split_text(text: str, limit: int) -> list[str]:
    """Split one oversized message on line/space boundaries into <= limit-byte pieces."""
    pieces, cur = [], ""
    for line in text.splitlines(keepends=True):
        while _bytes(line) > limit:
            cut = line[: limit // 4]
            sp = cut.rfind(" ")
            cut = cut[: sp + 1] if sp > 0 else cut
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(cut)
            line = line[len(cut) :]
        if _bytes(cur) + _bytes(line) > limit:
            pieces.append(cur)
            cur = ""
        cur += line
    if cur:
        pieces.append(cur)
    return pieces


def recap_parts(missed: list[Msg], limit: int = MAX_TURN_BYTES) -> list[str]:
    """Group missed messages into history-import turns that each fit under `limit` bytes."""
    lines: list[str] = []
    for m in missed:
        line = f"[{_label(m)}]: {m.text.strip()}"
        if _bytes(line) > limit - 2000:
            for j, piece in enumerate(_split_text(line, limit - 2000)):
                lines.append(piece if j == 0 else f"[{_label(m)}, continued]: {piece}")
        else:
            lines.append(line)
    groups: list[list[str]] = [[]]
    size = 0
    for line in lines:
        if groups[-1] and size + _bytes(line) > limit - 2000:
            groups.append([])
            size = 0
        groups[-1].append(line)
        size += _bytes(line) + 2
    n = len(groups)
    return [
        f'<conversation_so_far part="{i + 1}/{n}">\n\n'
        + "\n\n".join(g)
        + "\n</conversation_so_far>\n\n"
        + f"(Chat history import, part {i + 1} of {n}: earlier messages of this chat, oldest first; "
        "messages labelled 'you' were written by you. Do not continue the story yet; reply only: ok)"
        for i, g in enumerate(groups)
    ]


def needs_split(missed: list[Msg], current: Msg | None, notes: list[str], ctx_update: str) -> bool:
    total = sum(_bytes(m.text) + 20 for m in missed)
    total += _bytes(current.text) if current else 0
    total += sum(_bytes(n) for n in notes) + _bytes(ctx_update)
    return total > MAX_TURN_BYTES
