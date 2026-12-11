# agy-openai-bridge

An OpenAI-compatible chat endpoint (`/v1/chat/completions`, `/v1/models`) for
**SillyTavern** and other chat front-ends. It is backed by the **official, unmodified
Antigravity CLI** (`agy`) running under **your own login**.

The bridge never touches Antigravity credentials, tokens or network traffic. It runs
`agy acp`, the [Agent Client Protocol](https://antigravity.google/docs/cli/acp) server that
Antigravity ships for third-party front-ends, and talks to it the way an editor would.

```
SillyTavern ──OpenAI API──▶ agy-bridge ──ACP (stdio)──▶ agy acp (official binary, your login)
```

## How it works

| Chat front-end does | Bridge does (with supported agy features only) |
|---|---|
| Character card, scenario, persona, system prompt | Starts an agy conversation with a **custom agent** (`st-bridge`, no tools) and appends your system text via ACP's `systemPrompt.append` |
| Sends the whole chat every time | Matches the chat against stored checkpoints and sends **only the new message** into the native agy conversation (agy keeps its own history) |
| Swipe / regenerate | Forks the agy conversation right after the previous reply (`session/fork`) and asks again |
| Swipe back, then continue | Continues on the original branch |
| Continue | Asks the agent to continue its last message |
| Edit an old message / delete messages | Forks from the deepest matching checkpoint; anything agy hasn't seen is sent **once** as context |
| Author's note / post-history instructions | Attached to the current turn only |
| Long chats (old messages trimmed) | Still matched by the last few messages |
| `stream: true` | Streams text (and optionally thinking as `reasoning_content`) as SSE |

What agy sends to the model for the agent: your custom-agent prompt replaces the default
"You are Antigravity…" coding identity, so a fresh chat costs about **2.5k input tokens of
overhead** (about 10k with the default agent). It still includes agy's small fixed sections
(OS/workspace info, formatting guidelines).

## Requirements

- Python 3.10+
- [Antigravity CLI](https://antigravity.google/docs/install) installed and signed in once
  (`agy`, follow the login prompt). Check with `agy models`.

## Install & run

```bash
git clone https://github.com/vht24531/agy-openai-bridge
cd agy-openai-bridge
uv venv && uv pip install -e .
uv run agy-bridge                      # http://127.0.0.1:8765/v1
# (or: source .venv/bin/activate && agy-bridge, or .venv/bin/agy-bridge)
```

Options (`agy-bridge --help`):

| Flag / env | Default | |
|---|---|---|
| `--port` / `AGY_BRIDGE_PORT` | `8765` | |
| `--model` / `AGY_BRIDGE_MODEL` | `gemini-4-neon-medium` | default when the client sends none |
| `--api-key` / `AGY_BRIDGE_API_KEY` | none | require `Authorization: Bearer …` |
| `--agy` / `AGY_BRIDGE_AGY` | `agy` on PATH | path to the binary |
| `--data-dir` / `AGY_BRIDGE_DATA_DIR` | `~/.local/state/agy-openai-bridge` (`%LOCALAPPDATA%` on Windows) | checkpoints DB, agent file, logs |
| `--show-thinking` | off | stream thoughts as `reasoning_content` |
| `--max-concurrent` | `2` | simultaneous turns |
| `AGY_BRIDGE_PRUNE_SWIPES_HOURS` | `6` | auto-delete swipe branches you moved away from (0 = off) |
| `AGY_BRIDGE_PRUNE_IDLE_DAYS` | `30` | auto-delete conversations unused this long (0 = off) |
| `--prune DAYS` | | delete bridge-created agy conversations unused for DAYS days, then exit |
| `AGY_BRIDGE_DEBUG_DIR` | off | dump each parsed request + the exact text sent to agy |

## SillyTavern setup

1. **API Connections** → API: *Chat Completion* → Source: **Custom (OpenAI-compatible)**.
2. Custom Endpoint: `http://127.0.0.1:8765/v1`, API key: empty (or your `--api-key`).
3. Model: choose one from the list (e.g. `gemini-4-neon-medium`, `claude-sonnet-5-5-medium`).
4. Connect. Chat, swipe, continue and edit work as usual.

5. **Unlock Context Size and set it high** (e.g. 200k–1M). SillyTavern's default (~4k)
   makes it drop examples, lore and old messages from every request. agy's real window is
   1M (Gemini) / 1M (Claude), and the bridge only forwards what's new, so a large value
   costs nothing extra.

Tips:
- Sampler settings (temperature, top-p…) and Max Response Length are **ignored**: agy
  doesn't expose them. Ask for reply length in your prompt instead. Stop strings work.
- Switching model mid-chat works (applied per agy conversation).
- Swiping the very first reply starts a new agy conversation (there's nothing to fork from).
- Rewriting the character's reply heavily makes the bridge resend the visible chat once as
  context. Small edits (trimming, regex scripts) are matched fuzzily.

## Rules: read this

Antigravity's [FAQ](https://antigravity.google/docs/faq/) allows running the unmodified harness
through its supported interfaces (ACP front-ends, headless mode, custom agents, prompt
extensions). It forbids using Antigravity credentials outside the official runtime,
modifying or bypassing the runtime, **repurposing the harness as a raw model proxy for an
external agent loop or inference backend**, and sharing or pooling entitlements.

This project is designed to stay on the permitted side:

- It runs only the official `agy` binary, under your own login. No token access, no
  patching, no direct API calls.
- It uses only documented customization: a custom agent, `systemPrompt.append`, and
  ACP `session/new|resume|fork|prompt`.
- The agy conversation is the source of truth. The bridge never replays the full history
  every turn.
- **No tool calling**: requests with `tools`/`functions` get HTTP 400, so it can't be used
  as a backend for coding agents (Cline, Roo, …). For those, use `agy acp` in an ACP
  editor, or call `agy -p` as a tool.
- Single user: it binds to `127.0.0.1`. `--allow-remote` (your own devices only) requires
  an API key. **Do not share it with other people.**

Enforcement is automated and opaque. Using this is **at your own risk**: a violation can
suspend your Antigravity access (Google says not your broader Google account, with an
appeal path). Not affiliated with Google.

## Conversations and cleanup

One SillyTavern chat maps to one agy conversation while you move forward. Each branch point
(swipe, regenerate, edit) forks a new agy conversation that shares history up to that
point. The bridge cleans these up automatically, every 10 minutes:

- **Abandoned swipes**: a branch whose last reply lost to a newer swipe of the same
  message, unused for 6h, with nothing forked from it.
- **Idle conversations**: unused for 30 days.

Deletion uses `agy conversations clean` and only touches conversations the bridge created.

Coming back later is safe:
- **Swiping back to a pruned reply.** Its history lives on in the fork, which inherits the
  shared turns. The bridge forks from there and sends the old reply once as context.
- **A chat the bridge has never seen** (an old chat, one from another API, or one whose
  conversations were all pruned). The first request sends the visible history **once**
  as context. After that it's incremental again.

Manual: `agy-bridge --prune 14` deletes everything unused for 14 days.

## Development

```bash
uv pip install -e ".[dev]"
pytest          # uses tests/fake_agy.py, a fake `agy acp`; no account needed
ruff check . && ruff format --check .
```
