"""A tiny fake `agy acp` server for tests.

Implements initialize, session/new|resume|fork|prompt|set_model|close|cancel with
per-turn message ids. Replies deterministically: "echo(<n>): <last line of prompt>".
Writes a JSON log of every request to $FAKE_AGY_LOG so tests can assert on what the
bridge actually sent to agy.
"""

import json
import os
import sys
import uuid

LOG = os.environ.get("FAKE_AGY_LOG")
COUNTER = [0]
sessions = {}  # sid -> {"turns": [prompt_text,...], "system": str}


def log(obj):
    if LOG:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    if sys.argv[1:3] == ["conversations", "clean"]:
        log({"cmd": sys.argv[1:]})
        return
    if sys.argv[1:2] == ["models"]:
        print("fake-model-low\tFake (Low)\nfake-model-high\tFake (High)")
        return
    for line in sys.stdin:
        msg = json.loads(line)
        log(msg)
        m, rid, p = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if rid is None:
            continue
        if m == "initialize":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"protocolVersion": 1, "agentInfo": {"version": "fake"}},
                }
            )
        elif m == "session/new":
            sid = str(uuid.uuid4())
            meta = (p.get("_meta") or {}).get("antigravity", {}).get("systemPrompt", {})
            sessions[sid] = {"turns": [], "system": meta.get("append", "")}
            send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": sid}})
        elif m == "session/resume":
            sid = p["sessionId"]
            if sid not in sessions:
                sessions[sid] = {"turns": ["<resumed>"], "system": ""}
            send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": sid}})
        elif m == "session/fork":
            src = sessions[p["sessionId"]]
            mid = p["_meta"]["jetbrains"]["air"]["fork"]["messageId"]
            n = int(mid.split("-")[1])
            sid = str(uuid.uuid4())
            sessions[sid] = {"turns": src["turns"][:n], "system": src["system"]}
            send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": sid}})
        elif m == "session/prompt":
            sid = p["sessionId"]
            s = sessions[sid]
            text = "".join(b.get("text", "") for b in p["prompt"] if b.get("type") == "text")
            s["turns"].append(text)
            n = len(s["turns"])
            last = text.strip().splitlines()[-1] if text.strip() else ""
            if "SLOW_TEST" in text:
                import time

                time.sleep(0.3)
            if "QUOTA_TEST" in text or os.environ.get("FAKE_AGY_QUOTA"):
                notice = "\n⚠ Individual quota reached. Resets in 2h.\n"
                send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {
                    "sessionUpdate": "agent_message_chunk", "messageId": f"step-{n}",
                    "content": {"type": "text", "text": notice}}}})  # fmt: skip
                send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
                continue
            COUNTER[0] += 1
            reply = f"echo({n}): {last}" + (
                f" variant {COUNTER[0]} " + str(uuid.uuid4()) * 2 if os.environ.get("FAKE_AGY_UNIQUE") else ""
            )
            for chunk in (reply[: len(reply) // 2], reply[len(reply) // 2 :]):
                send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {
                    "sessionUpdate": "agent_message_chunk", "messageId": f"step-{n}",
                    "content": {"type": "text", "text": chunk}}}})  # fmt: skip
            usage = {"inputTokens": 10 * n, "outputTokens": 5, "cachedReadTokens": 1, "thoughtTokens": 2}
            send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn", "usage": usage}})
        elif m in ("session/set_model", "session/close", "session/set_config_option"):
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        else:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "nope"}})


if __name__ == "__main__":
    main()
