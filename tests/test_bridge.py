"""End-to-end tests against the fake `agy acp` (tests/fake_agy.py)."""

import json

from conftest import calls, make_cfg, prompts

from agy_bridge.engine import Engine
from agy_bridge.server import make_app

SYS = [{"role": "system", "content": "You are Mira.\n\nShe runs an inn."}]
GREET = {"role": "assistant", "content": "Welcome!"}


async def chat(client, messages, **kw):
    r = await client.post("/v1/chat/completions", json={"messages": messages, **kw})
    body = await r.json()
    assert r.status == 200, body
    return body["choices"][0]["message"]["content"], body


async def test_models(client):
    r = await client.get("/v1/models")
    ids = [m["id"] for m in (await r.json())["data"]]
    assert ids == ["fake-model-low", "fake-model-high"]


async def test_first_turn_creates_session_with_system_append(client, agy_log):
    text, body = await chat(client, SYS + [GREET, {"role": "user", "content": "A room please"}])
    assert text.startswith("echo(1):")
    assert body["usage"]["prompt_tokens"] == 11
    new = calls(agy_log, "session/new")
    assert len(new) == 1
    assert "You are Mira." in new[0]["params"]["_meta"]["antigravity"]["systemPrompt"]["append"]
    # greeting was never seen by agy, so it is sent once as context
    p = prompts(agy_log)[0]["params"]["prompt"][0]["text"]
    assert "<conversation_so_far>" in p and "Welcome!" in p and p.rstrip().endswith("A room please")


async def test_followup_sends_only_new_message(client, agy_log):
    u1 = {"role": "user", "content": "A room please"}
    a1, _ = await chat(client, SYS + [GREET, u1])
    u2 = {"role": "user", "content": "And a meal"}
    a2, _ = await chat(client, SYS + [GREET, u1, {"role": "assistant", "content": a1}, u2])
    assert a2.startswith("echo(2):")
    ps = prompts(agy_log)
    assert ps[1]["params"]["prompt"][0]["text"] == "And a meal"
    assert ps[1]["params"]["sessionId"] == ps[0]["params"]["sessionId"]
    assert len(calls(agy_log, "session/new")) == 1


async def test_swipe_forks_previous_checkpoint(client, agy_log):
    u1 = {"role": "user", "content": "A room please"}
    a1, _ = await chat(client, SYS + [GREET, u1])
    u2 = {"role": "user", "content": "And a meal"}
    hist = SYS + [GREET, u1, {"role": "assistant", "content": a1}, u2]
    await chat(client, hist)
    swipe, _ = await chat(client, hist)  # identical request = swipe/regenerate
    assert swipe.startswith("echo(2):")  # forked conversation has turn 1 only
    forks = calls(agy_log, "session/fork")
    assert len(forks) == 1
    assert forks[0]["params"]["_meta"]["jetbrains"]["air"]["fork"]["messageId"] == "step-1"
    assert prompts(agy_log)[-1]["params"]["prompt"][0]["text"] == "And a meal"


async def test_regenerate_first_reply_starts_fresh(client, agy_log):
    hist = SYS + [GREET, {"role": "user", "content": "hi"}]
    await chat(client, hist)
    await chat(client, hist)
    assert len(calls(agy_log, "session/new")) == 2
    assert not calls(agy_log, "session/fork")


async def test_edited_reply_fuzzy_match_keeps_session(client, agy_log):
    u1 = {"role": "user", "content": "A room please"}
    a1, _ = await chat(client, SYS + [GREET, u1])
    edited = a1 + "!"  # tiny client-side change (regex script, trimming...)
    await chat(
        client, SYS + [GREET, u1, {"role": "assistant", "content": edited}, {"role": "user", "content": "x"}]
    )
    assert len(calls(agy_log, "session/new")) == 1
    assert prompts(agy_log)[-1]["params"]["prompt"][0]["text"] == "x"


async def test_rewritten_reply_is_sent_as_missed_context(client, agy_log):
    u1 = {"role": "user", "content": "A room please"}
    await chat(client, SYS + [GREET, u1])
    hist = SYS + [GREET, u1, {"role": "assistant", "content": "Totally different text written by the user"}]
    await chat(client, hist + [{"role": "user", "content": "next"}])
    # no checkpoint matched: new session with full visible chat replayed once
    assert len(calls(agy_log, "session/new")) == 2
    assert "Totally different text" in prompts(agy_log)[-1]["params"]["prompt"][0]["text"]


async def test_continue_last_assistant_message(client, agy_log):
    u1 = {"role": "user", "content": "A room please"}
    a1, _ = await chat(client, SYS + [GREET, u1])
    await chat(client, SYS + [GREET, u1, {"role": "assistant", "content": a1}])
    p = prompts(agy_log)[-1]["params"]["prompt"][0]["text"]
    assert "Continue your last message" in p
    assert prompts(agy_log)[-1]["params"]["sessionId"] == prompts(agy_log)[0]["params"]["sessionId"]


async def test_authors_note_sent_per_turn(client, agy_log):
    msgs = SYS + [GREET, {"role": "user", "content": "go"}, {"role": "system", "content": "[AN: rain]"}]
    await chat(client, msgs)
    p = prompts(agy_log)[-1]["params"]["prompt"][0]["text"]
    assert "<instructions_for_this_reply>" in p and "[AN: rain]" in p


async def test_context_change_small_sends_update(client, agy_log):
    u1 = {"role": "user", "content": "A room please"}
    a1, _ = await chat(client, SYS + [GREET, u1])
    sys2 = [{"role": "system", "content": "You are Mira.\n\nShe runs an inn.\n\nIt is raining."}]
    await chat(
        client, sys2 + [GREET, u1, {"role": "assistant", "content": a1}, {"role": "user", "content": "x"}]
    )
    p = prompts(agy_log)[-1]["params"]["prompt"][0]["text"]
    assert "<context_update>" in p and "It is raining." in p
    assert len(calls(agy_log, "session/new")) == 1
    # sent once: the next turn with the same context does not repeat it
    a2, _ = await chat(
        client, sys2 + [GREET, u1, {"role": "assistant", "content": a1}, {"role": "user", "content": "x"}]
    )
    hist = sys2 + [GREET, u1, {"role": "assistant", "content": a1}, {"role": "user", "content": "x"}]
    await chat(client, hist + [{"role": "assistant", "content": a2}, {"role": "user", "content": "y"}])
    assert prompts(agy_log)[-1]["params"]["prompt"][0]["text"] == "y"


async def test_example_dialogue_appearing_later_does_not_reset(client, agy_log):
    # SillyTavern adds example dialogues once the chat is long enough / budget allows
    u1 = {"role": "user", "content": "A room please"}
    a1, _ = await chat(client, SYS + [GREET, u1])
    more = [{"role": "system", "content": SYS[0]["content"] + "\n\n" + "Example: " + "x" * 3000}]
    await chat(
        client, more + [GREET, u1, {"role": "assistant", "content": a1}, {"role": "user", "content": "q"}]
    )
    assert len(calls(agy_log, "session/new")) == 1


async def test_context_change_large_starts_new_session(client, agy_log):
    u1 = {"role": "user", "content": "A room please"}
    a1, _ = await chat(client, SYS + [GREET, u1])
    other = [{"role": "system", "content": "You are Grok the orc.\n\nHe forges swords."}]
    await chat(
        client, other + [GREET, u1, {"role": "assistant", "content": a1}, {"role": "user", "content": "x"}]
    )
    assert len(calls(agy_log, "session/new")) == 2


async def test_front_trimmed_history_matches_by_tail(client, agy_log):
    hist = SYS + [GREET]
    for i in range(4):
        hist.append({"role": "user", "content": f"u{i}"})
        a, _ = await chat(client, hist)
        hist.append({"role": "assistant", "content": a})
    trimmed = SYS + hist[-5:] + [{"role": "user", "content": "latest"}]
    await chat(client, trimmed)
    assert len(calls(agy_log, "session/new")) == 1
    assert prompts(agy_log)[-1]["params"]["prompt"][0]["text"] == "latest"


async def test_tools_rejected(client):
    r = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function"}]},
    )
    assert r.status == 400
    assert "not supported" in (await r.json())["error"]["message"]


async def test_unknown_model_400(client):
    r = await client.post(
        "/v1/chat/completions", json={"model": "gpt-4", "messages": [{"role": "user", "content": "x"}]}
    )
    assert r.status == 400


async def test_streaming_and_stop(client, agy_log):
    r = await client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello world"}], "stream": True, "stop": ["world"]},
    )
    assert r.status == 200
    raw = (await r.read()).decode()
    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
    assert text == "echo(1): hello "
    assert events[-1]["choices"][0]["finish_reason"] == "stop" and "usage" in events[-1]
    assert raw.rstrip().endswith("data: [DONE]")


async def test_api_key(aiohttp_client, tmp_path, agy_log):
    app = make_app(Engine(make_cfg(tmp_path, api_key="sekret")))
    c = await aiohttp_client(app)
    assert (await c.get("/v1/models")).status == 401
    assert (await c.get("/v1/models", headers={"Authorization": "Bearer sekret"})).status == 200


async def test_restart_resumes_session(aiohttp_client, tmp_path, agy_log):
    cfg = make_cfg(tmp_path)
    u1 = {"role": "user", "content": "A room please"}
    c1 = await aiohttp_client(make_app(Engine(cfg)))
    a1, _ = await chat(c1, SYS + [GREET, u1])
    await c1.close()
    c2 = await aiohttp_client(make_app(Engine(cfg)))
    await chat(c2, SYS + [GREET, u1, {"role": "assistant", "content": a1}, {"role": "user", "content": "x"}])
    assert len(calls(agy_log, "session/resume")) == 1
    assert len(calls(agy_log, "session/new")) == 1


async def test_reordered_example_dialogue_is_same_context(client, agy_log):
    ex = ["U: a?\nC: A.", "U: b?\nC: B.", "U: c?\nC: C."]
    s1 = [{"role": "system", "content": "Card text.\n\n" + "\n".join(ex)}]
    s2 = [{"role": "system", "content": "Card text.\n\n" + "\n".join(reversed(ex))}]
    u1 = {"role": "user", "content": "hi"}
    a1, _ = await chat(client, s1 + [GREET, u1])
    await chat(
        client, s2 + [GREET, u1, {"role": "assistant", "content": a1}, {"role": "user", "content": "q"}]
    )
    assert len(calls(agy_log, "session/new")) == 1
    assert prompts(agy_log)[-1]["params"]["prompt"][0]["text"] == "q"


def test_prune(tmp_path, agy_log):
    import time as _t

    from agy_bridge.prune import prune
    from agy_bridge.store import Store

    cfg = make_cfg(tmp_path)
    import os as _os

    _os.makedirs(cfg.data_dir, exist_ok=True)
    st = Store(_os.path.join(cfg.data_dir, "bridge.sqlite"))
    st.set_session("old-1", None)
    st.set_session("new-1", None)
    st.db.execute("UPDATE sessions SET used=? WHERE session_id='old-1'", (_t.time() - 30 * 86400,))
    assert prune(cfg, 14) == 0
    cmds = [json.loads(line) for line in open(agy_log, encoding="utf-8")]
    assert cmds == [{"cmd": ["conversations", "clean", "--yes", "old-1"]}]
    assert [s for s, _ in st.all_sessions()] == ["new-1"]


def _age(engine, sid, hours):
    old = _now() - hours * 3600
    engine.store.db.execute("UPDATE sessions SET used=? WHERE session_id=?", (old, sid))
    engine.store.db.execute("UPDATE checkpoints SET used=? WHERE session_id=?", (old, sid))


def _now():
    import time as _t

    return _t.time()


def _clean_cmds(agy_log):
    return [m["cmd"] for m in (json.loads(line) for line in open(agy_log, encoding="utf-8")) if "cmd" in m]


async def test_auto_prune_abandoned_swipe_and_come_back(aiohttp_client, tmp_path, agy_log, monkeypatch):
    monkeypatch.setenv("FAKE_AGY_UNIQUE", "1")
    engine = Engine(make_cfg(tmp_path))
    client = await aiohttp_client(make_app(engine))
    u1 = {"role": "user", "content": "A room please"}
    a1, _ = await chat(client, SYS + [GREET, u1])
    u2 = {"role": "user", "content": "And a meal"}
    hist = SYS + [GREET, u1, {"role": "assistant", "content": a1}, u2]
    original, _ = await chat(client, hist)
    swipe, _ = await chat(client, hist)  # fork B
    orig_sid = prompts(agy_log)[0]["params"]["sessionId"]
    fork_sid = prompts(agy_log)[-1]["params"]["sessionId"]
    assert orig_sid != fork_sid

    # nothing is pruned while fresh
    assert await engine.prune() == []
    # original branch abandoned for > 6h -> pruned
    _age(engine, orig_sid, 7)
    assert await engine.prune() == [orig_sid]
    assert _clean_cmds(agy_log) == [["conversations", "clean", "--yes", orig_sid]]

    # the swiped-to branch keeps working
    await chat(
        client, hist + [{"role": "assistant", "content": swipe}, {"role": "user", "content": "thanks"}]
    )
    assert prompts(agy_log)[-1]["params"]["sessionId"] == fork_sid
    assert prompts(agy_log)[-1]["params"]["prompt"][0]["text"] == "thanks"

    # swipe back to the pruned original reply and continue: forks the shared history
    # (inherited by the fork) and sends only the original reply once as context
    n_new = len(calls(agy_log, "session/new"))
    await chat(
        client, hist + [{"role": "assistant", "content": original}, {"role": "user", "content": "back"}]
    )
    assert len(calls(agy_log, "session/new")) == n_new
    last = prompts(agy_log)[-1]["params"]
    assert last["sessionId"] not in (orig_sid, fork_sid)
    assert original in last["prompt"][0]["text"]
    assert last["prompt"][0]["text"].rstrip().endswith("back")
    fork_call = calls(agy_log, "session/fork")[-1]["params"]
    assert fork_call["sessionId"] == fork_sid


async def test_auto_prune_keeps_live_branches(aiohttp_client, tmp_path, agy_log):
    engine = Engine(make_cfg(tmp_path))
    client = await aiohttp_client(make_app(engine))
    hist = SYS + [GREET, {"role": "user", "content": "hi"}]
    a1, _ = await chat(client, hist)
    hist += [{"role": "assistant", "content": a1}, {"role": "user", "content": "x"}]
    await chat(client, hist)
    sid = prompts(agy_log)[0]["params"]["sessionId"]
    _age(engine, sid, 24 * 10)  # old but no competing swipe -> kept (idle limit is 30 days)
    assert await engine.prune() == []
    _age(engine, sid, 24 * 31)
    assert await engine.prune() == [sid]


async def test_unknown_chat_is_replayed_once_then_incremental(client, agy_log):
    # a chat that was never sent through the bridge (or whose conversations were pruned)
    hist = SYS + [GREET]
    for i in range(3):
        hist += [{"role": "user", "content": f"old q{i}"}, {"role": "assistant", "content": f"old a{i}"}]
    hist.append({"role": "user", "content": "new question"})
    a, _ = await chat(client, hist)
    first = prompts(agy_log)[0]["params"]["prompt"][0]["text"]
    assert "<conversation_so_far>" in first and "old a2" in first and first.rstrip().endswith("new question")
    await chat(client, hist + [{"role": "assistant", "content": a}, {"role": "user", "content": "next"}])
    assert prompts(agy_log)[-1]["params"]["prompt"][0]["text"] == "next"
    assert len(calls(agy_log, "session/new")) == 1


async def test_long_unknown_chat_is_imported_in_parts(client, agy_log):
    # agy truncates single turns at ~190 KB; a big recap must be split
    filler = "lorem ipsum dolor sit amet " * 200  # ~5.4 KB per message
    hist = SYS + [GREET]
    for i in range(60):
        hist += [
            {"role": "user", "content": f"q{i} {filler}"},
            {"role": "assistant", "content": f"a{i} {filler}"},
        ]
    hist.append({"role": "user", "content": "the actual new question"})
    a, _ = await chat(client, hist)
    ps = [m["params"]["prompt"][0]["text"] for m in prompts(agy_log)]
    assert len(ps) >= 4
    assert all(len(p.encode()) <= 150_000 for p in ps)
    assert all('part="' in p and "reply only: ok" in p for p in ps[:-1])
    assert "q0 " in ps[0] and "a59 " in ps[-2]
    assert ps[-1] == "the actual new question"
    assert a.startswith(f"echo({len(ps)}):")
    # next turn is incremental, same session
    await chat(client, hist + [{"role": "assistant", "content": a}, {"role": "user", "content": "next"}])
    assert prompts(agy_log)[-1]["params"]["prompt"][0]["text"] == "next"
    assert len(calls(agy_log, "session/new")) == 1


def test_recap_parts_splits_huge_single_message():
    from agy_bridge.convo import Msg, recap_parts

    parts = recap_parts([Msg("user", ("word " * 20 + "\n") * 5000)], limit=50_000)
    assert len(parts) > 1 and all(len(p.encode()) <= 50_000 for p in parts)
    assert "[user, continued]:" in parts[1]


def _big_chat(n=60):
    filler = "lorem ipsum dolor sit amet " * 200
    hist = SYS + [GREET]
    for i in range(n):
        hist += [
            {"role": "user", "content": f"q{i} {filler}"},
            {"role": "assistant", "content": f"a{i} {filler}"},
        ]
    return hist


def _imports(agy_log):
    return [m for m in prompts(agy_log) if 'part="' in m["params"]["prompt"][0]["text"]]


async def test_concurrent_retry_does_not_import_twice(client, agy_log):
    import asyncio

    hist = _big_chat() + [{"role": "user", "content": "new question"}]
    r1, r2 = await asyncio.gather(chat(client, hist), chat(client, hist))
    n_parts = len(convo_parts(hist))
    assert len(_imports(agy_log)) == n_parts  # imported once, not twice
    assert len(calls(agy_log, "session/new")) == 1
    # the second request was served as a swipe: fork after the imported history
    assert len(calls(agy_log, "session/fork")) == 1


async def test_regenerate_after_import_reuses_it(client, agy_log):
    hist = _big_chat() + [{"role": "user", "content": "new question"}]
    await chat(client, hist)
    n = len(_imports(agy_log))
    await chat(client, hist)  # swipe / regenerate of the first reply after import
    assert len(_imports(agy_log)) == n
    assert len(calls(agy_log, "session/new")) == 1
    assert prompts(agy_log)[-1]["params"]["prompt"][0]["text"] == "new question"


def convo_parts(hist):
    from agy_bridge import convo

    parsed = convo.parse_messages(hist)
    return convo.recap_parts(parsed.dialogue[:-1])


async def test_quota_notice_is_an_error_not_a_reply(client, agy_log):
    hist = SYS + [GREET, {"role": "user", "content": "hi QUOTA_TEST"}]
    r = await client.post("/v1/chat/completions", json={"messages": hist})
    assert r.status == 429
    assert "quota" in (await r.json())["error"]["message"]
    r = await client.post("/v1/chat/completions", json={"messages": hist, "stream": True})
    raw = (await r.read()).decode()
    assert "quota" in raw and "echo(" not in raw
    # nothing was recorded as a reply: the next normal message starts cleanly
    text, _ = await chat(client, SYS + [GREET, {"role": "user", "content": "hi"}])
    assert text.startswith("echo(")


async def test_disconnect_during_import_then_retry(client, agy_log):
    import asyncio

    hist = _big_chat()
    hist[2]["content"] += " SLOW_TEST"  # each import part takes 0.3 s in the fake
    hist.append({"role": "user", "content": "new question"})
    body = {"messages": hist, "stream": True}
    try:
        await asyncio.wait_for(client.post("/v1/chat/completions", json=body), timeout=0.2)
    except asyncio.TimeoutError:
        pass  # client gave up mid-import
    text, _ = await asyncio.wait_for(chat(client, hist), timeout=30)  # retry must not hang
    assert text.startswith("echo(")
    assert len(_imports(agy_log)) == len(convo_parts(hist))  # imported once
    assert len(calls(agy_log, "session/new")) == 1
