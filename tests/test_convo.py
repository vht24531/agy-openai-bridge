import pytest

from agy_bridge import convo
from agy_bridge.convo import Msg, RequestError, StopFilter


def test_parse_splits_base_system_dialogue_and_notes():
    p = convo.parse_messages(
        [
            {"role": "system", "content": "card"},
            {"role": "system", "content": "scenario"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "yo"},
            {"role": "system", "content": "[author's note]"},
        ]
    )
    assert p.base_system == "card\n\nscenario"
    assert [m.role for m in p.dialogue] == ["assistant", "user"]
    assert p.notes == ["[author's note]"]


def test_parse_rejects_tools():
    with pytest.raises(RequestError):
        convo.parse_messages([{"role": "tool", "content": "x", "tool_call_id": "1"}])
    with pytest.raises(RequestError):
        convo.parse_messages([{"role": "assistant", "content": None, "tool_calls": [{}]}])


def test_parse_images():
    p = convo.parse_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ]
    )
    assert p.dialogue[0].text == "look"
    assert p.dialogue[0].images == [{"type": "image", "mimeType": "image/png", "data": "AAAA"}]


def test_chain_keys_ignore_whitespace_and_name_prefix():
    a = convo.chain_keys([Msg("user", "hi  there"), Msg("assistant", "Mira: hello\n")])
    b = convo.chain_keys([Msg("user", "hi there"), Msg("assistant", "hello")])
    assert a == b
    c = convo.chain_keys([Msg("user", "hi there"), Msg("assistant", "goodbye")])
    assert c[1] == a[1] and c[2] != a[2]


def test_tail_key_independent_of_old_history():
    tail = [Msg("user", "a"), Msg("assistant", "b"), Msg("user", "c"), Msg("assistant", "d")]
    full = [Msg("assistant", "greeting"), Msg("user", "old")] + tail
    assert convo.tail_key(full, len(full)) == convo.tail_key(tail, len(tail))
    assert convo.tail_key(tail[:3], 3) is None


def test_context_update():
    assert convo.context_update(["a", "b"], ["a", "b"]) == ""
    upd = convo.context_update(["a", "b"], ["a", "c"])
    assert "c" in upd and "b" not in upd  # dropped blocks are not "removed" (budget trimming)
    assert convo.context_update(["a", "b"], ["a"]) == ""


def test_similarity_weights_unseen_text():
    assert convo.similarity(["card"], ["card"]) == 1.0
    assert convo.similarity(["card", "examples"], ["card"]) == 1.0
    assert convo.similarity(["card"], ["card", "examples " * 100]) == 1.0
    assert convo.similarity(["x"], ["completely new card"]) == 0.0


def test_format_turn_plain_and_with_missed():
    assert convo.format_turn([], Msg("user", "hello"), []) == "hello"
    t = convo.format_turn([Msg("assistant", "hi", name="Mira")], Msg("user", "yo"), ["note"])
    assert "<conversation_so_far>" in t and "[Mira]: hi" in t and t.index("yo") < t.index("note")


@pytest.mark.parametrize("chunks", [["Hello END there"], ["Hel", "lo E", "ND there"], list("Hello END x")])
def test_stop_filter(chunks):
    f = StopFilter(["END"])
    out = "".join(f.feed(c) for c in chunks) + f.flush()
    assert out == "Hello "


def test_stop_filter_no_stops_passthrough():
    f = StopFilter(None)
    assert f.feed("abc") == "abc" and f.flush() == ""
