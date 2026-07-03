"""Tests for core.self_learning — parsing + a full consolidation pass."""
import json

from core.self_learning import (
    SelfLearner,
    _clean_entities,
    _clean_pairs,
    _extract_json_array,
    _extract_json_object,
)


def test_extract_json_object_plain():
    obj = _extract_json_object('{"facts": [], "summary": "s"}')
    assert obj["summary"] == "s"


def test_extract_json_object_fenced_and_prosed():
    fenced = "```json\n{\"summary\": \"ok\"}\n```"
    assert _extract_json_object(fenced)["summary"] == "ok"
    prosed = "Here you go:\n{\"summary\": \"buried\"} hope that helps!"
    assert _extract_json_object(prosed)["summary"] == "buried"
    assert _extract_json_object("no json at all") == {}
    assert _extract_json_object("") == {}


def test_extract_json_array_variants():
    assert _extract_json_array('[{"key":"a","value":"b"}]') == [{"key": "a", "value": "b"}]
    assert _extract_json_array('```json\n[1,2]\n```') == [1, 2]
    assert _extract_json_array('{"facts": [3]}') == [3]
    assert _extract_json_array("garbage") == []


def test_clean_pairs_dedupe_and_caps():
    items = [
        {"key": "user_name", "value": "Test"},
        {"key": "USER_NAME", "value": "dup is kept (different case key)"},
        {"key": "user_name", "value": "exact dup dropped"},
        {"key": "", "value": "dropped"},
        {"key": "listy", "value": [1, 2]},
        "not a dict",
    ]
    pairs = _clean_pairs(items)
    keys = [k for k, _ in pairs]
    assert "user_name" in keys and "listy" in keys
    assert keys.count("user_name") == 1
    # list values are json-encoded strings
    assert dict(pairs)["listy"] == "[1, 2]"


def test_clean_entities():
    ents = _clean_entities(
        [
            {"name": "Mummy", "type": "person", "fact": "x"},
            {"name": "mummy", "type": "person", "fact": "dup dropped"},
            {"name": "", "fact": "dropped"},
            {"no": "name"},
        ]
    )
    assert ents == [("Mummy", "person", "x")]


class FakeRouter:
    """Returns one canned consolidation reply."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        return {"content": json.dumps(self.payload)}


def test_learn_once_full_pass(tmp_memory):
    m = tmp_memory
    for i in range(3):
        m.add_turn("user", f"message number {i}")
        m.add_turn("assistant", f"reply number {i}")

    router = FakeRouter(
        {
            "facts": [{"key": "user_name", "value": "TestUser"}],
            "entities": [{"name": "Mummy", "type": "person", "fact": "evening calls"}],
            "summary": "The user tested NEXUS and everything worked well.",
        }
    )
    learner = SelfLearner(router, m)
    saved = learner.learn_once()

    assert saved == 1
    assert router.calls == 1
    assert m.recall("user_name") == "TestUser"
    assert "Mummy" in m.entities_brief()
    assert any("tested NEXUS" in e for e in m.recent_episodes(3))


def test_learn_once_skips_without_new_turns(tmp_memory):
    router = FakeRouter({"facts": [], "entities": [], "summary": ""})
    learner = SelfLearner(router, tmp_memory)
    # Fresh memory has 0 turns -> below _MIN_NEW_TURNS -> no LLM call at all.
    assert learner.learn_once() == 0
    assert router.calls == 0


def test_learn_once_never_raises_on_bad_reply(tmp_memory):
    m = tmp_memory
    for i in range(4):
        m.add_turn("user", f"m{i}")

    class BadRouter:
        def chat(self, *a, **k):
            raise RuntimeError("provider down")

    assert SelfLearner(BadRouter(), m).learn_once() == 0
