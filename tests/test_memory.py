"""Tests for core.memory — facts, journal, episodes and entities layers."""


def test_facts_roundtrip(tmp_memory):
    m = tmp_memory
    m.remember("user_name", "TestUser")
    m.remember("home_city", "Mumbai")
    assert m.recall("user_name") == "TestUser"
    assert m.recall("home_city") == "Mumbai"
    assert m.all_facts()["user_name"] == "TestUser"
    assert m.forget("user_name") is True
    assert m.recall("user_name") is None
    assert m.forget("user_name") is False


def test_recall_fuzzy_token_match(tmp_memory):
    m = tmp_memory
    m.remember("favorite_browser", "Chrome")
    # Token overlap should find the fact even without the exact key.
    assert m.recall("what is the favorite browser") == "Chrome"


def test_history_and_turn_count(tmp_memory):
    m = tmp_memory
    start = m.total_turns()
    m.add_turn("user", "hello")
    m.add_turn("assistant", "hi there")
    assert m.total_turns() == start + 2
    hist = m.history(2)
    assert [t["role"] for t in hist] == ["user", "assistant"]
    assert hist[1]["content"] == "hi there"
    m.clear_history()
    assert m.history(5) == []
    # Monotonic counter must NOT reset on clear.
    assert m.total_turns() == start + 2


def test_episodes(tmp_memory):
    m = tmp_memory
    m.add_episode("First session: tested the voice pipeline.")
    m.add_episode("Second session: asked about Mumbai weather.\nwith newline")
    eps = m.recent_episodes(2)
    assert len(eps) == 2
    assert "Mumbai" in eps[-1]
    assert "\n" not in eps[-1]          # newlines flattened
    assert m.recent_episodes(1)[-1] == eps[-1]


def test_entities_upsert_and_dedupe(tmp_memory):
    m = tmp_memory
    m.upsert_entity("Mummy", "person", "user calls her in the evening")
    m.upsert_entity("mummy", "person", "lives in Delhi")       # case-insensitive merge
    m.upsert_entity("Mummy", "person", "LIVES IN DELHI")        # dup fact skipped
    ents = m._load_entities()
    assert list(ents.keys()) == ["Mummy"]
    assert len(ents["Mummy"]["facts"]) == 2
    brief = m.entities_brief()
    assert "Mummy" in brief and "Delhi" in brief


def test_entity_pipe_char_sanitised(tmp_memory):
    m = tmp_memory
    m.upsert_entity("Proj X", "project", "uses a | pipe")
    ents = m._load_entities()
    # The storage format uses '|' as the fact separator, so raw pipes must be replaced.
    assert ents["Proj X"]["facts"] == ["uses a / pipe"]


def test_empty_inputs_never_raise(tmp_memory):
    m = tmp_memory
    m.remember("", "x")
    m.add_episode("")
    m.upsert_entity("", "person", "fact")
    m.add_turn("user", "")
    assert m.recall("") is None
