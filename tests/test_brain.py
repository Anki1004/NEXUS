"""Tests for core.brain — the agentic tool-calling loop (fake router/registry)."""
from core.brain import Brain


class FakeRegistry:
    def __init__(self):
        self.calls = []

    def select_specs(self, text):
        return [{"name": "echo"}]

    def get_specs(self):
        return [{"name": "echo"}]

    def call(self, name, args):
        self.calls.append((name, args))
        return f"echoed:{args.get('x', '')}"


class ScriptedRouter:
    """Plays back a fixed sequence of chat() replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen_messages = []

    def chat(self, messages, **kwargs):
        self.seen_messages.append([dict(m) for m in messages])
        return self.replies.pop(0)


def test_tool_loop_then_final_answer(tmp_memory):
    router = ScriptedRouter(
        [
            {"content": "", "tool_calls": [
                {"id": "1", "name": "echo", "arguments": {"x": "hi"}}]},
            {"content": "All done, sir.", "tool_calls": []},
        ]
    )
    registry = FakeRegistry()
    brain = Brain(router, registry, tmp_memory)
    brain._fast_enabled = False

    reply = brain.handle("say hi via the tool", "en")

    assert reply == "All done, sir."
    assert registry.calls == [("echo", {"x": "hi"})]
    # Both turns persisted to memory.
    hist = tmp_memory.history(2)
    assert hist[0]["content"] == "say hi via the tool"
    assert hist[1]["content"] == "All done, sir."
    # The tool result went back to the model as a 'tool' message.
    final_messages = router.seen_messages[-1]
    assert any(m.get("role") == "tool" and "echoed:hi" in str(m.get("content"))
               for m in final_messages)


def test_empty_reply_falls_back_to_tool_output(tmp_memory):
    router = ScriptedRouter(
        [
            {"content": "", "tool_calls": [
                {"id": "1", "name": "echo", "arguments": {"x": "data"}}]},
            {"content": "", "tool_calls": []},   # provider returns empty summary
        ]
    )
    brain = Brain(router, FakeRegistry(), tmp_memory)
    brain._fast_enabled = False
    assert brain.handle("fetch data", "en") == "echoed:data"


def test_router_crash_gives_graceful_reply(tmp_memory):
    class CrashRouter:
        def chat(self, *a, **k):
            raise RuntimeError("all providers down")

    brain = Brain(CrashRouter(), FakeRegistry(), tmp_memory)
    brain._fast_enabled = False
    reply = brain.handle("hello", "en")
    assert "wrong" in reply.lower()


def test_memory_context_injected(tmp_memory):
    tmp_memory.remember("user_name", "TestUser")
    tmp_memory.upsert_entity("Mummy", "person", "evening calls")
    tmp_memory.add_episode("Yesterday we built the HUD together.")

    router = ScriptedRouter([{"content": "ok", "tool_calls": []}])
    brain = Brain(router, FakeRegistry(), tmp_memory)
    brain._fast_enabled = False
    brain.handle("hello", "en")

    sys_text = " ".join(
        str(m.get("content")) for m in router.seen_messages[0]
        if m.get("role") == "system"
    )
    assert "user_name=TestUser" in sys_text
    assert "Mummy" in sys_text
    assert "HUD" in sys_text


def test_empty_input_short_circuits(tmp_memory):
    router = ScriptedRouter([])          # must never be called
    brain = Brain(router, FakeRegistry(), tmp_memory)
    brain._fast_enabled = False
    assert brain.handle("   ", "en") == ""
    assert router.seen_messages == []
