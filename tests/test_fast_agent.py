"""Tests for the fast-agent gate (_is_fast_chat) — pure logic, no LLM calls.

The gate must send conversational/no-tool queries down the fast path, and
NEVER divert a query that needs a tool (that would drop the action).
"""
from __future__ import annotations

import pytest

from core.brain import _is_fast_chat


class TestFastChatYes:
    @pytest.mark.parametrize("q", [
        "hello",
        "hi nexus",
        "kaise ho",
        "how are you doing today",
        "thanks",
        "shukriya bhai",
        "tum kaun ho",
        "who are you",
        "thik hai",
        "India ki capital kya hai",
        "2 plus 2 kitna hai",
        "ek shayari sunao",
        "motivate me",
        "good morning",
    ])
    def test_conversational_is_fast(self, q):
        assert _is_fast_chat(q) is True


class TestFastChatNo:
    @pytest.mark.parametrize("q", [
        "open chrome",
        "chrome kholo",
        "firefox band karo",
        "5 minute ka timer lagao",
        "kal 9 baje yaad dilana",
        "screen dekho",
        "play some music",
        "gaana chalao",
        "search the web for laptops",
        "mera favourite game recall karo",
        "yaad rakhna meri gaadi black hai",
        "whatsapp par message bhejo",
        "is repo me bug fix karo",
        "screenshot le lo",
        "weather batao",
        "mausam kaisa hai",
        "what time is it",
        "kitne baje hain",
        "aaj kaunsa din hai",
        "ram kitni free hai",
        "system info do",
    ])
    def test_action_is_not_fast(self, q):
        assert _is_fast_chat(q) is False

    def test_long_non_action_still_not_fast(self):
        # >12 words and no action token: fall through to the full agent so
        # anything nuanced gets the tool-capable path.
        q = "can you explain in detail how the whole thing works and why it matters so much"
        assert _is_fast_chat(q) is False

    def test_empty(self):
        assert _is_fast_chat("") is False
        assert _is_fast_chat(None) is False
