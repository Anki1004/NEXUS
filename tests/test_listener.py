"""Tests for the wake-word matcher in core.listener (pure logic, no audio)."""
from __future__ import annotations

import pytest

from core.listener import _edit_distance, matches_wake, split_wake_command


class TestEditDistance:
    def test_identical(self):
        assert _edit_distance("nexus", "nexus") == 0

    def test_single_substitution(self):
        assert _edit_distance("nexis", "nexus") == 1

    def test_single_insertion(self):
        assert _edit_distance("nexuss", "nexus") == 1

    def test_far_apart_shortcuts_to_big(self):
        assert _edit_distance("annexes", "nexus") >= 2


class TestMatchesWake:
    @pytest.mark.parametrize("heard", [
        "nexus",
        "Nexus.",
        "NEXUS!",
        "ok nexus please",
        "hey nexus",
        "nexis",          # classic whisper mis-hearing
        "nexes",
        "next us",        # split into two tokens
        "necks us",
        "nexos",          # near-miss, edit distance 1
        "lexus",          # classic STT mis-hearing (also aliased in the HUD)
        "नेक्सस",          # Devanagari transcription
    ])
    def test_wakes_on_variants(self, heard):
        assert matches_wake(heard, "nexus") is True

    @pytest.mark.parametrize("heard", [
        "",
        "hello there",
        "annexes",            # contains the letters but is a different word
        "what's next",        # "next" alone must not wake
        "us too",             # "us" alone must not wake
        "connexions",         # letters overlap but distance > 1
        "play some music for me",
    ])
    def test_does_not_wake_on_other_speech(self, heard):
        assert matches_wake(heard, "nexus") is False

    def test_none_and_empty_wake(self):
        assert matches_wake(None, "nexus") is False
        assert matches_wake("nexus", "") is False

    def test_custom_wake_word_plain_match(self):
        assert matches_wake("okay computer, lights on", "computer") is True
        assert matches_wake("hello there", "computer") is False

    def test_custom_wake_word_near_miss(self):
        # no built-in variants for custom words, but ED<=1 still applies
        assert matches_wake("computor", "computer") is True


class TestSplitWakeCommand:
    def test_wake_plus_command(self):
        assert split_wake_command("nexus open chrome", "nexus") == "open chrome"

    def test_hey_variant_plus_command(self):
        assert split_wake_command("hey nexus what's the time", "nexus") == "what's the time"

    def test_mis_hearing_plus_command(self):
        assert split_wake_command("nexis chrome kholo", "nexus") == "chrome kholo"

    def test_bare_wake_returns_empty(self):
        assert split_wake_command("nexus", "nexus") == ""
        assert split_wake_command("Nexus.", "nexus") == ""

    def test_no_wake_returns_none(self):
        assert split_wake_command("open chrome", "nexus") is None

    def test_punctuation_stripped(self):
        assert split_wake_command("Nexus, open Chrome!", "nexus") == "open Chrome"
