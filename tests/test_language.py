"""Tests for core.language — bilingual detection heuristics."""
from core.language import detect_language, is_devanagari, normalize


def test_devanagari_is_hindi():
    assert detect_language("मुंबई का मौसम बताओ") == "hi"
    assert is_devanagari("नमस्ते")


def test_plain_english():
    assert detect_language("What's the weather in Mumbai today?") == "en"
    assert not is_devanagari("hello world")


def test_romanized_hinglish():
    assert detect_language("Chrome kholo aur cricket score search karo") == "hi"
    assert detect_language("mujhe reminder lagao") == "hi"


def test_single_english_word_stays_english():
    assert detect_language("screenshot") == "en"


def test_empty_defaults_english():
    assert detect_language("") == "en"
    assert detect_language(None) == "en"


def test_normalize_collapses_whitespace():
    assert normalize("  hello   world \n") == "hello world"
    assert normalize("") == ""
