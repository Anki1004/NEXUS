"""Lightweight bilingual (Hindi/English) language detection helpers.

No external dependencies: uses the Devanagari Unicode range plus a set of common
romanized-Hindi tokens to decide between ``'hi'`` and ``'en'``.
"""
from __future__ import annotations

import re

# Common romanized Hindi tokens / function words.
_HINGLISH_TOKENS = {
    "kya", "kyu", "kyun", "kyon", "kaise", "kaisa", "kaisi", "kahan", "kab",
    "kaun", "kitna", "kitni", "kholo", "khol", "karo", "kar", "kardo", "bhejo",
    "bhej", "batao", "bata", "dikhao", "dikha", "suno", "sun", "chalu", "chalo",
    "band", "bandh", "abhi", "mujhe", "mera", "meri", "mere", "tum", "tumhara",
    "aap", "aapka", "hai", "hain", " hai", "nahi", "nahin", "haan", "han",
    "acha", "accha", "theek", "thik", "kuch", "kuchh", "yaar", "bhai", "jaldi",
    "thoda", "zyada", " zaroor", "samajh", "samjha", "bolo", "bol", "sunao",
    "lagao", "laga", "hata", "hatao", "wapas", "phir", "lekin", "magar", "aur",
    "ya", "matlab", "naam", "kaam", "ghar", "paani", "khana", "gaana", "gana",
    "music", "video", "search", "wala", "wali", "se", "ko", "ka", "ki", "ke",
    "mein", "par", "tha", "thi", "the", "raha", "rahi", "rahe", "hoga", "hogi",
}

_DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
_WORD_RE = re.compile(r"[a-zA-Zऀ-ॿ]+")


def is_devanagari(text: str) -> bool:
    """True if the text contains any Devanagari character."""
    if not text:
        return False
    return bool(_DEVANAGARI_RE.search(text))


def normalize(text: str) -> str:
    """Trim and collapse internal whitespace."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def detect_language(text: str) -> str:
    """Return ``'hi'`` or ``'en'`` for the given text.

    Heuristics:
      1. Any Devanagari character => Hindi.
      2. Otherwise, if a meaningful fraction of words are known romanized-Hindi
         tokens => Hindi.
      3. Default => English.
    """
    text = normalize(text)
    if not text:
        return "en"

    if is_devanagari(text):
        return "hi"

    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return "en"

    hits = sum(1 for w in words if w in _HINGLISH_TOKENS)
    # If at least 2 hindi tokens, or >=25% of words are hindi tokens, call it hi.
    if hits >= 2 or (len(words) <= 4 and hits >= 1):
        return "hi"
    if hits / max(len(words), 1) >= 0.25:
        return "hi"
    return "en"
