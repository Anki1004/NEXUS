"""Tests for core.speaker — chunking and pipeline bookkeeping (no audio)."""
import time

from config.settings import settings
from core.speaker import Speaker, _split_chunks


def test_split_chunks_first_chunk_is_short():
    text = (
        "Hello sir. This is a much longer second sentence that should not be "
        "merged into the first chunk because the first chunk must stay short "
        "for fast time-to-speech. And a third one for good measure."
    )
    chunks = _split_chunks(text)
    assert len(chunks) >= 2
    assert chunks[0] == "Hello sir."
    # Nothing is lost or reordered.
    assert " ".join(chunks) == text


def test_split_chunks_handles_hindi_danda():
    # Long enough that the danda (।) boundaries MUST be used to split.
    text = (
        "नमस्ते सर, आपका स्वागत है और सब सिस्टम पूरी तरह तैयार हैं। "
        "आज का मौसम अच्छा है और आपकी सारी रिमाइंडर्स समय पर सेट हो चुकी हैं। "
        "बैटरी भी पूरी चार्ज है और सभी प्रोवाइडर ऑनलाइन हैं। "
        "बताइए मैं आपकी क्या मदद कर सकता हूँ।"
    )
    chunks = _split_chunks(text)
    assert len(chunks) >= 2
    assert chunks[0].endswith("।")
    assert " ".join(chunks) == text


def test_split_chunks_short_text_stays_whole():
    assert _split_chunks("नमस्ते सर। सब तैयार है।") == ["नमस्ते सर। सब तैयार है।"]


def test_split_chunks_no_sentence_punctuation():
    assert _split_chunks("just one blob of text with no periods") == [
        "just one blob of text with no periods"
    ]


def _dead_speaker():
    """A Speaker whose every engine is disabled -> no sound, fast drain."""
    spk = Speaker(settings)
    spk._dead_engines = {"edge", "elevenlabs", "pyttsx3"}
    return spk


def test_pipeline_drains_with_dead_engines():
    spk = _dead_speaker()
    spk.say("one. two. three. four. five.", "en", blocking=True)
    # A blocking say() with all engines dead must complete and leave no backlog.
    assert spk.is_busy() is False
    assert spk.is_speaking() is False


def test_stop_clears_backlog():
    spk = _dead_speaker()
    for _ in range(5):
        spk.say("sentence one. sentence two. sentence three.")
    spk.stop()
    deadline = time.time() + 3.0
    while spk.is_busy() and time.time() < deadline:
        time.sleep(0.05)
    assert spk.is_busy() is False


def test_empty_say_is_noop():
    spk = _dead_speaker()
    spk.say("", blocking=True)
    spk.say(None, blocking=True)
    assert spk.is_busy() is False


def test_generation_stale_check():
    spk = _dead_speaker()
    gen_before = spk._generation
    spk.stop()
    assert spk._generation == gen_before + 1
    assert spk._stale(gen_before) is True
    assert spk._stale(spk._generation) is False
