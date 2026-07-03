"""Thread-safe, pipelined, interruptible text-to-speech for NEXUS v5.

Engines (chosen by ``settings.TTS_ENGINE``, each falling back to the next):

* ``edge``       - Microsoft Edge neural voices via ``edge-tts`` (free, natural,
                   Hindi + English, needs internet). Default.
* ``elevenlabs`` - ElevenLabs REST API (needs key).
* ``pyttsx3``    - offline SAPI voices (always the last resort).

Design: two worker threads form a pipeline. ``say()`` splits text into sentence
chunks and puts them on a text queue; the SYNTH thread converts each chunk to
PCM (network TTS) and pushes it to a small audio queue; the PLAYBACK thread
plays PCM through sounddevice in ~50 ms blocks. Because synthesis of chunk N+1
overlaps playback of chunk N, the first words are heard quickly even for long
replies, and ``stop()`` can cut speech within ~50 ms (true barge-in support).

A monotonically increasing *generation* counter makes ``stop()`` race-free:
stopping bumps the generation and every queued/in-flight item from an older
generation is discarded instead of played.
"""
from __future__ import annotations

import io
import queue
import re
import threading
import time

from core.logger import get_logger

_PCM_QUEUE_SIZE = 3      # synth may run at most this many chunks ahead
_PLAY_BLOCK = 0.05       # seconds of audio per playback write (stop latency)
_FIRST_CHUNK_CHARS = 120  # keep the first chunk short for fast time-to-speech
_CHUNK_CHARS = 260        # target size of subsequent chunks

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?।])\s+")


def _split_chunks(text: str) -> list[str]:
    """Split text into sentence groups sized for pipelined synthesis."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if not sentences:
        return [text]
    chunks: list[str] = []
    buf = ""
    for s in sentences:
        limit = _FIRST_CHUNK_CHARS if not chunks else _CHUNK_CHARS
        if buf and len(buf) + len(s) + 1 > limit:
            chunks.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        chunks.append(buf)
    return chunks


class Speaker:
    """Queued, pipelined, interruptible TTS."""

    def __init__(self, settings, logger=None) -> None:
        self.settings = settings
        self.log = logger or get_logger(__name__)

        self._text_q: "queue.Queue" = queue.Queue()
        self._pcm_q: "queue.Queue" = queue.Queue(maxsize=_PCM_QUEUE_SIZE)
        self._generation = 0
        self._gen_lock = threading.Lock()
        self._pending = 0            # chunks accepted but not yet finished
        self._pending_lock = threading.Lock()
        self._playing = threading.Event()
        self._engine = None          # lazy pyttsx3
        self._engine_lock = threading.Lock()

        name = (settings.TTS_ENGINE or "edge").lower()
        self._engine_order = {
            "edge": ("edge", "pyttsx3"),
            "elevenlabs": ("elevenlabs", "pyttsx3"),
            "pyttsx3": ("pyttsx3",),
        }.get(name, ("edge", "pyttsx3"))
        # Engines that failed hard (e.g. lib missing) are skipped this session.
        self._dead_engines: set[str] = set()

        threading.Thread(target=self._synth_worker, name="tts-synth", daemon=True).start()
        threading.Thread(target=self._play_worker, name="tts-play", daemon=True).start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def say(self, text: str, language: str = "en", blocking: bool = False) -> None:
        text = (text or "").strip()
        if not text:
            return
        chunks = _split_chunks(text)
        done = threading.Event() if blocking else None
        with self._gen_lock:
            gen = self._generation
        for i, chunk in enumerate(chunks):
            with self._pending_lock:
                self._pending += 1
            # Only the LAST chunk carries the done event.
            self._text_q.put((gen, chunk, language, done if i == len(chunks) - 1 else None))
        if blocking and done is not None:
            done.wait(timeout=180)

    def stop(self) -> None:
        """Instantly stop the current utterance and drop everything queued."""
        with self._gen_lock:
            self._generation += 1
        # Drain both queues; anything in flight is discarded by generation check.
        for q in (self._text_q, self._pcm_q):
            try:
                while True:
                    item = q.get_nowait()
                    self._finish_item(item[-1])
                    q.task_done()
            except queue.Empty:
                pass
        with self._engine_lock:
            if self._engine is not None:
                try:
                    self._engine.stop()
                except Exception:
                    pass

    def is_speaking(self) -> bool:
        """True while audio is actually playing."""
        return self._playing.is_set()

    def is_busy(self) -> bool:
        """True while anything is queued, synthesizing or playing."""
        with self._pending_lock:
            return self._pending > 0

    def wait_done(self, timeout: float = 180) -> None:
        """Block until everything queued so far has been spoken (or stopped)."""
        deadline = time.time() + timeout
        while self.is_busy() and time.time() < deadline:
            time.sleep(0.05)

    # ------------------------------------------------------------------ #
    # Pipeline internals
    # ------------------------------------------------------------------ #
    def _finish_item(self, done) -> None:
        with self._pending_lock:
            self._pending = max(0, self._pending - 1)
        if done is not None:
            done.set()

    def _stale(self, gen: int) -> bool:
        with self._gen_lock:
            return gen != self._generation

    def _synth_worker(self) -> None:
        """Text chunk -> PCM (or a pyttsx3 pass-through marker)."""
        while True:
            gen, text, language, done = self._text_q.get()
            try:
                if self._stale(gen):
                    self._finish_item(done)
                    continue
                payload = None
                for engine in self._engine_order:
                    if engine in self._dead_engines:
                        continue
                    if engine == "pyttsx3":
                        payload = ("pyttsx3", text, language)
                        break
                    try:
                        audio = (
                            self._synth_edge(text, language)
                            if engine == "edge"
                            else self._synth_elevenlabs(text)
                        )
                    except Exception as e:  # noqa: BLE001
                        self.log.warning("%s synth failed: %s", engine, str(e)[:200])
                        audio = None
                    if audio is not None:
                        payload = ("pcm",) + audio  # (samples, rate, channels)
                        break
                if payload is None or self._stale(gen):
                    self._finish_item(done)
                    continue
                self._pcm_q.put((gen, payload, done))
            except Exception as e:  # noqa: BLE001
                self.log.error("TTS synth worker error: %s", e)
                self._finish_item(done)
            finally:
                self._text_q.task_done()

    def _play_worker(self) -> None:
        while True:
            gen, payload, done = self._pcm_q.get()
            try:
                if self._stale(gen):
                    continue
                self._playing.set()
                if payload[0] == "pcm":
                    self._play_pcm(gen, payload[1], payload[2], payload[3])
                else:
                    self._say_pyttsx3(payload[1], payload[2])
            except Exception as e:  # noqa: BLE001
                self.log.error("TTS playback error: %s", e)
            finally:
                self._playing.clear()
                self._finish_item(done)
                self._pcm_q.task_done()

    def _play_pcm(self, gen: int, samples, rate: int, channels: int) -> None:
        """Play float32 PCM in small blocks, aborting the moment we go stale."""
        import sounddevice as sd

        block = max(1, int(rate * _PLAY_BLOCK))
        with sd.OutputStream(samplerate=rate, channels=channels, dtype="float32") as out:
            for i in range(0, len(samples), block):
                if self._stale(gen):
                    out.abort()
                    return
                out.write(samples[i : i + block])

    # ------------------------------------------------------------------ #
    # Edge TTS (free Microsoft neural voices)
    # ------------------------------------------------------------------ #
    def _synth_edge(self, text: str, language: str):
        """Return (float32 samples, rate, channels) or raise/None on failure."""
        try:
            import asyncio

            import edge_tts
        except Exception as e:  # noqa: BLE001
            self.log.warning("edge-tts not installed: %s", e)
            self._dead_engines.add("edge")
            return None

        voice = (
            self.settings.EDGE_TTS_VOICE_HI
            if language == "hi"
            else self.settings.EDGE_TTS_VOICE_EN
        )
        rate = self.settings.EDGE_TTS_RATE or "+0%"

        async def _collect() -> bytes:
            buf = bytearray()
            com = edge_tts.Communicate(text, voice, rate=rate)
            async for chunk in com.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        mp3 = asyncio.run(_collect())
        if not mp3:
            return None
        return self._decode_mp3(mp3)

    # ------------------------------------------------------------------ #
    # ElevenLabs
    # ------------------------------------------------------------------ #
    def _synth_elevenlabs(self, text: str):
        if not self.settings.ELEVENLABS_API_KEY:
            self._dead_engines.add("elevenlabs")
            return None
        import requests

        voice_id = self.settings.ELEVENLABS_VOICE_ID or "21m00Tcm4TlvDq8ikWAM"
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        headers = {
            "xi-api-key": self.settings.ELEVENLABS_API_KEY,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.7},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=45)
        resp.raise_for_status()
        return self._decode_mp3(resp.content)

    # ------------------------------------------------------------------ #
    # MP3 -> PCM decode (soundfile first, pydub/ffmpeg fallback)
    # ------------------------------------------------------------------ #
    def _decode_mp3(self, mp3_bytes: bytes):
        try:
            import soundfile as sf

            samples, rate = sf.read(io.BytesIO(mp3_bytes), dtype="float32")
            channels = 1 if samples.ndim == 1 else samples.shape[1]
            return samples, int(rate), channels
        except Exception as e:  # noqa: BLE001
            self.log.debug("soundfile mp3 decode failed (%s); trying pydub.", e)
        try:
            import numpy as np
            from pydub import AudioSegment

            seg = AudioSegment.from_file(io.BytesIO(mp3_bytes), format="mp3")
            raw = np.array(seg.get_array_of_samples()).astype("float32")
            raw /= float(1 << (8 * seg.sample_width - 1))
            if seg.channels > 1:
                raw = raw.reshape((-1, seg.channels))
            return raw, int(seg.frame_rate), seg.channels
        except Exception as e:  # noqa: BLE001
            self.log.warning("mp3 decode failed (install soundfile or ffmpeg): %s", e)
            return None

    # ------------------------------------------------------------------ #
    # pyttsx3 (offline last resort)
    # ------------------------------------------------------------------ #
    def _ensure_pyttsx3(self):
        if self._engine is not None:
            return self._engine
        import pyttsx3

        self._engine = pyttsx3.init()
        try:
            self._engine.setProperty("rate", 178)
        except Exception:
            pass
        return self._engine

    def _say_pyttsx3(self, text: str, language: str) -> None:
        with self._engine_lock:
            try:
                engine = self._ensure_pyttsx3()
            except Exception as e:  # noqa: BLE001
                self.log.error("pyttsx3 unavailable: %s", e)
                self._dead_engines.add("pyttsx3")
                return
            # Try to pick a Hindi voice when speaking Hindi.
            try:
                if language == "hi":
                    for v in engine.getProperty("voices"):
                        meta = (getattr(v, "name", "") + " " + str(getattr(v, "id", ""))
                                + " " + " ".join(getattr(v, "languages", []) or [])).lower()
                        if "hindi" in meta or "hi-in" in meta or "hi_in" in meta:
                            engine.setProperty("voice", v.id)
                            break
            except Exception:
                pass
            try:
                engine.say(text)
                engine.runAndWait()
            except RuntimeError:
                # pyttsx3 loop already running; brief retry.
                time.sleep(0.1)
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:  # noqa: BLE001
                    self.log.error("pyttsx3 say failed: %s", e)
