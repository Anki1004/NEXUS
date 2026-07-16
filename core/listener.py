"""Microphone listening + wake word + speech-to-text for NEXUS v5.

* ``wait_for_wake``  - blocks until the wake word is heard. Uses openWakeWord
  (a real neural wake-word model, e.g. "hey jarvis") when installed; otherwise
  falls back to the old transcribe-and-match loop (say "nexus" anywhere).
* ``listen_once``    - records one utterance with adaptive (noise-floor
  calibrated) energy endpointing and transcribes it with faster-whisper
  (GPU if available, else CPU), falling back to Google STT.
* ``wait_for_interrupt`` - barge-in detector: watches the mic while NEXUS is
  speaking and returns True if the user talks over it.

All hardware/dependency problems degrade gracefully: a clear error is logged
and a safe value is returned rather than crashing.
"""
from __future__ import annotations

import os
import tempfile
import time
import wave

from core.logger import get_logger
from core.language import detect_language

_SAMPLE_RATE = 16000
_CHANNELS = 1
_BLOCK = 0.05            # 50 ms analysis blocks
_SILENCE_HANG = 0.9     # seconds of silence that ends an utterance
_MAX_RECORD = 15.0      # hard cap on a single utterance
_START_GRACE = 2.5      # seconds to wait for speech to begin
_RMS_FLOOR_MIN = 0.006  # lowest usable noise floor (normalized float32)
_RMS_FLOOR_MAX = 0.05   # cap so speech during calibration can't deafen us
_RMS_START_MULT = 3.0   # speech must exceed floor * this to start recording
_RMS_KEEP_MULT = 1.8    # ... and stay above floor * this to keep recording

_OWW_CHUNK = 1280        # 80 ms int16 frames expected by openWakeWord

# Transcribe-path wake matching: whisper often mis-hears a short, bare wake
# word, so accept common variants and near-misses instead of only the exact
# substring. Matching is token-level so e.g. "annexes" can never wake "nexus".
_WAKE_BUILTIN_VARIANTS = {
    "nexus": [
        "nexus", "nexis", "nexes", "nexas", "neksus", "nexsus", "nexuss",
        "next us", "necks us", "hey nexus", "नेक्सस",
    ],
}


def _edit_distance(a: str, b: str) -> int:
    """Tiny Levenshtein for near-miss wake matching (no extra deps)."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def matches_wake(text: str, wake: str) -> bool:
    """True if transcribed ``text`` should count as the wake word ``wake``."""
    if not text:
        return False
    wake = (wake or "").lower().strip()
    if not wake:
        return False
    for ch in "!?,.;:।":  # strip punctuation incl. Devanagari danda
        text = text.replace(ch, " ")
    tokens = text.lower().split()
    if not tokens:
        return False
    joined = " " + " ".join(tokens) + " "
    variants = set(_WAKE_BUILTIN_VARIANTS.get(wake, ())) | {wake}
    for v in variants:
        if " " in v:
            # multi-word variant: whole-word phrase match
            if " " + v + " " in joined:
                return True
        elif v in tokens:
            return True
    # near-miss: any reasonably long token within edit distance 1 of a
    # single-word variant ("nexos", "nexus," already normalized, etc.)
    for v in variants:
        if " " in v or len(v) < 4:
            continue
        for tok in tokens:
            if len(tok) >= 4 and _edit_distance(tok, v) <= 1:
                return True
    return False


def split_wake_command(text: str, wake: str) -> str | None:
    """If ``text`` contains the wake word, return everything AFTER it.

    Lets "nexus open chrome" wake AND carry the command in one breath.
    Returns None when the wake word isn't present, '' when it is present
    but nothing follows it.
    """
    if not text or not matches_wake(text, wake):
        return None
    cleaned = text
    for ch in "!?,.;:।":
        cleaned = cleaned.replace(ch, " ")
    tokens = cleaned.split()
    lower = [t.lower() for t in tokens]
    variants = set(_WAKE_BUILTIN_VARIANTS.get((wake or "").lower(), ())) | {(wake or "").lower()}
    hit = -1
    # find the LAST token that belongs to the wake word (handles "hey nexus")
    for i, tok in enumerate(lower):
        for v in variants:
            parts = v.split()
            if tok == parts[-1] or (len(tok) >= 4 and " " not in v and _edit_distance(tok, v) <= 1):
                hit = i
                break
    if hit < 0:
        return ""
    return " ".join(tokens[hit + 1:]).strip()


# Barge-in: how loud (vs the floor measured while NEXUS speaks) and for how
# long the user must talk before we cut the TTS. Conservative on purpose so
# speaker echo doesn't self-interrupt.
_INTERRUPT_MULT = 3.5
_INTERRUPT_ABS = 0.02
_INTERRUPT_SUSTAIN = 0.35


class Listener:
    """Wake word, utterance recording and transcription."""

    def __init__(self, settings, logger=None) -> None:
        self.settings = settings
        self.log = logger or get_logger(__name__)
        self._whisper = None
        self._whisper_failed = False
        self._device = None  # 'cuda' or 'cpu', resolved lazily
        self._oww = None
        self._oww_failed = False
        self._custom_wake = None
        self._custom_wake_failed = False
        self._noise_floor = _RMS_FLOOR_MIN
        # Command spoken in the same breath as the wake word
        # ("nexus open chrome") — picked up by main's voice loop.
        self._pending_utterance: tuple[str, str] | None = None

    def take_pending_utterance(self) -> tuple[str, str] | None:
        """Return and clear a command captured together with the wake word."""
        pending, self._pending_utterance = self._pending_utterance, None
        return pending

    # ------------------------------------------------------------------ #
    # One utterance
    # ------------------------------------------------------------------ #
    def listen_once(self, timeout: float = 8) -> tuple[str | None, str]:
        wav_path = self._record(timeout=timeout)
        if not wav_path:
            return None, self.settings.LANG_DEFAULT

        try:
            text = self._transcribe(wav_path)
        finally:
            try:
                os.remove(wav_path)
            except Exception:
                pass

        if not text:
            return None, self.settings.LANG_DEFAULT
        text = text.strip()
        lang = detect_language(text)
        self.log.info("Heard (%s): %s", lang, text)
        return text, lang

    # ------------------------------------------------------------------ #
    # Wake word
    # ------------------------------------------------------------------ #
    def wait_for_wake(self) -> bool:
        """Block until the wake word is detected. Returns True on detect.

        Engines: 'custom' = the locally trained "nexus" neural model
        (data/wake_nexus.npz, near-zero CPU); 'openwakeword' = pretrained
        "hey jarvis"; 'transcribe' = STT + fuzzy match. 'auto' prefers
        custom -> openwakeword -> transcribe.
        """
        engine = (getattr(self.settings, "WAKEWORD_ENGINE", "auto") or "auto").lower()
        detected = False
        if engine in ("auto", "custom"):
            custom = self._load_custom_wake()
            if custom is not None:
                detected = self._wait_for_wake_custom(custom)
                if detected:
                    self._play_wake_chime()
                return detected
            if engine == "custom":
                self.log.warning(
                    "Custom wake model unavailable; falling back."
                )
        if engine in ("auto", "openwakeword", "custom"):
            oww = self._load_oww()
            if oww is not None:
                detected = self._wait_for_wake_oww(oww)
            else:
                if engine == "openwakeword":
                    self.log.warning(
                        "openWakeWord requested but unavailable; using transcribe fallback."
                    )
                detected = self._wait_for_wake_transcribe()
        else:
            detected = self._wait_for_wake_transcribe()
        if detected:
            self._play_wake_chime()
        return detected

    # ------------------------------------------------------------------ #
    # Custom neural wake word ("nexus", trained in wakeword/train.py)
    # ------------------------------------------------------------------ #
    def _load_custom_wake(self):
        """Lazy-load the numpy MLP + openWakeWord feature extractor."""
        if self._custom_wake is not None or self._custom_wake_failed:
            return self._custom_wake
        try:
            import numpy as np

            from openwakeword.utils import AudioFeatures

            path = getattr(self.settings, "CUSTOM_WAKE_MODEL", "") or os.path.join(
                str(self.settings.DATA_DIR), "wake_nexus.npz"
            )
            if not os.path.isfile(path):
                self._custom_wake_failed = True
                return None
            m = np.load(path)
            self._custom_wake = {
                "w1": m["w1"], "b1": m["b1"], "w2": m["w2"], "b2": m["b2"],
                "mean": m["mean"], "std": m["std"],
                "threshold": float(getattr(self.settings, "CUSTOM_WAKE_THRESHOLD", 0.0)
                                   or float(m["threshold"])),
                "features": AudioFeatures(ncpu=1),
            }
            self.log.info("Custom wake model ready (%s, threshold=%.2f).",
                          os.path.basename(path), self._custom_wake["threshold"])
        except Exception as e:  # noqa: BLE001
            self.log.warning("Custom wake model unavailable: %s", str(e)[:200])
            self._custom_wake_failed = True
            self._custom_wake = None
        return self._custom_wake

    def _wait_for_wake_custom(self, cw) -> bool:
        """Streaming detection: 80ms chunks -> embeddings -> MLP score.

        Needs 2 consecutive frames over the threshold (patience) so a single
        noisy frame can never wake NEXUS.
        """
        try:
            import numpy as np
            import sounddevice as sd
        except Exception as e:  # noqa: BLE001
            self.log.error("Audio deps missing (sounddevice/numpy): %s", e)
            return self._wait_for_wake_transcribe()

        feats = cw["features"]
        th = cw["threshold"]
        n_frames = 7  # 1.28 s embedding window (matches training)
        run = 0
        try:
            feats.reset()
            with sd.InputStream(
                samplerate=_SAMPLE_RATE,
                channels=_CHANNELS,
                dtype="int16",
                blocksize=_OWW_CHUNK,
            ) as stream:
                while True:
                    data, _ = stream.read(_OWW_CHUNK)
                    chunk = data[:, 0] if data.ndim > 1 else data
                    feats(np.asarray(chunk, dtype=np.int16))
                    try:
                        x = feats.get_features(n_frames).reshape(1, -1).astype("float32")
                    except Exception:
                        continue  # buffer not warm yet
                    xn = (x - cw["mean"]) / cw["std"]
                    h = np.maximum(0, xn @ cw["w1"] + cw["b1"])
                    z = h @ cw["w2"] + cw["b2"]
                    score = float((1 / (1 + np.exp(-z))).ravel()[0])
                    run = run + 1 if score >= th else 0
                    if run >= 2:
                        self.log.info("Wake word detected (custom, score=%.2f).", score)
                        feats.reset()
                        return True
        except Exception as e:  # noqa: BLE001
            self.log.error("Custom wake stream failed: %s", e)
            time.sleep(0.5)
            return self._wait_for_wake_transcribe()

    def _play_wake_chime(self) -> None:
        """Short rising two-tone chime so you know NEXUS is now listening."""
        if not getattr(self.settings, "WAKE_CHIME", True):
            return
        try:
            import numpy as np
            import sounddevice as sd

            sr = 44100

            def tone(freq: float, dur: float):
                t = np.linspace(0, dur, int(sr * dur), endpoint=False)
                env = np.minimum(1.0, np.minimum(t / 0.01, (dur - t) / 0.05))
                return 0.22 * env * np.sin(2 * np.pi * freq * t)

            wavef = np.concatenate([tone(660, 0.09), tone(990, 0.12)]).astype("float32")
            sd.play(wavef, sr)
            sd.wait()
        except Exception as e:  # noqa: BLE001
            self.log.debug("Wake chime skipped: %s", e)

    def _load_oww(self):
        if self._oww is not None or self._oww_failed:
            return self._oww
        model_name = getattr(self.settings, "OPENWAKEWORD_MODEL", "hey_jarvis") or "hey_jarvis"
        try:
            import openwakeword
            from openwakeword.model import Model

            # First run needs the model files; harmless no-op when cached.
            try:
                openwakeword.utils.download_models([model_name])
            except Exception as e:  # noqa: BLE001
                self.log.debug("openWakeWord model download skipped: %s", e)
            self._oww = Model(
                wakeword_models=[model_name], inference_framework="onnx"
            )
            self.log.info("openWakeWord ready (model=%s).", model_name)
        except Exception as e:  # noqa: BLE001
            self.log.warning("openWakeWord unavailable: %s", str(e)[:200])
            self._oww_failed = True
            self._oww = None
        return self._oww

    def _wait_for_wake_oww(self, oww) -> bool:
        try:
            import numpy as np
            import sounddevice as sd
        except Exception as e:  # noqa: BLE001
            self.log.error("Audio deps missing (sounddevice/numpy): %s", e)
            return self._wait_for_wake_transcribe()

        threshold = float(getattr(self.settings, "WAKEWORD_THRESHOLD", 0.5) or 0.5)
        try:
            with sd.InputStream(
                samplerate=_SAMPLE_RATE,
                channels=_CHANNELS,
                dtype="int16",
                blocksize=_OWW_CHUNK,
            ) as stream:
                while True:
                    data, _ = stream.read(_OWW_CHUNK)
                    chunk = data[:, 0] if data.ndim > 1 else data
                    scores = oww.predict(np.asarray(chunk, dtype=np.int16))
                    if scores and max(scores.values()) >= threshold:
                        self.log.info("Wake word detected (score=%.2f).",
                                      max(scores.values()))
                        try:
                            oww.reset()
                        except Exception:
                            pass
                        return True
        except Exception as e:  # noqa: BLE001
            self.log.error("Wake-word stream failed: %s", e)
            time.sleep(0.5)
            return self._wait_for_wake_transcribe()

    def _wait_for_wake_transcribe(self) -> bool:
        """Transcribe-and-match loop: wakes on WAKE_WORD (e.g. just say "nexus").

        Uses fuzzy, token-level matching (see ``matches_wake``) so whisper
        mis-hearings like "nexis" / "next us" still wake NEXUS, while words
        that merely contain the letters (e.g. "annexes") never do.
        """
        wake = (self.settings.WAKE_WORD or "nexus").lower()
        self.log.info('Listening for wake word "%s"...', wake)
        while True:
            text, lang = self.listen_once(timeout=6)
            if text and matches_wake(text, wake):
                # "nexus open chrome" in one breath: keep the command part so
                # the voice loop can run it without asking again.
                command = split_wake_command(text, wake)
                if command and len(command) >= 3:
                    self._pending_utterance = (command, lang)
                    self.log.info("Wake word + command detected: %r", command)
                else:
                    self.log.info("Wake word detected.")
                return True
            if text:
                self.log.debug("Not the wake word: %r", text)
            else:
                # If the mic/deps are dead, listen_once returns None
                # continuously; avoid a hot loop.
                time.sleep(0.3)

    # ------------------------------------------------------------------ #
    # Barge-in (interrupt NEXUS while it speaks)
    # ------------------------------------------------------------------ #
    def wait_for_interrupt(self, active_fn, max_wait: float = 60.0) -> bool:
        """Watch the mic while ``active_fn()`` is True (i.e. TTS is playing).

        Returns True as soon as sustained speech is heard (the user talking
        over NEXUS), False when ``active_fn`` goes False or ``max_wait`` ends.
        The noise floor is calibrated during the first ~0.3 s of monitoring so
        the speaker's own audio bleeding into the mic doesn't self-trigger.
        """
        try:
            import numpy as np
            import sounddevice as sd
        except Exception:  # noqa: BLE001
            return False

        blocksize = int(_SAMPLE_RATE * _BLOCK)
        calib: list[float] = []
        loud_for = 0.0
        elapsed = 0.0
        try:
            with sd.InputStream(
                samplerate=_SAMPLE_RATE,
                channels=_CHANNELS,
                dtype="float32",
                blocksize=blocksize,
            ) as stream:
                while active_fn() and elapsed < max_wait:
                    data, _ = stream.read(blocksize)
                    chunk = data[:, 0] if data.ndim > 1 else data
                    rms = float(np.sqrt(np.mean(np.square(chunk))) or 0.0)
                    elapsed += _BLOCK

                    if elapsed <= 0.3:  # calibration window (includes TTS bleed)
                        calib.append(rms)
                        continue
                    floor = max(sum(calib) / max(len(calib), 1), _RMS_FLOOR_MIN)
                    if rms >= max(floor * _INTERRUPT_MULT, _INTERRUPT_ABS):
                        loud_for += _BLOCK
                        if loud_for >= _INTERRUPT_SUSTAIN:
                            self.log.info("Barge-in detected (rms=%.3f).", rms)
                            return True
                    else:
                        loud_for = max(0.0, loud_for - _BLOCK / 2)
        except Exception as e:  # noqa: BLE001
            self.log.debug("Barge-in monitor failed: %s", e)
        return False

    # ------------------------------------------------------------------ #
    # Recording (sounddevice + adaptive RMS endpointing)
    # ------------------------------------------------------------------ #
    def _record(self, timeout: float) -> str | None:
        try:
            import numpy as np
            import sounddevice as sd
        except Exception as e:  # noqa: BLE001
            self.log.error("Audio deps missing (sounddevice/numpy): %s", e)
            return None

        frames: list = []
        blocksize = int(_SAMPLE_RATE * _BLOCK)
        started = False
        silent_for = 0.0
        elapsed = 0.0
        grace = 0.0
        calib: list[float] = []
        # Rolling pre-roll: keep the last ~0.4s BEFORE the energy threshold
        # trips, so the first (quieter) syllable — the "Ne-" of "Nexus..." —
        # is never clipped off the recording.
        preroll: list = []
        preroll_blocks = 8

        try:
            with sd.InputStream(
                samplerate=_SAMPLE_RATE,
                channels=_CHANNELS,
                dtype="float32",
                blocksize=blocksize,
            ) as stream:
                while True:
                    data, _ = stream.read(blocksize)
                    chunk = data[:, 0] if data.ndim > 1 else data
                    rms = float(np.sqrt(np.mean(np.square(chunk))) or 0.0)
                    elapsed += _BLOCK

                    # Calibrate the ambient noise floor over the first 0.4 s
                    # so thresholds adapt to fans/AC/quiet rooms automatically.
                    if not started and elapsed <= 0.4:
                        calib.append(rms)
                        preroll.append(chunk.copy())
                        if len(preroll) > preroll_blocks:
                            preroll.pop(0)
                        grace += _BLOCK
                        continue
                    if calib:
                        self._noise_floor = min(
                            max(sum(calib) / len(calib), _RMS_FLOOR_MIN),
                            _RMS_FLOOR_MAX,
                        )
                        calib = []
                    start_thr = self._noise_floor * _RMS_START_MULT
                    keep_thr = self._noise_floor * _RMS_KEEP_MULT

                    if not started:
                        grace += _BLOCK
                        preroll.append(chunk.copy())
                        if len(preroll) > preroll_blocks:
                            preroll.pop(0)
                        if rms >= start_thr:
                            started = True
                            # include the pre-roll so the leading syllable
                            # (already in the buffer) isn't lost
                            frames.extend(preroll)
                            preroll = []
                        elif grace >= max(timeout, _START_GRACE):
                            return None  # no speech began
                        continue

                    frames.append(chunk.copy())
                    if rms < keep_thr:
                        silent_for += _BLOCK
                        if silent_for >= _SILENCE_HANG:
                            break
                    else:
                        silent_for = 0.0

                    if elapsed >= _MAX_RECORD:
                        break
        except Exception as e:  # noqa: BLE001
            self.log.error("Microphone capture failed: %s", e)
            return None

        if not frames:
            return None

        try:
            import numpy as np

            audio = np.concatenate(frames)
            pcm16 = np.clip(audio * 32767, -32768, 32767).astype("int16")
            tmp = tempfile.NamedTemporaryFile(
                suffix=".wav", delete=False, dir=str(self.settings.DATA_DIR)
            )
            tmp.close()
            with wave.open(tmp.name, "wb") as wf:
                wf.setnchannels(_CHANNELS)
                wf.setsampwidth(2)
                wf.setframerate(_SAMPLE_RATE)
                wf.writeframes(pcm16.tobytes())
            return tmp.name
        except Exception as e:  # noqa: BLE001
            self.log.error("Failed to write temp wav: %s", e)
            return None

    # ------------------------------------------------------------------ #
    # Transcription
    # ------------------------------------------------------------------ #
    def _load_whisper(self):
        if self._whisper is not None or self._whisper_failed:
            return self._whisper
        # By default load ONLY from the local HF cache (no downloads): a failed
        # 'base' download was throwing a Windows "access denied" on the cache
        # and killing STT. Set WHISPER_ALLOW_DOWNLOAD=true once to fetch a new
        # model (e.g. 'large-v3-turbo' or 'distil-large-v3').
        if not getattr(self.settings, "WHISPER_ALLOW_DOWNLOAD", False):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        try:
            from faster_whisper import WhisperModel
        except Exception as e:  # noqa: BLE001
            self.log.warning("faster-whisper not installed: %s", e)
            self._whisper_failed = True
            return None
        device, compute = self._pick_device()
        tried: list[str] = []
        # Try the configured model, then known cached fallbacks.
        for name in (self.settings.WHISPER_MODEL, "small", "tiny", "base"):
            if not name or name in tried:
                continue
            tried.append(name)
            try:
                self.log.info("Loading faster-whisper '%s' on %s (%s)...", name, device, compute)
                self._whisper = WhisperModel(name, device=device, compute_type=compute)
                return self._whisper
            except Exception as e:  # noqa: BLE001
                self.log.warning("faster-whisper '%s' unavailable: %s", name, str(e)[:120])
        self._whisper_failed = True
        self._whisper = None
        return None

    def _pick_device(self) -> tuple[str, str]:
        if self._device:
            return self._device
        device, compute = "cpu", "int8"
        try:
            import ctranslate2  # bundled with faster-whisper

            if ctranslate2.get_cuda_device_count() > 0:
                device, compute = "cuda", "int8"
        except Exception:
            pass
        self._device = (device, compute)
        return self._device

    def _transcribe(self, wav_path: str) -> str | None:
        model = self._load_whisper()
        if model is not None:
            try:
                segments, _info = model.transcribe(wav_path, beam_size=1)
                return "".join(seg.text for seg in segments).strip()
            except Exception as e:  # noqa: BLE001
                self.log.warning("Whisper transcription failed: %s", e)
                # A CUDA device can be visible while its runtime libraries
                # (cuBLAS/cuDNN) are missing — retry once on CPU and stick
                # with CPU for the rest of the session.
                if self._device and self._device[0] == "cuda" and any(
                    k in str(e).lower() for k in ("cublas", "cudnn", "cuda")
                ):
                    self.log.info("Retrying whisper on CPU (CUDA runtime libs missing).")
                    self._device = ("cpu", "int8")
                    self._whisper = None
                    self._whisper_failed = False
                    model = self._load_whisper()
                    if model is not None:
                        try:
                            segments, _info = model.transcribe(wav_path, beam_size=1)
                            return "".join(seg.text for seg in segments).strip()
                        except Exception as e2:  # noqa: BLE001
                            self.log.warning("Whisper CPU retry failed: %s", e2)

        # Fallback: SpeechRecognition + Google (only when whisper is unavailable).
        try:
            import speech_recognition as sr
        except Exception:  # noqa: BLE001
            return None
        try:
            r = sr.Recognizer()
            with sr.AudioFile(wav_path) as src:
                audio = r.record(src)
            return r.recognize_google(audio)
        except sr.UnknownValueError:
            return None  # no speech recognised (silence/noise) - normal, don't log
        except Exception as e:  # noqa: BLE001
            # network/quota/other -> log quietly so we never flood the console
            self.log.debug("STT fallback failed: %s", e)
            return None
