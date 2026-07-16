"""Generate synthetic training data for the custom "nexus" wake-word model.

Positives: the word "Nexus" spoken by many edge-tts neural voices across
pitch/rate variations (plus "hey nexus"), then augmented with noise, gain and
time-shifts. Negatives: confusable words, ordinary commands/sentences across
the same voices, plus pure noise/silence clips.

Output: 16 kHz mono wavs, 1.28 s each (the openWakeWord window), under
    data/wake_train/pos/*.wav  and  data/wake_train/neg/*.wav

Usage:  python wakeword/datagen.py     (needs internet for edge-tts)
"""
from __future__ import annotations

import asyncio
import io
import os
import random
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SR = 16000
WIN = int(SR * 1.28)  # 20480 samples, openWakeWord's feature window

VOICES = [
    "en-IN-PrabhatNeural", "en-IN-NeerjaNeural",
    "hi-IN-MadhurNeural", "hi-IN-SwaraNeural",
    "en-US-GuyNeural", "en-US-JennyNeural", "en-US-AriaNeural",
    "en-GB-RyanNeural", "en-GB-SoniaNeural",
    "en-AU-WilliamNeural", "en-AU-NatashaNeural",
    "en-US-EmmaMultilingualNeural", "en-US-BrianMultilingualNeural",
    "en-CA-LiamNeural", "en-NZ-MitchellNeural",
]
PITCHES = ["-40Hz", "-20Hz", "+0Hz", "+20Hz", "+40Hz"]
RATES = ["-15%", "+0%", "+20%"]

POS_TEXTS = ["Nexus", "nexus", "Hey Nexus", "नेक्सस"]
NEG_TEXTS = [
    "Lexus", "annexes", "connection", "next up", "excess", "nectar",
    "noxious", "necklace", "open chrome please", "what time is it",
    "kya haal hai bhai", "play some music", "close the window",
    "maximum effort", "next question please", "taxes are due",
    "namaste kaise ho", "the weather is nice today", "accha thik hai",
    "turn off the lights", "brightness kam karo", "exit",
    # hard confusables (sound close but are NOT the wake word)
    "next his", "neck sass", "nexthus", "flexes", "reflexes", "complexes",
    "index is", "annex us", "next thus", "nix it", "noxus", "nexium",
    "access", "success", "process", "practice", "necessary", "sexist",
    "context", "pretext", "textures", "mixes", "boxes", "faxes", "fixes",
    # everyday speech that will play near the mic
    "haan bhai kya chal raha hai", "arre yaar kya karun", "khana kha liya",
    "chalo shuru karte hain", "kitne baje hain abhi", "kal milte hain",
    "I will call you back later", "let me check my email first",
    "can you send me that file", "this movie is really good",
    "the meeting starts at five", "please turn down the volume",
    "I am going to the market", "what should we eat tonight",
    "the game is loading slowly", "my phone battery is low",
    "did you finish the report", "traffic was terrible today",
    "it might rain this evening", "switch to the other tab",
    "scroll down a little bit", "copy this and paste it there",
    "the download is complete", "restart the computer please",
    "band karo ise abhi", "agla gaana chalao", "volume thoda kam karo",
    "yeh file save kar do", "screenshot le lo jaldi",
]


def _fit_window(x: np.ndarray) -> np.ndarray:
    """Center a clip in exactly WIN samples (pad/trim)."""
    x = x.astype(np.float32)
    if len(x) >= WIN:
        start = (len(x) - WIN) // 2
        return x[start:start + WIN]
    pad = WIN - len(x)
    left = pad // 2
    return np.pad(x, (left, pad - left))


def _augment(x: np.ndarray, rng: random.Random) -> np.ndarray:
    y = x.copy()
    # random time shift (keep word inside the window)
    shift = rng.randint(-2400, 2400)
    y = np.roll(y, shift)
    if shift > 0:
        y[:shift] = 0
    elif shift < 0:
        y[shift:] = 0
    # random gain
    y *= rng.uniform(0.35, 1.25)
    # additive noise
    kind = rng.random()
    if kind < 0.45:
        y += np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(0.001, 0.012), len(y))
    elif kind < 0.6:
        # low-frequency hum (fan/AC-ish)
        t = np.arange(len(y)) / SR
        y += rng.uniform(0.002, 0.01) * np.sin(2 * np.pi * rng.uniform(60, 180) * t).astype(np.float32)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


async def _synth(text: str, voice: str, pitch: str, rate: str) -> np.ndarray | None:
    import edge_tts

    try:
        com = edge_tts.Communicate(text, voice, pitch=pitch, rate=rate)
        buf = bytearray()
        async for chunk in com.stream():
            if chunk.get("type") == "audio":
                buf.extend(chunk["data"])
        if not buf:
            return None
        data, sr = sf.read(io.BytesIO(bytes(buf)), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SR:
            idx = np.linspace(0, len(data) - 1, int(len(data) * SR / sr)).astype(np.int64)
            data = data[idx]
        # trim leading/trailing silence
        nz = np.where(np.abs(data) > 0.004)[0]
        if len(nz) < 400:
            return None
        return data[max(0, nz[0] - 800): nz[-1] + 800]
    except Exception as e:  # noqa: BLE001
        print(f"  synth fail {voice} {pitch} {rate}: {str(e)[:80]}")
        return None


async def main() -> None:
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "wake_train")
    pos_dir, neg_dir = os.path.join(root, "pos"), os.path.join(root, "neg")
    os.makedirs(pos_dir, exist_ok=True)
    os.makedirs(neg_dir, exist_ok=True)
    rng = random.Random(43 if os.environ.get("WW_NEG_ONLY") else 42)
    neg_only = bool(os.environ.get("WW_NEG_ONLY"))

    sem = asyncio.Semaphore(6)

    async def bounded(text, voice, pitch, rate):
        async with sem:
            return await _synth(text, voice, pitch, rate)

    # ---- positives ----
    import glob as _glob
    jobs, meta = [], []
    if neg_only:
        jobs = []
    for v in VOICES:
        for p in PITCHES:
            for r in RATES:
                t = POS_TEXTS[len(jobs) % len(POS_TEXTS)]
                if v.startswith("en-") and t == "नेक्सस":
                    t = "Nexus"
                jobs.append(bounded(t, v, p, r))
                meta.append((v, p, r))
    clips = await asyncio.gather(*jobs) if jobs else []
    n_pos = len(_glob.glob(os.path.join(pos_dir, "*.wav")))
    for clip, (v, p, r) in zip(clips, meta):
        if clip is None:
            continue
        base = _fit_window(clip)
        for k in range(5):
            out = _augment(base, rng) if k else base
            sf.write(os.path.join(pos_dir, f"pos_{n_pos:05d}.wav"), out, SR)
            n_pos += 1
    print(f"positives: {n_pos}")

    # ---- negatives (speech) ----
    jobs, meta = [], []
    for i, t in enumerate(NEG_TEXTS):
        for v in (VOICES if neg_only else VOICES[i % 3::3]):
            jobs.append(bounded(t, v, rng.choice(PITCHES), rng.choice(RATES)))
            meta.append(t)
    clips = await asyncio.gather(*jobs)
    n_neg = len(_glob.glob(os.path.join(neg_dir, "*.wav")))
    for clip, t in zip(clips, meta):
        if clip is None:
            continue
        # long sentences: take up to 3 sliding windows
        step = WIN // 2
        windows = [clip[s:s + WIN] for s in range(0, max(1, len(clip) - WIN + 1), step)][:3] or [clip]
        for w in windows:
            base = _fit_window(w)
            for k in range(3):
                out = _augment(base, rng) if k else base
                sf.write(os.path.join(neg_dir, f"neg_{n_neg:05d}.wav"), out, SR)
                n_neg += 1

    # ---- negatives (noise / silence) ----
    g = np.random.default_rng(7)
    for i in range(150):
        kind = i % 3
        if kind == 0:
            x = g.normal(0, 0.01 * (1 + i % 5), WIN).astype(np.float32)
        elif kind == 1:
            x = np.zeros(WIN, dtype=np.float32)
            x += g.normal(0, 0.0015, WIN)
        else:
            t = np.arange(WIN) / SR
            x = (0.02 * np.sin(2 * np.pi * (80 + 10 * (i % 7)) * t)).astype(np.float32)
            x += g.normal(0, 0.004, WIN)
        sf.write(os.path.join(neg_dir, f"neg_{n_neg:05d}.wav"), np.clip(x, -1, 1), SR)
        n_neg += 1
    print(f"negatives: {n_neg}")
    print("DONE")


if __name__ == "__main__":
    asyncio.run(main())
