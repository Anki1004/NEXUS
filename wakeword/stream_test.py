"""Streaming simulation test for data/wake_nexus.npz (utterance-level).

Feeds SAPI-voice clips (held out from training) through the SAME streaming
path the listener will use: 80 ms chunks -> AudioFeatures -> last-7-frame
embedding window -> MLP score, with a 2-consecutive-frames patience rule.

Reports utterance-level recall on "Nexus" clips, false-fires on negative
clips, and false-fires over a long concatenated ambient-speech stream.
Sweeps thresholds and prints the best operating point.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SR = 16000
CHUNK = 1280
N_FRAMES = 7  # 1.28 s of embeddings (matches training's embed_clips window)

POS = ["Nexus", "nexus", "Hey Nexus", "Nexus open chrome", "Nexus kya time hua"]
NEG = ["Lexus", "annexes", "open chrome please", "what time is it",
       "hello there my friend", "necklace", "next up is the news",
       "connection failed again", "play some music now", "success is necessary",
       "the boxes have taxes", "kal market jaana hai"]


def _sapi(texts, outdir, tag):
    script = r'''
Add-Type -AssemblyName System.Speech
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }
$i = 0
foreach ($v in $voices) { foreach ($r in @(-2, 0, 2)) { foreach ($t in $env:WW_TEXTS.Split('|')) {
  try { $synth.SelectVoice($v); $synth.Rate = $r
    $p = Join-Path $env:WW_OUT ("$env:WW_TAG-$i.wav"); $i++
    $synth.SetOutputToWaveFile($p, $fmt); $synth.Speak($t) } catch {} } } }
$synth.Dispose()
'''
    env = dict(os.environ, WW_TEXTS="|".join(texts), WW_OUT=outdir, WW_TAG=tag)
    subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env,
                   capture_output=True, timeout=420)
    return sorted(glob.glob(os.path.join(outdir, f"{tag}-*.wav")))


def main() -> None:
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    m = np.load(os.path.join(root, "wake_nexus.npz"))
    w1, b1, w2, b2 = m["w1"], m["b1"], m["w2"], m["b2"]
    mean, std = m["mean"], m["std"]

    from openwakeword.utils import AudioFeatures
    feats = AudioFeatures(ncpu=2)

    def frame_scores(audio: np.ndarray) -> list[float]:
        """Feed audio in 80ms chunks; score after each chunk (streaming)."""
        pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
        pad = (-len(pcm)) % CHUNK
        if pad:
            pcm = np.pad(pcm, (0, pad))
        feats.reset()
        scores = []
        for i in range(0, len(pcm), CHUNK):
            feats(pcm[i:i + CHUNK])
            try:
                x = feats.get_features(N_FRAMES).reshape(1, -1).astype(np.float32)
            except Exception:
                continue
            xn = (x - mean) / std
            h = np.maximum(0, xn @ w1 + b1)
            z = h @ w2 + b2
            scores.append(float((1 / (1 + np.exp(-z))).ravel()[0]))
        return scores

    def detected(scores: list[float], th: float, patience: int = 2) -> bool:
        run = 0
        for s in scores:
            run = run + 1 if s >= th else 0
            if run >= patience:
                return True
        return False

    def load(f):
        x, sr = sf.read(f, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        sil = np.zeros(SR // 2, dtype=np.float32)
        return np.concatenate([sil, x, sil])

    with tempfile.TemporaryDirectory() as td:
        pos_files = _sapi(POS, td, "p")
        neg_files = _sapi(NEG, td, "n")
        print(f"streaming clips: pos={len(pos_files)} neg={len(neg_files)}")
        pos_scores = [frame_scores(load(f)) for f in pos_files]
        neg_scores = [frame_scores(load(f)) for f in neg_files]
        # ambient stream: all negatives concatenated (minutes of speech)
        ambient = np.concatenate([load(f) for f in neg_files])
        amb_len_min = len(ambient) / SR / 60
        amb = frame_scores(ambient)

    print(f"ambient stream: {amb_len_min:.1f} min")
    print("th    recall  neg-fires  ambient-fires/min")
    best = None
    for th in [0.5, 0.55, 0.6, 0.63, 0.7, 0.75, 0.8]:
        rec = float(np.mean([detected(s, th) for s in pos_scores]))
        negf = int(np.sum([detected(s, th) for s in neg_scores]))
        run = 0
        fires = 0
        cooldown = 0
        for s in amb:
            if cooldown:
                cooldown -= 1
                run = 0
                continue
            run = run + 1 if s >= th else 0
            if run >= 2:
                fires += 1
                cooldown = 25
                run = 0
        fpm = fires / amb_len_min
        print(f"{th:.2f}  {rec:.3f}   {negf}/{len(neg_scores)}      {fpm:.2f}")
        if rec >= 0.85 and negf == 0 and fpm <= 0.2 and best is None:
            best = th
    print("BEST threshold:", best if best is not None else "none met the bar")
    print("STREAM " + ("PASS th=" + str(best) if best is not None else "FAIL"))


if __name__ == "__main__":
    main()
