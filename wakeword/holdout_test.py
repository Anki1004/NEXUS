"""Held-out evaluation of data/wake_nexus.npz with Windows SAPI voices.

SAPI voices were NOT used in training (training data is edge-tts), so this is
a genuine out-of-distribution check before the model is trusted in the
listener. Prints per-clip scores and overall recall / false-positive rate.

Usage:  python wakeword/holdout_test.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SR = 16000
WIN = int(SR * 1.28)

POS = ["Nexus", "nexus", "Hey Nexus"]
NEG = ["Lexus", "annexes", "open chrome please", "what time is it",
       "hello there my friend", "necklace", "next up is the news",
       "connection failed again", "play some music now"]


def _sapi_wavs(texts: list[str], outdir: str, tag: str) -> list[str]:
    """Render each text with EVERY installed SAPI voice at 3 rates."""
    script = r'''
Add-Type -AssemblyName System.Speech
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }
$i = 0
foreach ($v in $voices) {
  foreach ($r in @(-3, 0, 3)) {
    foreach ($t in $env:WW_TEXTS.Split('|')) {
      try {
        $synth.SelectVoice($v); $synth.Rate = $r
        $p = Join-Path $env:WW_OUT ("$env:WW_TAG-$i.wav"); $i++
        $synth.SetOutputToWaveFile($p, $fmt); $synth.Speak($t)
      } catch {}
    }
  }
}
$synth.Dispose()
'''
    env = dict(os.environ, WW_TEXTS="|".join(texts), WW_OUT=outdir, WW_TAG=tag)
    subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env,
                   capture_output=True, timeout=300)
    import glob
    return sorted(glob.glob(os.path.join(outdir, f"{tag}-*.wav")))


def _load(f: str) -> np.ndarray:
    x, sr = sf.read(f, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    nz = np.where(np.abs(x) > 0.004)[0]
    if len(nz):
        x = x[max(0, nz[0] - 800): nz[-1] + 800]
    if len(x) >= WIN:
        s = (len(x) - WIN) // 2
        x = x[s:s + WIN]
    else:
        pad = WIN - len(x)
        x = np.pad(x, (pad // 2, pad - pad // 2))
    return x


def main() -> None:
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    m = np.load(os.path.join(root, "wake_nexus.npz"))
    w1, b1, w2, b2 = m["w1"], m["b1"], m["w2"], m["b2"]
    mean, std, th = m["mean"], m["std"], float(m["threshold"])

    def score(X: np.ndarray) -> np.ndarray:
        Xn = (X - mean) / std
        h = np.maximum(0, Xn @ w1 + b1)
        z = h @ w2 + b2
        return (1 / (1 + np.exp(-z))).ravel()

    from openwakeword.utils import AudioFeatures
    feats = AudioFeatures(ncpu=2)

    with tempfile.TemporaryDirectory() as td:
        pos_files = _sapi_wavs(POS, td, "pos")
        neg_files = _sapi_wavs(NEG, td, "neg")
        print(f"held-out clips: pos={len(pos_files)} neg={len(neg_files)}")

        def embed(files):
            clips = np.stack([_load(f) for f in files])
            pcm = np.clip(clips * 32767, -32768, 32767).astype(np.int16)
            e = feats.embed_clips(pcm, batch_size=32)
            return e.reshape(e.shape[0], -1).astype(np.float32)

        sp = score(embed(pos_files)) if pos_files else np.array([])
        sn = score(embed(neg_files)) if neg_files else np.array([])

    recall = float((sp >= th).mean()) if len(sp) else 0.0
    fpr = float((sn >= th).mean()) if len(sn) else 1.0
    print(f"threshold={th:.2f}  SAPI recall={recall:.3f}  SAPI fpr={fpr:.4f}")
    print(f"pos scores: median={np.median(sp):.3f} min={sp.min():.3f}" if len(sp) else "no pos")
    print(f"neg scores: median={np.median(sn):.3f} max={sn.max():.3f}" if len(sn) else "no neg")
    verdict = "PASS" if recall >= 0.85 and fpr <= 0.02 else "FAIL"
    print("HOLDOUT " + verdict)


if __name__ == "__main__":
    main()
