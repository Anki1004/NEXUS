"""Train the custom "nexus" wake-word classifier on openWakeWord embeddings.

Pipeline: wavs (data/wake_train/{pos,neg}) -> openWakeWord AudioFeatures
embed_clips (frozen melspec+embedding onnx shipped with the package) ->
flattened (16x96) feature vectors -> small MLP (sklearn) -> weights exported
as plain numpy .npz (manual forward pass at runtime; no sklearn needed).

Output: data/wake_nexus.npz  {w1, b1, w2, b2, mean, std, meta...}

Usage:  python wakeword/train.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SR = 16000
WIN = int(SR * 1.28)


def _load_dir(d: str) -> np.ndarray:
    clips = []
    for f in sorted(glob.glob(os.path.join(d, "*.wav"))):
        x, sr = sf.read(f, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        if len(x) != WIN:
            x = x[:WIN] if len(x) > WIN else np.pad(x, (0, WIN - len(x)))
        clips.append(x)
    return np.stack(clips) if clips else np.empty((0, WIN), dtype=np.float32)


def main() -> None:
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    pos = _load_dir(os.path.join(root, "wake_train", "pos"))
    neg = _load_dir(os.path.join(root, "wake_train", "neg"))
    print(f"clips: pos={len(pos)} neg={len(neg)}")
    if len(pos) < 100 or len(neg) < 100:
        raise SystemExit("not enough training data — run wakeword/datagen.py first")

    from openwakeword.utils import AudioFeatures

    feats = AudioFeatures(ncpu=2)
    # embed_clips returns (n_clips, n_frames, 96); 1.28s -> 16 frames of 96
    def embed(clips: np.ndarray) -> np.ndarray:
        pcm16 = np.clip(clips * 32767, -32768, 32767).astype(np.int16)
        e = feats.embed_clips(pcm16, batch_size=64)
        return e.reshape(e.shape[0], -1).astype(np.float32)

    X_pos, X_neg = embed(pos), embed(neg)
    print(f"features: pos={X_pos.shape} neg={X_neg.shape}")

    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    Xn = (X - mean) / std

    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier

    Xtr, Xte, ytr, yte = train_test_split(Xn, y, test_size=0.2, random_state=1, stratify=y)
    clf = MLPClassifier(hidden_layer_sizes=(48,), activation="relu", alpha=1e-3,
                        max_iter=400, random_state=1, early_stopping=True)
    clf.fit(Xtr, ytr)

    p_te = clf.predict_proba(Xte)[:, 1]
    pos_scores, neg_scores = p_te[yte == 1], p_te[yte == 0]
    # threshold: highest value that keeps >=97% recall, then check FPR
    ths = np.linspace(0.3, 0.95, 66)
    best = None
    for th in ths:
        recall = float((pos_scores >= th).mean())
        fpr = float((neg_scores >= th).mean())
        if recall >= 0.97:
            best = (th, recall, fpr)
    th, recall, fpr = best if best else (0.5, float((pos_scores >= .5).mean()), float((neg_scores >= .5).mean()))
    print(f"held-out: recall={recall:.3f} fpr={fpr:.4f} at threshold={th:.2f}")
    print(f"score ranges: pos median={np.median(pos_scores):.3f}  neg p99={np.percentile(neg_scores,99):.3f}")

    out = os.path.join(root, "wake_nexus.npz")
    np.savez_compressed(
        out,
        w1=clf.coefs_[0].astype(np.float32), b1=clf.intercepts_[0].astype(np.float32),
        w2=clf.coefs_[1].astype(np.float32), b2=clf.intercepts_[1].astype(np.float32),
        mean=mean.astype(np.float32), std=std.astype(np.float32),
        threshold=np.float32(th),
    )
    print("saved", out)
    print(json.dumps({"recall": recall, "fpr": fpr, "threshold": float(th),
                      "pos": len(X_pos), "neg": len(X_neg)}))


if __name__ == "__main__":
    main()
