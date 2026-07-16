# Custom "Nexus" wake-word model

A small neural detector trained locally — no cloud, no torch, near-zero CPU at
runtime. Pipeline: openWakeWord's frozen melspectrogram+embedding models
(shipped with the pip package) extract 1.28 s embedding windows; a tiny MLP
(48 hidden units, trained with scikit-learn, exported to plain numpy `.npz`)
classifies each window; the listener needs 2 consecutive frames over the
threshold to wake.

## Retrain (e.g. after changing the wake word)

```
python wakeword/datagen.py                 # synthesize positives+negatives (edge-tts, needs internet)
WW_NEG_ONLY=1 python wakeword/datagen.py   # optional: extra negatives round
python wakeword/train.py                   # -> data/wake_nexus.npz
python wakeword/holdout_test.py            # held-out check with SAPI voices
python wakeword/stream_test.py             # utterance-level streaming check
```

## Current model (2026-07-16)

- Data: 2250 positives ("Nexus"/"hey Nexus"/"नेक्सस" across 15 edge-tts voices
  × pitch/rate variants + augmentation), 4209 negatives (confusables like
  lexus/annexes/success, everyday English+Hindi speech, noise/hum/silence).
- Training held-out: recall 0.971, FPR 0.025.
- Streaming test on UNSEEN SAPI voices (threshold 0.75, patience 2):
  utterance recall 0.867, 0/72 negative fires, 0 fires over 3.6 min of
  continuous ambient speech.

## Settings (.env)

- `WAKEWORD_ENGINE=custom` — use this model ('auto' also prefers it if the
  npz exists; falls back to openwakeword/transcribe automatically).
- `CUSTOM_WAKE_THRESHOLD=0.75` — raise for fewer false wakes, lower if it
  misses you (0 = use the training-time calibrated threshold).
- `WAKEWORD_ENGINE=transcribe` — the STT+fuzzy-match engine; slightly slower
  and heavier, but best at one-breath "Nexus open chrome" commands.
