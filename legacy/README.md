# Original research version (v2, February 2026)

The first SARMAN prototype, kept unchanged for comparison.

| File | What it did |
|---|---|
| `PATCHES.py` | Cut the VV/VH scene into 64×64 patches, min-max scaled, saved as JPEG |
| `SARLEARNING.py` | Trained the v2 CNN on hand-sorted patch folders |
| `SARTEST.py` | Classified one patch (`test1.jpg`) |
| `FULLMAP.py` | Stitched patch predictions into a full-scene map |
| `test1–3.jpg` | Sample patches in the v2 input format |

The trained v2 model is `models/SAR_classifier_model_v2.keras`. The app can
still run it ("SARMAN-CNN v2 (original)") through the same JPEG-style input
in `sarman/preprocess.py::legacy_patch`.

Why it was replaced: under a stricter test (10 km blocks the model never saw,
scored against ESA WorldCover) v2 reached 59.1% agreement. See
[`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md).
