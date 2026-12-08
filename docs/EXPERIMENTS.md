# SARMAN experiments

Generated 2026-10-26 23:06. Re-trained models use held-out spatial blocks (~10 km). The saved original model has a different training history. *manual* = hand-made labels, *auto* = WorldCover-assisted labels, *consensus* = hand labels that agree with WorldCover.

| Model | Input | Trained on | manual | auto | auto macro-F1 | consensus | simulated 30 m | mixed map |
|---|---|---|---|---|---|---|---|---|
| Original v2 (saved file) | legacy | manual (original split) | 70.8% | 59.1% | 53.8% | 73.2% | - | 50.9% |
| Random Forest (no CNN) | patch statistics of dB | manual | 66.8% | 77.1% | 65.3% | 79.8% | - | - |
| Random Forest (no CNN) | patch statistics of dB | auto | 48.2% | 98.2% | 98.1% | 95.8% | - | - |
| CNN v2 | legacy | manual | 65.8% | 59.8% | 53.8% | 70.2% | - | - |
| CNN v3 | db3 | manual | 75.3% | 73.4% | 65.3% | 82.1% | - | 55.3% |
| CNN v3 | legacy | auto | 51.0% | 89.7% | 90.0% | 90.5% | - | - |
| CNN v3 | db3 | auto | 49.0% | 98.2% | 98.6% | 97.6% | - | 89.9% |
| CNN v3 + resolution augmentation | db3 | auto | 51.0% | 97.9% | 98.2% | 97.6% | 97.9% | 88.6% |

Values are agreement with the stated label source. WorldCover supplies both training and test labels; this is not independent field accuracy. Simulated 30 m results are sensitivity tests, not real RTC validation.

Per-class results of every run are in `models/experiments.json`.
