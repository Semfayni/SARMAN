from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sarman.config import MODELS_DIR  # noqa: E402
from training.train import block_split, load  # noqa: E402


def main():
    d = load("auto")
    pad = int(d["pad"])
    g0 = d["gamma0"][:, :, pad:-pad, pad:-pad]
    vv = 10 * np.log10(np.maximum(np.nanmean(g0[:, 0], axis=(1, 2)), 1e-5))
    vh = 10 * np.log10(np.maximum(np.nanmean(g0[:, 1], axis=(1, 2)), 1e-5))
    split = block_split(d["rows"], d["cols"])
    np.savez_compressed(MODELS_DIR / "dataset_summary.npz", lon=d["lon"].astype(np.float32),
                        lat=d["lat"].astype(np.float32), y=d["y"].astype(np.int8), split=split.astype(np.int8),
                        vv_db=vv.astype(np.float32), vh_db=vh.astype(np.float32))
    for k in range(4):
        m = d["y"] == k
        print(k, f"VV {np.median(vv[m]):.1f} dB  VH {np.median(vh[m]):.1f} dB  n={m.sum()}")
    print("split counts", np.bincount(split))


if __name__ == "__main__":
    main()
