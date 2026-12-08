from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sarman.config import CLASSES, LOCAL_SCENE, PATCH  # noqa: E402
from sarman.s1_safe import GRDScene  # noqa: E402

GRID_X = 416  # patches per row in PATCHES.py
PAD = 8


def collect_labels(label_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    idx, lab = [], []
    for k, c in enumerate(CLASSES):
        folder = label_dir / c
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for f in folder.iterdir():
            if f.stem.isdigit():
                idx.append(int(f.stem))
                lab.append(k)
    idx, lab = np.array(idx), np.array(lab)
    order = np.argsort(idx)
    return idx[order], lab[order]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True, help="folder with buildings/plane/trees/water")
    ap.add_argument("--out", type=Path, default=Path("training/cache/dataset.npz"))
    args = ap.parse_args()

    idx, y = collect_labels(args.labels)
    scene = GRDScene(LOCAL_SCENE["vv"], LOCAL_SCENE["vh"], LOCAL_SCENE["meta"])
    n, size = len(idx), PATCH + 2 * PAD
    dn = np.zeros((n, 2, PATCH, PATCH), np.uint16)
    g0 = np.zeros((n, 2, size, size), np.float32)
    rows, cols = np.divmod(idx, GRID_X)
    for k, (r, c) in enumerate(zip(rows, cols)):
        win = Window(int(c) * PATCH, int(r) * PATCH, PATCH, PATCH)
        a, b = scene.read_dn(win)
        dn[k, 0], dn[k, 1] = a, b
        vv, vh = scene.read(win, "gamma0", denoise=True, pad=PAD)
        g0[k, 0], g0[k, 1] = vv, vh
        if (k + 1) % 1000 == 0:
            print(f"{k + 1}/{n}")
    lon, lat = scene.to_lonlat(rows * PATCH + PATCH / 2, cols * PATCH + PATCH / 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, dn=dn, gamma0=g0, y=y, idx=idx, rows=rows, cols=cols, lon=lon, lat=lat,
                        classes=np.array(CLASSES), pad=PAD)
    print(f"saved {n} patches -> {args.out}")
    for k, c in enumerate(CLASSES):
        print(f"  {c:10s} {int((y == k).sum())}")


if __name__ == "__main__":
    main()
