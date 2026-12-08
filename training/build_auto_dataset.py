from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sarman import worldcover as wc  # noqa: E402
from sarman.config import CLASSES, LOCAL_SCENE, PATCH  # noqa: E402
from sarman.s1_safe import GRDScene  # noqa: E402

PAD = 8
SAMPLES = 16
THRESHOLDS = {"buildings": 0.50, "plane": 0.85, "trees": 0.75, "water": 0.75}
MAX_PER_CLASS = 6000


def grid_fractions(scene: GRDScene):
    gh = len(range(0, scene.height - PATCH, PATCH))
    gw = len(range(0, scene.width - PATCH, PATCH))
    lon_fp, lat_fp = zip(*scene.footprint())
    bbox = (min(lon_fp) - 0.01, min(lat_fp) - 0.01, max(lon_fp) + 0.01, max(lat_fp) + 0.01)
    t = time.time()
    codes, tr = wc.read_mosaic(bbox, decimation=4)
    print(f"WorldCover mosaic {codes.shape} in {time.time() - t:.0f}s")
    off = (np.arange(SAMPLES) + 0.5) * PATCH / SAMPLES
    frac = np.zeros((gh, gw, len(CLASSES)), np.float32)
    for i in range(gh):
        rr = (i * PATCH + off)[None, :, None] + np.zeros((gw, SAMPLES, SAMPLES))
        cc = (np.arange(gw) * PATCH)[:, None, None] + off[None, None, :] + np.zeros((gw, SAMPLES, SAMPLES))
        lon, lat = scene.to_lonlat(rr.ravel(), cc.ravel())
        k = wc.to_sarman(wc.sample_mosaic(codes, tr, lon, lat)).reshape(gw, SAMPLES * SAMPLES)
        for c in range(len(CLASSES)):
            frac[i, :, c] = (k == c).mean(1)
    return frac


def nodata_fraction(scene: GRDScene, gh: int, gw: int):
    nod = np.zeros((gh, gw), np.float32)
    for i in range(gh):
        strip = scene._vv.read(1, window=Window(0, i * PATCH, gw * PATCH, PATCH))
        nod[i] = (strip == 0).reshape(PATCH, gw, PATCH).mean((0, 2))
    return nod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("training/cache/auto_dataset.npz"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    scene = GRDScene(LOCAL_SCENE["vv"], LOCAL_SCENE["vh"], LOCAL_SCENE["meta"])
    frac = grid_fractions(scene)
    gh, gw = frac.shape[:2]
    nod = nodata_fraction(scene, gh, gw)
    np.savez_compressed(args.out.with_name("scene_worldcover_grid.npz"), frac=frac, nodata=nod)

    chosen_idx, chosen_y = [], []
    for k, c in enumerate(CLASSES):
        ok = (frac[..., k] >= THRESHOLDS[c]) & (nod < 0.01)
        ids = np.flatnonzero(ok)
        print(f"{c:10s} candidates: {len(ids)}")
        if len(ids) > MAX_PER_CLASS:
            ids = rng.choice(ids, MAX_PER_CLASS, replace=False)
        chosen_idx.append(ids)
        chosen_y.append(np.full(len(ids), k))
    idx = np.concatenate(chosen_idx)
    y = np.concatenate(chosen_y)
    order = np.argsort(idx)
    idx, y = idx[order], y[order]
    rows, cols = np.divmod(idx, gw)

    n, size = len(idx), PATCH + 2 * PAD
    g0 = np.zeros((n, 2, size, size), np.float32)
    dn = np.zeros((n, 2, PATCH, PATCH), np.uint16)
    t = time.time()
    for j, (r, c) in enumerate(zip(rows, cols)):
        win = Window(int(c) * PATCH, int(r) * PATCH, PATCH, PATCH)
        vv, vh = scene.read(win, "gamma0", denoise=True, pad=PAD)
        g0[j, 0], g0[j, 1] = vv, vh
        a, b = scene.read_dn(win)
        dn[j, 0], dn[j, 1] = a, b
        if (j + 1) % 2000 == 0:
            print(f"  {j + 1}/{n}  {time.time() - t:.0f}s")
    lon, lat = scene.to_lonlat(rows * PATCH + PATCH / 2, cols * PATCH + PATCH / 2)
    np.savez_compressed(args.out, gamma0=g0, dn=dn, y=y, idx=idx, rows=rows, cols=cols, lon=lon, lat=lat,
                        purity=frac[rows, cols], classes=np.array(CLASSES), pad=PAD, grid_w=gw)
    print(f"saved {n} patches -> {args.out}")
    for k, c in enumerate(CLASSES):
        print(f"  {c:10s} {int((y == k).sum())}")


if __name__ == "__main__":
    main()
