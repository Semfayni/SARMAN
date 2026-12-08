from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
from rasterio.windows import Window  # noqa: E402

from .config import CLASS_RGB, CLASSES, MODELS_DIR, PATCH  # noqa: E402
from .preprocess import db3_features, legacy_patch  # noqa: E402

Progress = Callable[[float, str], None]

LEGACY_CARD = {
    "name": "SARMAN-CNN v2 (original)",
    "file": str(MODELS_DIR / "SAR_classifier_model_v2.keras"),
    "classes": CLASSES,
    "input": {"patch": PATCH, "features": "legacy", "radiometry": "dn", "jpeg": True, "speckle": "none"},
    "metrics": {},
}


def list_models() -> list[dict]:
    cards = []
    for js in sorted(MODELS_DIR.glob("*.json")):
        try:
            card = json.loads(js.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "input" not in card or "file" not in card:
            continue
        path = Path(card["file"])
        card["path"] = str(path if path.is_absolute() else js.parent / path)
        if Path(card["path"]).exists():
            cards.append(card)
    cards.sort(key=lambda c: (bool(c.get("recommended")), c.get("created", "")), reverse=True)
    legacy = dict(LEGACY_CARD, path=LEGACY_CARD["file"])
    legacy_metrics = MODELS_DIR / "v2_evaluation.json"
    if legacy_metrics.exists():
        legacy["metrics"] = json.loads(legacy_metrics.read_text(encoding="utf-8"))
    if Path(legacy["path"]).exists():
        cards.append(legacy)
    return cards


@dataclass
class ClassificationResult:
    probs: np.ndarray
    valid: np.ndarray
    window: Window
    cell: int
    model_name: str
    source_name: str
    pixel_m: float
    seconds: float = 0.0
    n_patches: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def labels(self) -> np.ndarray:
        lab = self.probs.argmax(-1).astype(np.int16)
        lab[~self.valid] = -1
        return lab

    @property
    def confidence(self) -> np.ndarray:
        conf = self.probs.max(-1)
        conf[~self.valid] = np.nan
        return conf

    def cell_area_km2(self) -> float:
        return (self.cell * self.pixel_m) ** 2 / 1e6

    def stats(self) -> list[dict]:
        lab = self.labels
        n_valid = int((lab >= 0).sum())
        out = []
        for k, c in enumerate(CLASSES):
            n = int((lab == k).sum())
            out.append({"class": c, "cells": n, "share": n / max(n_valid, 1), "area_km2": n * self.cell_area_km2(),
                        "mean_conf": float(np.nanmean(self.confidence[lab == k])) if n else float("nan")})
        return out

    def color_image(self, alpha: int = 255, min_conf: float = 0.0) -> np.ndarray:
        return colorize(self.labels, alpha, self.confidence if min_conf > 0 else None, min_conf)


def colorize(labels: np.ndarray, alpha: int = 255, conf: np.ndarray | None = None, min_conf: float = 0.0) -> np.ndarray:
    rgba = np.zeros(labels.shape + (4,), np.uint8)
    for k, rgb in enumerate(CLASS_RGB):
        m = labels == k
        rgba[m, :3] = rgb
        rgba[m, 3] = alpha
    if conf is not None and min_conf > 0:
        low = np.nan_to_num(conf, nan=0) < min_conf
        rgba[low & (labels >= 0), 3] = alpha // 4
    return rgba


class SARClassifier:
    def __init__(self, card: dict):
        import keras

        self.card = card
        self.name = card.get("name", Path(card["path"]).stem)
        self.inp = card["input"]
        self.features = self.inp["features"]
        self.model = keras.models.load_model(card["path"], compile=False)
        self.pad = 8 if self.inp.get("speckle", "none") not in ("none", "", None) else 0

    def predict(self, x: np.ndarray, batch: int = 512) -> np.ndarray:
        if len(x) == 0:
            return np.zeros((0, len(CLASSES)), np.float32)
        return self.model.predict(x.astype(np.float32), batch_size=batch, verbose=0)

    def features_for_strip(self, source, strip: Window, positions, radiometry=None):
        if self.features == "db3" and hasattr(source, "pixel_size_m"):
            expected = self.inp.get("pixel_spacing_m", 10.0)
            if not np.isclose(source.pixel_size_m(), expected, rtol=0.05):
                raise ValueError(f"Model expects a {expected:g} m input grid. Resample linear power first; "
                                 "keep the original native spacing in the product metadata.")
        if self.features == "legacy":
            vv, vh = source.read_dn(strip)
            x = np.stack([legacy_patch(vv[r:r + PATCH, c:c + PATCH].astype(np.float64),
                                       vh[r:r + PATCH, c:c + PATCH].astype(np.float64),
                                       jpeg=self.inp.get("jpeg", True)) for r, c in positions])
            nod = np.array([(vv[r:r + PATCH, c:c + PATCH] <= 0).mean() for r, c in positions])
            return x, nod
        vv, vh = source.read(strip, radiometry or self.inp.get("radiometry", "gamma0"),
                             self.inp.get("denoise", True), pad=self.pad)
        nod_full = ~np.isfinite(vv) | ~np.isfinite(vh) | (vv <= 0) | (vh <= 0)
        if self.pad:
            nod_full = nod_full[self.pad:-self.pad, self.pad:-self.pad]
        feats = db3_features(vv, vh, self.inp.get("norm"), self.inp.get("speckle", "none"), self.pad)
        x = np.stack([feats[r:r + PATCH, c:c + PATCH] for r, c in positions])
        nod = np.array([nod_full[r:r + PATCH, c:c + PATCH].mean() for r, c in positions])
        return x, nod

    def classify_patch_image(self, rgb: np.ndarray) -> np.ndarray:
        x = rgb.astype(np.float32)
        if x.max() > 1.5:
            x = x / 255.0
        return self.predict(x[None])[0]

    def classify(self, source, window: Window | None = None, stride: int = PATCH, batch: int = 1024,
                 progress: Progress | None = None, max_nodata: float = 0.5) -> ClassificationResult:
        progress = progress or (lambda f, m="": None)
        window = window or source.full_window()
        H, W = int(window.height), int(window.width)
        if min(H, W) < PATCH:
            raise ValueError("area must contain at least one 64x64 pixel patch")
        if stride not in (PATCH, PATCH // 2, PATCH // 4):
            raise ValueError("stride must be 64, 32 or 16")
        cell = stride
        k = PATCH // cell
        gh, gw = (H - PATCH) // stride + 1, (W - PATCH) // stride + 1
        acc = np.zeros((H // cell, W // cell, len(CLASSES)), np.float32)
        cnt = np.zeros((H // cell, W // cell), np.float32)
        rows_per_strip = max(1, 2048 // stride)
        t0 = time.time()
        n_done = 0
        for g0 in range(0, gh, rows_per_strip):
            g1 = min(gh, g0 + rows_per_strip)
            r0 = g0 * stride
            strip_h = (g1 - 1 - g0) * stride + PATCH
            strip = Window(window.col_off, window.row_off + r0, W, strip_h)
            positions = [((i - g0) * stride, j * stride) for i in range(g0, g1) for j in range(gw)]
            x, nod = self.features_for_strip(source, strip, positions)
            p = self.predict(x, batch)
            p[nod > max_nodata] = 0
            for (pr, pc), prob, bad in zip(positions, p, nod > max_nodata):
                if bad:
                    continue
                ci, cj = (r0 + pr) // cell, pc // cell
                acc[ci:ci + k, cj:cj + k] += prob
                cnt[ci:ci + k, cj:cj + k] += 1
            n_done += len(positions)
            el = time.time() - t0
            progress(g1 / gh, f"{n_done:,} patches  ·  {n_done / max(el, 1e-3):,.0f} patches/s")
        valid = cnt > 0
        probs = np.where(valid[..., None], acc / np.maximum(cnt, 1)[..., None], 0).astype(np.float32)
        pixel_m = source.pixel_size_m() if hasattr(source, "pixel_size_m") else 10.0
        return ClassificationResult(probs, valid, window, cell, self.name, source.name, pixel_m,
                                    seconds=time.time() - t0, n_patches=n_done)


def read_thumbnail(source, window: Window, max_px: int = 1400):
    from .config import DATA_DIR

    tag = f"{source.name}_{int(window.col_off)}_{int(window.row_off)}_{int(window.width)}_{int(window.height)}_{max_px}"
    cache = DATA_DIR / "cache" / f"thumb_{tag}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["vv"], d["vh"], int(d["f"]), str(d["rad"])
    vv, vh, f, rad = _read_thumbnail(source, window, max_px)
    if window.width * window.height > 4_000_000:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, vv=vv, vh=vh, f=f, rad=rad)
    return vv, vh, f, rad


def _read_thumbnail(source, window: Window, max_px: int = 1400):
    from rasterio.enums import Resampling

    f = max(1, math.ceil(max(window.width, window.height) / max_px))
    oh, ow = max(1, int(window.height // f)), max(1, int(window.width // f))
    if getattr(source, "kind", "") == "grd":
        vv = source._vv.read(1, window=window, out_shape=(oh, ow), resampling=Resampling.average).astype(np.float64)
        vh = source._vh.read(1, window=window, out_shape=(oh, ow), resampling=Resampling.average).astype(np.float64)
        if not source.calibrated:
            return vv, vh, f, "dn"
        rows = window.row_off + (np.arange(oh) + 0.5) * window.height / oh
        cols = window.col_off + (np.arange(ow) + 0.5) * window.width / ow
        out = []
        for pol, dn in (("vv", vv), ("vh", vh)):
            power = dn ** 2
            if pol in source.noise:
                power = power - source.noise[pol].evaluate(rows, cols)
            a = source.cal[pol].evaluate("gamma", rows, cols)
            out.append(np.where(dn > 0, np.maximum(power / (a * a), 1e-5), np.nan).astype(np.float32))
        return out[0], out[1], f, "gamma0"
    vv = source._vv.read(1, window=window, out_shape=(oh, ow), resampling=Resampling.average).astype(np.float32)
    vh = source._vh.read(1, window=window, out_shape=(oh, ow), resampling=Resampling.average).astype(np.float32)
    if source.units == "db":
        vv, vh = 10 ** (vv / 10), 10 ** (vh / 10)
    elif source.units == "amplitude":
        vv, vh = vv * vv, vh * vh
    vv[~(vv > 0)] = np.nan
    vh[~(vh > 0)] = np.nan
    return vv, vh, f, "gamma0"


def window_bbox(source, window: Window) -> tuple[float, float, float, float]:
    r = np.array([0, 0, window.height, window.height]) + window.row_off
    c = np.array([0, window.width, window.width, 0]) + window.col_off
    lon, lat = source.to_lonlat(r, c)
    return float(np.min(lon)), float(np.min(lat)), float(np.max(lon)), float(np.max(lat))


def geocode(source, arr: np.ndarray, window: Window, cell: float, max_px: int = 1000, bbox=None):
    from .change import common_grid, sample_on_grid

    LON, LAT, bounds, _ = common_grid(bbox or window_bbox(source, window), max_px)
    return sample_on_grid(source, arr, window, cell, LON, LAT, fill=0), bounds
