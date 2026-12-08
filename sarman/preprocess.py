from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from .config import PATCH

DB_FLOOR = 1e-4  # -40 dB


def apply_affine(t, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return t.a * x + t.b * y + t.c, t.d * x + t.e * y + t.f


def read_padded(ds, window, fill: float, dtype=np.float32) -> np.ndarray:
    from rasterio.windows import Window

    r0, c0 = int(window.row_off), int(window.col_off)
    h, w = int(window.height), int(window.width)
    out = np.full((h, w), fill, dtype=dtype)
    rr0, cc0 = max(r0, 0), max(c0, 0)
    rr1, cc1 = min(r0 + h, ds.height), min(c0 + w, ds.width)
    if rr1 > rr0 and cc1 > cc0:
        data = ds.read(1, window=Window(cc0, rr0, cc1 - cc0, rr1 - rr0))
        out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = data
    return out


def lin_to_db(x: np.ndarray) -> np.ndarray:
    return (10.0 * np.log10(np.maximum(np.nan_to_num(x, nan=DB_FLOOR), DB_FLOOR))).astype(np.float32)


def boxcar(x: np.ndarray, size: int = 3) -> np.ndarray:
    return uniform_filter(np.nan_to_num(x, nan=0.0).astype(np.float32), size)


def lee_filter(x: np.ndarray, size: int = 5, enl: float = 4.4) -> np.ndarray:
    img = np.nan_to_num(x, nan=0.0).astype(np.float32)
    mean = uniform_filter(img, size)
    sq_mean = uniform_filter(img * img, size)
    var = np.maximum(sq_mean - mean * mean, 0.0)
    cu2 = 1.0 / enl
    ci2 = var / np.maximum(mean * mean, 1e-12)
    w = np.clip((1.0 - cu2 / np.maximum(ci2, 1e-12)) / (1.0 + cu2), 0.0, 1.0)
    return mean + w * (img - mean)


def despeckle(x: np.ndarray, method: str) -> np.ndarray:
    if method in (None, "", "none"):
        return x
    if method.startswith("lee"):
        return lee_filter(x, int(method[3:] or 5))
    if method.startswith("box"):
        return boxcar(x, int(method[3:] or 3))
    raise ValueError(f"Unknown speckle filter: {method}")


def simulate_coarse(power: np.ndarray, factor: int = 3) -> np.ndarray:
    from scipy.ndimage import zoom

    if power.ndim != 2 or min(power.shape) == 0:
        raise ValueError("power must be a nonempty 2D array")
    if not isinstance(factor, int) or factor < 1:
        raise ValueError("factor must be a positive integer")
    h, w = power.shape
    ph, pw = (-h) % factor, (-w) % factor
    a = np.pad(power.astype(np.float32), ((0, ph), (0, pw)), mode="edge")
    finite = np.isfinite(a)
    shape = (a.shape[0] // factor, factor, a.shape[1] // factor, factor)
    counts = finite.reshape(shape).sum((1, 3))
    blocks = np.where(finite, a, 0).reshape(shape).sum((1, 3)) / np.maximum(counts, 1)
    out = zoom(blocks, (factor, factor), order=1)[:h, :w].astype(np.float32)
    out[~np.isfinite(power)] = np.nan
    return out


def db3_features(vv_lin: np.ndarray, vh_lin: np.ndarray, norm: dict | None = None,
                 speckle: str = "none", pad: int = 0) -> np.ndarray:
    vv = despeckle(vv_lin, speckle)
    vh = despeckle(vh_lin, speckle)
    if pad:
        vv, vh = vv[pad:-pad, pad:-pad], vh[pad:-pad, pad:-pad]
    vv_db, vh_db = lin_to_db(vv), lin_to_db(vh)
    feats = np.stack([vv_db, vh_db, vh_db - vv_db], axis=-1)
    if norm:
        feats = (feats - np.asarray(norm["mean"], np.float32)) / np.asarray(norm["std"], np.float32)
    return feats.astype(np.float32)


def _minmax_u8(a: np.ndarray) -> np.ndarray:
    mn, mx = float(a.min()), float(a.max())
    if mx - mn == 0:
        return np.zeros(a.shape, dtype=np.uint8)
    return ((a - mn) / (mx - mn) * 255).astype(np.uint8)


def legacy_patch(vv_dn: np.ndarray, vh_dn: np.ndarray, jpeg: bool = True) -> np.ndarray:
    rgb = np.stack([_minmax_u8(vv_dn), _minmax_u8(vh_dn), np.zeros(vv_dn.shape, np.uint8)], axis=-1)
    if jpeg:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "JPEG")
        rgb = np.asarray(Image.open(buf).convert("RGB"))
    return rgb.astype(np.float32) / 255.0


def patch_grid(h: int, w: int, patch: int = PATCH, stride: int = PATCH) -> list[tuple[int, int]]:
    return [(r, c) for r in range(0, h - patch + 1, stride) for c in range(0, w - patch + 1, stride)]


def extract_patches(arr: np.ndarray, positions: list[tuple[int, int]], patch: int = PATCH) -> np.ndarray:
    return np.stack([arr[r:r + patch, c:c + patch] for r, c in positions])


def composite_rgb(vv_lin: np.ndarray, vh_lin: np.ndarray) -> np.ndarray:
    vv_db, vh_db = lin_to_db(vv_lin), lin_to_db(vh_lin)

    def stretch(x, lo, hi):
        return np.clip((x - lo) / (hi - lo), 0, 1)

    r = stretch(vv_db, -22, 0)
    g = stretch(vh_db, -28, -6)
    b = stretch(vv_db - vh_db, 2, 14)
    rgb = (np.stack([r, g, b], -1) * 255).astype(np.uint8)
    rgb[np.isnan(vv_lin)] = 0
    return rgb


def composite_from_dn(vv_dn: np.ndarray, vh_dn: np.ndarray) -> np.ndarray:
    out = []
    for a in (vv_dn, vh_dn):
        db = 20 * np.log10(np.maximum(a, 1))
        valid = db[a > 0]
        lo, hi = (np.percentile(valid, [2, 98]) if valid.size else (0, 1))
        out.append(np.clip((db - lo) / max(hi - lo, 1e-6), 0, 1))
    rgb = np.stack([out[0], out[1], np.zeros_like(out[0])], -1)
    return (rgb * 255).astype(np.uint8)
