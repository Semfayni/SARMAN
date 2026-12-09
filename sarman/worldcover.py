from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .preprocess import apply_affine
from .config import CLASSES

URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"

WC_NAMES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
            60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water bodies",
            90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen"}

WC_TO_SARMAN = {10: CLASSES.index("trees"), 20: CLASSES.index("plane"), 30: CLASSES.index("plane"),
                40: CLASSES.index("plane"), 50: CLASSES.index("buildings"), 60: CLASSES.index("plane"),
                70: -1, 80: CLASSES.index("water"), 90: CLASSES.index("plane"), 95: CLASSES.index("trees"),
                100: CLASSES.index("plane")}

_LUT = np.full(256, -1, np.int16)
for _code, _k in WC_TO_SARMAN.items():
    _LUT[_code] = _k


def to_sarman(codes: np.ndarray) -> np.ndarray:
    return _LUT[codes.astype(np.uint8)]


def tile_name(lon: float, lat: float) -> str:
    la = int(math.floor(lat / 3) * 3)
    lo = int(math.floor(lon / 3) * 3)
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"


@lru_cache(maxsize=16)
def _open(tile: str):
    import rasterio

    env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR")
    env.__enter__()
    return rasterio.open(URL.format(tile=tile))


def sample_points(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    from rasterio.windows import Window

    lon, lat = np.asarray(lon, float).ravel(), np.asarray(lat, float).ravel()
    out = np.zeros(lon.shape, np.uint8)
    tiles = np.array([tile_name(a, b) for a, b in zip(lon, lat)])
    for t in np.unique(tiles):
        m = tiles == t
        src = _open(t)
        inv = ~src.transform
        cols, rows = apply_affine(inv, lon[m], lat[m])
        rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
        r0, r1 = rows.min(), rows.max() + 1
        vals = np.zeros(m.sum(), np.uint8)
        step = 4000
        for rs in range(r0, r1, step):
            sel = (rows >= rs) & (rows < rs + step)
            if not sel.any():
                continue
            cc0, cc1 = cols[sel].min(), cols[sel].max() + 1
            rr1 = min(rs + step, r1)
            block = src.read(1, window=Window(cc0, rs, cc1 - cc0, rr1 - rs))
            vals[sel] = block[rows[sel] - rs, cols[sel] - cc0]
        out[m] = vals
    return out


def read_mosaic(bbox: tuple[float, float, float, float], decimation: int = 4):
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    px = 1 / 12000 * decimation
    w, s, e, n = bbox
    w, n = math.floor(w / px) * px, math.ceil(n / px) * px
    width, height = int(math.ceil((e - w) / px)), int(math.ceil((n - s) / px))
    out = np.zeros((height, width), np.uint8)
    for la in range(int(math.floor(s / 3) * 3), int(math.ceil(n / 3) * 3), 3):
        for lo in range(int(math.floor(w / 3) * 3), int(math.ceil(e / 3) * 3), 3):
            tw, ts, te, tn = max(w, lo), max(s, la), min(e, lo + 3), min(n, la + 3)
            if te <= tw or tn <= ts:
                continue
            try:
                src = _open(tile_name(lo + 0.5, la + 0.5))
            except Exception:
                continue
            c0, r0 = int(round((tw - lo) * 12000)), int(round((la + 3 - tn) * 12000))
            c1, r1 = int(round((te - lo) * 12000)), int(round((la + 3 - ts) * 12000))
            oh, ow = max(1, (r1 - r0) // decimation), max(1, (c1 - c0) // decimation)
            block = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), out_shape=(oh, ow),
                             resampling=Resampling.nearest)
            oc, orow = int(round((tw - w) / px)), int(round((n - tn) / px))
            hh, ww = min(oh, height - orow), min(ow, width - oc)
            out[orow:orow + hh, oc:oc + ww] = block[:hh, :ww]
    return out, from_origin(w, n, px, px)


def sample_mosaic(codes: np.ndarray, transform, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    inv = ~transform
    cols, rows = apply_affine(inv, lon, lat)
    rows = np.clip(np.floor(rows).astype(int), 0, codes.shape[0] - 1)
    cols = np.clip(np.floor(cols).astype(int), 0, codes.shape[1] - 1)
    return codes[rows, cols]


def read_bbox(bbox: tuple[float, float, float, float], max_px: int = 1200) -> np.ndarray:
    w, s, e, n = bbox
    nx = max_px
    ny = max(2, int(max_px * (n - s) / max(e - w, 1e-9) / math.cos(math.radians((n + s) / 2))))
    lon, lat = np.meshgrid(np.linspace(w, e, nx), np.linspace(n, s, ny))
    return sample_points(lon, lat).reshape(ny, nx)
