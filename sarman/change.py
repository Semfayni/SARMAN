from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import CLASSES


def _merc_y(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def _inv_merc_y(y):
    return np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)


def common_grid(bbox, max_px: int = 900):
    w, s, e, n = bbox
    if not (-180 <= w < e <= 180 and -85 < s < n < 85):
        raise ValueError("bbox must have positive width and height within supported map bounds")
    aspect = (_merc_y(n) - _merc_y(s)) / np.radians(e - w)
    nx = max_px if aspect <= 1 else max(2, int(max_px / aspect))
    ny = max(2, int(nx * aspect))
    lon = w + (np.arange(nx) + 0.5) * (e - w) / nx
    lat = _inv_merc_y(_merc_y(n) + (np.arange(ny) + 0.5) * (_merc_y(s) - _merc_y(n)) / ny)
    LON, LAT = np.meshgrid(lon, lat)
    lat_mid = (s + n) / 2
    cell_km2 = ((e - w) / nx * 111.32 * math.cos(math.radians(lat_mid))) * ((n - s) / ny * 110.57)
    return LON, LAT, [[s, w], [n, e]], cell_km2


def sample_on_grid(source, arr, window, cell, LON, LAT, fill=-1):
    rr, cc = source.to_rowcol(LON, LAT)
    ii = np.floor((rr - window.row_off) / cell)
    jj = np.floor((cc - window.col_off) / cell)
    h, w = arr.shape[:2]
    ok = np.isfinite(ii) & np.isfinite(jj) & (ii >= 0) & (jj >= 0) & (ii < h) & (jj < w)
    ii = np.where(ok, ii, 0).astype(int)
    jj = np.where(ok, jj, 0).astype(int)
    out = arr[ii, jj]
    if out.ndim == 3:
        out = out.copy()
        out[~ok] = 0
    elif out.dtype.kind == "f":
        out = np.where(ok, out, np.nan)
    else:
        out = np.where(ok, out, fill)
    return out


@dataclass
class ChangeResult:
    before: np.ndarray
    after: np.ndarray
    db_diff: np.ndarray | None
    bounds: list
    cell_km2: float

    @property
    def valid(self):
        return (self.before >= 0) & (self.after >= 0)

    @property
    def changed(self):
        return self.valid & (self.before != self.after)

    def transitions(self) -> np.ndarray:
        n = len(CLASSES)
        m = np.zeros((n, n))
        v = self.valid
        np.add.at(m, (self.before[v], self.after[v]), self.cell_km2)
        return m

    def summary(self) -> dict:
        v = self.valid.sum()
        return {"valid_km2": float(v * self.cell_km2), "changed_km2": float(self.changed.sum() * self.cell_km2),
                "changed_share": float(self.changed.sum() / max(v, 1))}


def comparison_issues(src_a, src_b) -> list[str]:
    issues = []
    family_a = getattr(src_a, "product_family", getattr(src_a, "kind", "unknown"))
    family_b = getattr(src_b, "product_family", getattr(src_b, "kind", "unknown"))
    if family_a != family_b:
        issues.append("product")
    spacing_a, spacing_b = src_a.pixel_size_m(), src_b.pixel_size_m()
    native_a, native_b = getattr(src_a, "native_pixel_m", spacing_a), getattr(src_b, "native_pixel_m", spacing_b)
    if not np.isclose(spacing_a, spacing_b, rtol=0.05) or not np.isclose(native_a, native_b, rtol=0.05):
        issues.append("spacing")
    ta, tb = getattr(src_a, "info", {}).get("track"), getattr(src_b, "info", {}).get("track")
    if ta is not None and tb is not None and ta != tb:
        issues.append("track")
    da, db = getattr(src_a, "pass_direction", None), getattr(src_b, "pass_direction", None)
    if da and db and da.upper() != db.upper():
        issues.append("direction")
    return issues


def compare(res_a, src_a, res_b, src_b, bbox, max_px: int = 900, thumbs=None) -> ChangeResult:
    issues = comparison_issues(src_a, src_b)
    if res_a.model_name != res_b.model_name:
        issues.append("model")
    if issues:
        raise ValueError("Scenes are not comparable: " + ", ".join(issues))
    LON, LAT, bounds, cell_km2 = common_grid(bbox, max_px)
    la = sample_on_grid(src_a, res_a.labels, res_a.window, res_a.cell, LON, LAT)
    lb = sample_on_grid(src_b, res_b.labels, res_b.window, res_b.cell, LON, LAT)
    if not ((la >= 0) & (lb >= 0)).any():
        raise ValueError("No overlapping valid SAR data in the selected area")
    diff = None
    if thumbs:
        (vv_a, f_a), (vv_b, f_b) = thumbs
        a = sample_on_grid(src_a, 10 * np.log10(np.maximum(vv_a, 1e-5)), res_a.window, f_a, LON, LAT)
        b = sample_on_grid(src_b, 10 * np.log10(np.maximum(vv_b, 1e-5)), res_b.window, f_b, LON, LAT)
        diff = b - a
    return ChangeResult(la.astype(np.int16), lb.astype(np.int16), diff, bounds, cell_km2)


def diverging_rgba(diff_db: np.ndarray, limit: float = 6.0) -> np.ndarray:
    blue, red = np.array([42, 120, 214]), np.array([227, 73, 72])
    t = np.clip(np.nan_to_num(diff_db) / limit, -1, 1)
    rgba = np.zeros(diff_db.shape + (4,), np.uint8)
    pos, neg = t > 0, t < 0
    rgba[pos, :3] = red
    rgba[neg, :3] = blue
    rgba[..., 3] = (np.clip(np.abs(t) * 1.4 - 0.25, 0, 1) * 230).astype(np.uint8)
    rgba[np.isnan(diff_db)] = 0
    return rgba
