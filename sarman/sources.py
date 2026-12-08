from __future__ import annotations

from pathlib import Path

import numpy as np
import re
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from .preprocess import apply_affine, read_padded
from .config import PATCH


class GeoTiffPair:
    kind = "geotiff"

    def __init__(self, vv_path: str | Path, vh_path: str | Path, units: str = "auto", name: str | None = None):
        self.vv_path, self.vh_path = Path(vv_path), Path(vh_path)
        self._vv = rasterio.open(self.vv_path)
        try:
            self._vh = rasterio.open(self.vh_path)
        except Exception:
            self._vv.close()
            raise
        if (self._vv.shape != self._vh.shape or self._vv.crs != self._vh.crs
                or self._vv.transform != self._vh.transform):
            self.close()
            raise ValueError("VV and VH must use the same pixel grid, dimensions and coordinate system.")
        if self._vv.crs is None:
            self.close()
            raise ValueError("GeoTIFF has no coordinate system. For raw GRD files use the GRD loader.")
        self.width, self.height = self._vv.width, self._vv.height
        self.crs, self.transform = self._vv.crs, self._vv.transform
        self.name = name or self.vv_path.stem.replace("_VV", "")
        self.units = self._detect_units() if units == "auto" else units
        self.pass_direction = None
        tags = self._vv.tags()
        self.product_family = tags.get("source", "OPERA_L2_RTC-S1" if self.name.startswith("OPERA") else "GeoTIFF")
        self.native_pixel_m = float(tags.get("native_spacing_m", 30 if self.name.startswith("OPERA") else self.pixel_size_m()))
        self.info = {}
        track = tags.get("track")
        match = re.search(r"_T(\d{3})_", self.name)
        if track or match:
            self.info["track"] = int(track or match.group(1))
        self.pass_direction = tags.get("direction")

    def _detect_units(self) -> str:
        tag = (self._vv.tags().get("units") or "").lower()
        if "db" in tag:
            return "db"
        h, w = min(512, self.height), min(512, self.width)
        sample = self._vv.read(1, window=Window(self.width // 2 - w // 2, self.height // 2 - h // 2, w, h))
        sample = sample[np.isfinite(sample) & (sample != 0)]
        if sample.size == 0:
            return "linear"
        med = float(np.median(sample))
        if med < 0:
            return "db"
        if med > 5:
            return "amplitude"
        return "linear"

    def close(self):
        self._vv.close()
        self._vh.close()

    calibrated = True

    def _read_raw(self, window: Window, pad: int = 0):
        win = Window(window.col_off - pad, window.row_off - pad, window.width + 2 * pad, window.height + 2 * pad)
        a = read_padded(self._vv, win, np.nan)
        b = read_padded(self._vh, win, np.nan)
        for arr, src in ((a, self._vv), (b, self._vh)):
            if src.nodata is not None and not np.isnan(src.nodata):
                arr[arr == src.nodata] = np.nan
        return a, b

    def read(self, window: Window, radiometry: str = "gamma0", denoise: bool = True, pad: int = 0):
        a, b = self._read_raw(window, pad)
        if self.units == "db":
            a, b = 10 ** (a / 10), 10 ** (b / 10)
        elif self.units == "amplitude":
            a, b = a * a, b * b
        a[a <= 0] = np.nan
        b[b <= 0] = np.nan
        return a.astype(np.float32), b.astype(np.float32)

    def read_dn(self, window: Window, pad: int = 0):
        a, b = self.read(window, pad=pad)
        return np.sqrt(np.nan_to_num(a, nan=0.0)), np.sqrt(np.nan_to_num(b, nan=0.0))

    def window_from_bbox(self, bbox, snap: int = PATCH) -> Window | None:
        w, s, e, n = transform_bounds("EPSG:4326", self.crs, *bbox)
        win = from_bounds(w, s, e, n, self.transform).round_offsets().round_lengths()
        c0, r0 = max(0, int(win.col_off)), max(0, int(win.row_off))
        c1 = min(self.width, int(win.col_off + win.width))
        r1 = min(self.height, int(win.row_off + win.height))
        ww, hh = (c1 - c0) // snap * snap, (r1 - r0) // snap * snap
        if ww < snap or hh < snap:
            return None
        return Window(c0, r0, ww, hh)

    def full_window(self, snap: int = PATCH) -> Window:
        return Window(0, 0, self.width // snap * snap, self.height // snap * snap)

    def to_lonlat(self, row, col):
        row, col = np.asarray(row, float), np.asarray(col, float)
        xs, ys = rasterio.transform.xy(self.transform, row.ravel(), col.ravel(), offset="ul")
        lon, lat = warp_transform(self.crs, "EPSG:4326", np.atleast_1d(xs), np.atleast_1d(ys))
        return np.reshape(lon, row.shape), np.reshape(lat, row.shape)

    def to_rowcol(self, lon, lat):
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        xs, ys = warp_transform("EPSG:4326", self.crs, lon.ravel(), lat.ravel())
        inv = ~self.transform
        cols, rows = apply_affine(inv, xs, ys)
        return np.reshape(rows, lon.shape), np.reshape(cols, lon.shape)

    def footprint(self):
        r = np.array([0, 0, self.height, self.height, 0])
        c = np.array([0, self.width, self.width, 0, 0])
        lon, lat = self.to_lonlat(r, c)
        return list(zip(lon.tolist(), lat.tolist()))

    def pixel_size_m(self) -> float:
        if self.crs.is_projected:
            return float(abs(self.transform.a))
        return float(abs(self.transform.a) * 111_320)

    def describe(self) -> dict:
        return {"name": self.name, "width": self.width, "height": self.height, "crs": str(self.crs),
                "units": self.units, "pixel_m": round(self.pixel_size_m(), 1)}
