from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from .config import PATCH
from .preprocess import read_padded

SCENE_RE = re.compile(
    r"(?P<platform>S1[ABCD])_(?P<mode>IW|EW|SM|WV)_(?P<product>GRD[HMF]|SLC_)_?"
    r"(?P<level>\d)(?P<cls>[SA])(?P<pol>SH|SV|DH|DV)_(?P<start>\d{8}T\d{6})_(?P<stop>\d{8}T\d{6})"
    r"_(?P<orbit>\d{6})_(?P<datatake>[0-9A-F]{6})"
)


def parse_scene_name(name: str) -> dict:
    m = SCENE_RE.search(name)
    if not m:
        return {"name": name}
    d = m.groupdict()
    d["name"] = name
    d["start"] = datetime.strptime(d["start"], "%Y%m%dT%H%M%S")
    d["stop"] = datetime.strptime(d["stop"], "%Y%m%dT%H%M%S")
    orbit = int(d["orbit"])
    d["absolute_orbit"] = orbit
    offsets = {"S1A": 73, "S1B": 27}
    if d["platform"] in offsets:
        d["track"] = (orbit - offsets[d["platform"]]) % 175 + 1
    return d


def _floats(text: str) -> np.ndarray:
    return np.array(text.split(), dtype=np.float64)


def _interp_rows(lines: np.ndarray, grid: np.ndarray, rows: np.ndarray) -> np.ndarray:
    if len(lines) == 1:
        return np.repeat(grid, len(rows), axis=0)
    j = np.clip(np.searchsorted(lines, rows, side="right") - 1, 0, len(lines) - 2)
    t = (rows - lines[j]) / (lines[j + 1] - lines[j])
    t = np.clip(t, 0.0, 1.0)[:, None]
    return grid[j] * (1.0 - t) + grid[j + 1] * t


@dataclass
class CalibrationLUT:
    lines: np.ndarray
    pixels: list[np.ndarray]
    luts: dict[str, list[np.ndarray]]

    @classmethod
    def from_xml(cls, path: str | Path) -> "CalibrationLUT":
        root = ET.parse(path).getroot()
        lines, pixels = [], []
        luts: dict[str, list[np.ndarray]] = {"sigma": [], "gamma": [], "beta": [], "dn": []}
        tags = {"sigma": "sigmaNought", "gamma": "gamma", "beta": "betaNought", "dn": "dn"}
        for vec in root.iter("calibrationVector"):
            lines.append(int(vec.findtext("line")))
            pixels.append(_floats(vec.findtext("pixel")))
            for k, tag in tags.items():
                luts[k].append(_floats(vec.findtext(tag)))
        return cls(np.array(lines, dtype=np.float64), pixels, luts)

    def evaluate(self, kind: str, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        per_line = np.stack([np.interp(cols, p, v) for p, v in zip(self.pixels, self.luts[kind])])
        return _interp_rows(self.lines, per_line, rows.astype(np.float64))


@dataclass
class NoiseLUT:
    lines: np.ndarray
    pixels: list[np.ndarray]
    values: list[np.ndarray]
    azimuth: list[dict] = field(default_factory=list)

    @classmethod
    def from_xml(cls, path: str | Path) -> "NoiseLUT":
        root = ET.parse(path).getroot()
        lines, pixels, values = [], [], []
        vectors = list(root.iter("noiseRangeVector")) or list(root.iter("noiseVector"))  # IPF >= 2.9 / older
        for vec in vectors:
            lines.append(int(vec.findtext("line")))
            pixels.append(_floats(vec.findtext("pixel")))
            lut = vec.findtext("noiseRangeLut") or vec.findtext("noiseLut")
            values.append(_floats(lut))
        az = []
        for vec in root.iter("noiseAzimuthVector"):
            line_text = vec.findtext("line")
            if line_text is None:
                continue
            az.append({
                "first_line": int(vec.findtext("firstAzimuthLine") or 0),
                "last_line": int(vec.findtext("lastAzimuthLine") or 10**9),
                "first_sample": int(vec.findtext("firstRangeSample") or 0),
                "last_sample": int(vec.findtext("lastRangeSample") or 10**9),
                "lines": _floats(line_text),
                "lut": _floats(vec.findtext("noiseAzimuthLut")),
            })
        return cls(np.array(lines, dtype=np.float64), pixels, values, az)

    def evaluate(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        per_line = np.stack([np.interp(cols, p, v) for p, v in zip(self.pixels, self.values)])
        noise = _interp_rows(self.lines, per_line, rows.astype(np.float64))
        if self.azimuth:
            az = np.ones_like(noise)
            for blk in self.azimuth:
                rmask = (rows >= blk["first_line"]) & (rows <= blk["last_line"])
                cmask = (cols >= blk["first_sample"]) & (cols <= blk["last_sample"])
                if not rmask.any() or not cmask.any():
                    continue
                vals = np.interp(rows[rmask], blk["lines"], blk["lut"])
                az[np.ix_(rmask, cmask)] = vals[:, None]
            noise = noise * az
        return noise


def _find_one(folder: Path, pattern: str) -> Path | None:
    hits = sorted(folder.glob(pattern))
    return hits[0] if hits else None


def _resolve_safe(meta: Path | None) -> Path | None:
    if meta is None:
        return None
    meta = Path(meta)
    if meta.suffix.upper() == ".SAFE" and meta.is_dir():
        return meta
    hits = sorted(meta.glob("*.SAFE"))
    return hits[0] if hits else None


class GRDScene:

    kind = "grd"

    def __init__(self, vv_path: str | Path, vh_path: str | Path, meta_dir: str | Path | None = None,
                 name: str | None = None):
        self.vv_path, self.vh_path = Path(vv_path), Path(vh_path)
        self._vv = rasterio.open(self.vv_path)
        self._vh = rasterio.open(self.vh_path)
        self.width, self.height = self._vv.width, self._vv.height
        gcps, _ = self._vv.gcps
        if not gcps:
            raise ValueError("GRD GeoTIFF has no GCPs - cannot geolocate it.")
        self.gcps = gcps
        self.safe = _resolve_safe(Path(meta_dir)) if meta_dir else None
        self.name = name or (self.safe.stem if self.safe else self.vv_path.stem)
        self.info = parse_scene_name(self.name)
        self.cal: dict[str, CalibrationLUT] = {}
        self.noise: dict[str, NoiseLUT] = {}
        self.pass_direction = None
        self.pixel_m = 10.0
        if self.safe:
            manifest = self.safe / "manifest.safe"
            if manifest.exists():
                for elem in ET.parse(manifest).getroot().iter():
                    if elem.tag.split("}")[-1] == "relativeOrbitNumber" and elem.attrib.get("type") == "start":
                        self.info["track"] = int(elem.text)
                        break
            for pol in ("vv", "vh"):
                c = _find_one(self.safe / "annotation" / "calibration", f"calibration-*-{pol}-*.xml")
                n = _find_one(self.safe / "annotation" / "calibration", f"noise-*-{pol}-*.xml")
                if c:
                    self.cal[pol] = CalibrationLUT.from_xml(c)
                if n:
                    self.noise[pol] = NoiseLUT.from_xml(n)
            ann = _find_one(self.safe / "annotation", "s1*-vv-*.xml")
            if ann:
                root = ET.parse(ann).getroot()
                self.pass_direction = root.findtext(".//pass")
                spacing = root.findtext(".//rangePixelSpacing")
                if spacing:
                    self.pixel_m = float(spacing)
        self._build_geo()

    def pixel_size_m(self) -> float:
        return self.pixel_m

    @classmethod
    def from_safe(cls, safe_dir: str | Path) -> "GRDScene":
        safe = Path(safe_dir)
        vv = _find_one(safe / "measurement", "*-vv-*.tif*")
        vh = _find_one(safe / "measurement", "*-vh-*.tif*")
        if not vv or not vh:
            raise FileNotFoundError(f"VV/VH measurement files not found in {safe}")
        return cls(vv, vh, safe, safe.stem)

    def close(self):
        self._vv.close()
        self._vh.close()

    @property
    def calibrated(self) -> bool:
        return "vv" in self.cal and "vh" in self.cal

    def _build_geo(self):
        rc = np.array([[g.col, g.row] for g in self.gcps])
        ll = np.array([[g.x, g.y] for g in self.gcps])
        self._fwd = LinearNDInterpolator(rc, ll)
        self._fwd_nn = NearestNDInterpolator(rc, ll)
        self._inv = LinearNDInterpolator(ll, rc)
        self._inv_nn = NearestNDInterpolator(ll, rc)

    def to_lonlat(self, row, col):
        pts = np.column_stack([np.ravel(col), np.ravel(row)]).astype(np.float64)
        out = self._fwd(pts)
        bad = np.isnan(out[:, 0])
        if bad.any():
            out[bad] = self._fwd_nn(pts[bad])
        return out[:, 0].reshape(np.shape(row)), out[:, 1].reshape(np.shape(row))

    def to_rowcol(self, lon, lat):
        pts = np.column_stack([np.ravel(lon), np.ravel(lat)]).astype(np.float64)
        out = self._inv(pts)
        return out[:, 1].reshape(np.shape(lon)), out[:, 0].reshape(np.shape(lon))

    def footprint(self) -> list[tuple[float, float]]:
        corners_r = [0, 0, self.height - 1, self.height - 1, 0]
        corners_c = [0, self.width - 1, self.width - 1, 0, 0]
        lon, lat = self.to_lonlat(np.array(corners_r), np.array(corners_c))
        return list(zip(lon.tolist(), lat.tolist()))

    def window_from_bbox(self, bbox: tuple[float, float, float, float], snap: int = PATCH) -> Window | None:
        w, s, e, n = bbox
        t = np.linspace(0, 1, 50)
        lon = np.concatenate([w + (e - w) * t, np.full_like(t, e), e - (e - w) * t, np.full_like(t, w)])
        lat = np.concatenate([np.full_like(t, s), s + (n - s) * t, np.full_like(t, n), n - (n - s) * t])
        r, c = self.to_rowcol(lon, lat)
        ok = ~np.isnan(r)
        if not ok.any():
            return None
        r0, r1 = np.floor(r[ok].min()), np.ceil(r[ok].max())
        c0, c1 = np.floor(c[ok].min()), np.ceil(c[ok].max())
        r0, c0 = max(0, int(r0) // snap * snap), max(0, int(c0) // snap * snap)
        r1, c1 = min(self.height, int(r1)), min(self.width, int(c1))
        hh = (r1 - r0) // snap * snap
        ww = (c1 - c0) // snap * snap
        if hh < snap or ww < snap:
            return None
        return Window(c0, r0, ww, hh)

    def full_window(self, snap: int = PATCH) -> Window:
        return Window(0, 0, self.width // snap * snap, self.height // snap * snap)

    def read_dn(self, window: Window, pad: int = 0) -> tuple[np.ndarray, np.ndarray]:
        win = Window(window.col_off - pad, window.row_off - pad, window.width + 2 * pad, window.height + 2 * pad)
        vv = read_padded(self._vv, win, 0.0)
        vh = read_padded(self._vh, win, 0.0)
        return vv, vh

    def read(self, window: Window, radiometry: str = "gamma0", denoise: bool = True,
             pad: int = 0) -> tuple[np.ndarray, np.ndarray]:
        vv_dn, vh_dn = self.read_dn(window, pad)
        if radiometry == "dn":
            return vv_dn, vh_dn
        if not self.calibrated:
            raise RuntimeError("Calibration XML not available for this scene; use radiometry='dn'.")
        kind = {"gamma0": "gamma", "sigma0": "sigma", "beta0": "beta"}[radiometry]
        rows = np.arange(window.row_off - pad, window.row_off + window.height + pad, dtype=np.float64)
        cols = np.arange(window.col_off - pad, window.col_off + window.width + pad, dtype=np.float64)
        rows_c = np.clip(rows, 0, self.height - 1)
        cols_c = np.clip(cols, 0, self.width - 1)
        out = []
        for pol, dn in (("vv", vv_dn), ("vh", vh_dn)):
            power = dn.astype(np.float64) ** 2
            if denoise and pol in self.noise:
                power = power - self.noise[pol].evaluate(rows_c, cols_c)
            a = self.cal[pol].evaluate(kind, rows_c, cols_c)
            val = power / (a * a)
            val = np.where(dn > 0, np.maximum(val, 1e-5), np.nan)  # dn == 0: no data
            out.append(val.astype(np.float32))
        return out[0], out[1]

    def describe(self) -> dict:
        d = {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "calibrated": self.calibrated,
            "pass": self.pass_direction,
        }
        d.update({k: v for k, v in self.info.items() if k in ("platform", "mode", "start", "absolute_orbit", "track")})
        return d
