from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from rasterio.windows import Window

from .config import LOCAL_SCENE, RESULTS_DIR, SCENES_DIR
from .s1_safe import GRDScene, parse_scene_name
from .sources import GeoTiffPair


def _scene_date(name: str) -> datetime | None:
    info = parse_scene_name(name)
    if "start" in info:
        return info["start"]
    m = re.search(r"(\d{8})T(\d{4,6})", name)
    if m:
        return datetime.strptime(m.group(1) + m.group(2)[:4], "%Y%m%d%H%M")
    return None


def list_scenes() -> list[dict]:
    out = []
    if LOCAL_SCENE["vv"].exists() and LOCAL_SCENE["vh"].exists():
        out.append({"kind": "grd", "name": LOCAL_SCENE["name"], "vv": str(LOCAL_SCENE["vv"]),
                    "vh": str(LOCAL_SCENE["vh"]), "meta": str(LOCAL_SCENE["meta"]), "label": "bundled",
                    "date": _scene_date(LOCAL_SCENE["name"])})
    if SCENES_DIR.exists():
        for safe in sorted(SCENES_DIR.glob("*.SAFE")):
            if (safe / ".complete").exists():
                out.append({"kind": "grd_safe", "name": safe.stem, "path": str(safe), "label": "ASF GRD",
                            "date": _scene_date(safe.stem)})
        for vv in sorted(SCENES_DIR.glob("**/*_VV.tif")):
            vh = vv.with_name(vv.name.replace("_VV.tif", "_VH.tif"))
            if vh.exists():
                name = vv.name.replace("_VV.tif", "")
                label = "OPERA RTC" if name.startswith("OPERA") else "GeoTIFF"
                out.append({"kind": "geotiff", "name": name, "vv": str(vv), "vh": str(vh), "label": label,
                            "date": _scene_date(name)})
    out.sort(key=lambda d: d["date"] or datetime.min, reverse=True)
    return out


def open_scene(desc: dict):
    kind = desc["kind"]
    if kind == "grd":
        return GRDScene(desc["vv"], desc["vh"], desc.get("meta"), desc["name"])
    if kind == "grd_safe":
        return GRDScene.from_safe(desc["path"])
    if kind == "geotiff":
        return GeoTiffPair(desc["vv"], desc["vh"], desc.get("units", "auto"), desc["name"])
    raise ValueError(kind)


def scene_key(desc: dict) -> str:
    return desc["name"]


def _result_path(desc: dict, model_name: str, window: Window, cell: int) -> Path:
    tag = re.sub(r"[^A-Za-z0-9]+", "_", model_name).strip("_")
    w = f"{int(window.col_off)}_{int(window.row_off)}_{int(window.width)}_{int(window.height)}"
    return RESULTS_DIR / f"{desc['name']}__{tag}__{w}__s{cell}.npz"


def save_result(res, desc: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _result_path(desc, res.model_name, res.window, res.cell)
    meta = {"desc": {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in desc.items()},
            "model": res.model_name, "source": res.source_name, "cell": res.cell, "pixel_m": res.pixel_m,
            "window": [res.window.col_off, res.window.row_off, res.window.width, res.window.height],
            "seconds": res.seconds, "n_patches": res.n_patches, "saved": datetime.now().isoformat()}
    np.savez_compressed(path, probs=res.probs.astype(np.float16), valid=res.valid, meta=json.dumps(meta))
    return path


def load_result(path: Path):
    from .classifier import ClassificationResult

    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    w = Window(*meta["window"])
    return ClassificationResult(d["probs"].astype(np.float32), d["valid"], w, meta["cell"], meta["model"],
                                meta["source"], meta["pixel_m"], meta["seconds"], meta["n_patches"]), meta


def find_result(desc: dict, model_name: str, window: Window, cell: int):
    path = _result_path(desc, model_name, window, cell)
    if path.exists():
        return load_result(path)[0]
    return None


def list_results() -> list[dict]:
    if not RESULTS_DIR.exists():
        return []
    out = []
    for p in sorted(RESULTS_DIR.glob("*.npz"), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(str(np.load(p)["meta"]))
            meta["path"] = str(p)
            out.append(meta)
        except Exception:
            continue
    return out
