from __future__ import annotations

import os
from pathlib import Path

PATCH = 64  # 64 px * 10 m = 640 m

CLASSES = ["buildings", "plane", "trees", "water"]  # model output order

CLASS_INFO = {
    "buildings": {"ua": "Забудова", "en": "Built-up", "color": "#D1495B"},
    "plane": {"ua": "Поля та луки", "en": "Fields & grassland", "color": "#C98500"},
    "trees": {"ua": "Ліс", "en": "Forest", "color": "#2E7D32"},
    "water": {"ua": "Вода", "en": "Water", "color": "#1F6FB2"},
}

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = Path(os.environ.get("SARMAN_DATA", ROOT / "sar_data"))
SCENES_DIR = DATA_DIR / "scenes"
RESULTS_DIR = DATA_DIR / "results"

LOCAL_SCENE = {
    "name": "S1C_IW_GRDH_1SDV_20251124T154507_20251124T154532_005158_00A3AF_5ED7",
    "vv": ROOT / "images" / "VV.tiff",
    "vh": ROOT / "images" / "VH.tiff",
    "meta": ROOT / "training" / "scene_meta",
}


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


CLASS_RGB = [hex_to_rgb(CLASS_INFO[c]["color"]) for c in CLASSES]


def class_label(name: str, lang: str = "ua") -> str:
    return CLASS_INFO[name][lang]
