from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sarman.change import common_grid, sample_on_grid  # noqa: E402
from sarman.classifier import SARClassifier, colorize, list_models, read_thumbnail, window_bbox  # noqa: E402
from sarman.config import LOCAL_SCENE, MODELS_DIR, ROOT  # noqa: E402
from sarman.preprocess import composite_rgb  # noqa: E402
from sarman.s1_safe import GRDScene  # noqa: E402
from training.train import block_split, metrics  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
IMG = ROOT / "docs" / "img"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="only evaluate this model file stem, preserving existing results")
    args = ap.parse_args()
    cards = [c for c in list_models() if not args.model or Path(c["path"]).stem == args.model]
    if not cards:
        ap.error("model not found")
    scene = GRDScene(LOCAL_SCENE["vv"], LOCAL_SCENE["vh"], LOCAL_SCENE["meta"])
    grid = np.load(CACHE / "scene_worldcover_grid.npz")
    frac, nod = grid["frac"], grid["nodata"]
    gh, gw = frac.shape[:2]
    rows, cols = np.mgrid[0:gh, 0:gw]
    test = (block_split(rows, cols) == 2) & (nod < 0.01) & (frac.sum(-1) > 0.9)
    ref = frac.argmax(-1)
    win = scene.full_window()
    IMG.mkdir(parents=True, exist_ok=True)

    view = window_bbox(scene, win)
    LON, LAT, bounds, _ = common_grid(view, 1400)
    vv, vh, f, _ = read_thumbnail(scene, win, 1600)
    comp = np.dstack([composite_rgb(vv, vh), np.where(np.isnan(vv), 0, 255).astype(np.uint8)])
    Image.fromarray(sample_on_grid(scene, comp, win, f, LON, LAT)).save(IMG / "kyiv_sar.png")
    ref_full = np.where(nod < 0.5, ref, -1)
    Image.fromarray(sample_on_grid(scene, colorize(ref_full), win, 64, LON, LAT)).save(IMG / "kyiv_worldcover.png")

    previous = MODELS_DIR / "map_evaluation.json"
    out = json.loads(previous.read_text(encoding="utf-8")) if args.model and previous.exists() else {}
    for card in cards:
        clf = SARClassifier(card)
        res = clf.classify(scene, win, stride=64, progress=lambda p, m: print(f"\r{card['name']}: {m}", end=""))
        print()
        lab = res.labels[:gh, :gw]
        ok = test & (lab >= 0)
        m_all = metrics(ref[ok], lab[ok])
        pure = ok & (frac.max(-1) >= 0.75)
        m_pure = metrics(ref[pure], lab[pure])
        out[card["name"]] = {"map": m_all, "map_pure": m_pure, "seconds": round(res.seconds, 1)}
        print(f"  map (all test cells) acc={m_all['accuracy']:.3f}  pure cells acc={m_pure['accuracy']:.3f}  "
              f"[{res.seconds:.0f}s]")
        tag = Path(card["path"]).stem
        Image.fromarray(sample_on_grid(scene, res.color_image(), win, 64, LON, LAT)).save(IMG / f"kyiv_{tag}.png")

    (MODELS_DIR / "map_evaluation.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for card in list_models():
        if card["name"] not in out or not card["path"].endswith(".keras"):
            continue
        js = Path(card["path"]).with_suffix(".json")
        if js.exists():
            c = json.loads(js.read_text(encoding="utf-8"))
            c["metrics"].setdefault("test", {})["map"] = out[card["name"]]["map"]
            js.write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")
    exp_file = MODELS_DIR / "experiments.json"
    if exp_file.exists():
        exps = json.loads(exp_file.read_text(encoding="utf-8"))
        match = {"Original v2 (saved file)": "SARMAN-CNN v2 (original)"}
        for e in exps:
            name = match.get(e["model"])
            if e["model"] == "CNN v3" and e["features"] == "db3":
                name = next((n for n in out if ("hand-made" if e["labels"] == "manual" else "WorldCover") in n
                             and ("10+30 m" in n) == bool(e.get("multires"))), None)
            if name in out:
                e["test"]["map"] = out[name]["map"]
        exp_file.write_text(json.dumps(exps, indent=1, ensure_ascii=False), encoding="utf-8")
    v2 = MODELS_DIR / "v2_evaluation.json"
    if v2.exists() and "SARMAN-CNN v2 (original)" in out:
        d = json.loads(v2.read_text(encoding="utf-8"))
        d["test"]["map"] = out["SARMAN-CNN v2 (original)"]["map"]
        v2.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved models/map_evaluation.json and docs/img/*.png")


if __name__ == "__main__":
    main()
