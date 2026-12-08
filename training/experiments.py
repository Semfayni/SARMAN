from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sarman.config import CLASSES, MODELS_DIR, ROOT  # noqa: E402
from training.train import eval_sets, load, run_cnn, run_forest, run_saved  # noqa: E402

DOCS = ROOT / "docs"


def original_train_indices(folder: Path | None) -> set[int]:
    if not folder or not folder.is_dir():
        return set()
    return {int(f.stem) for c in CLASSES for f in (folder / c).glob("*.jpg") if f.stem.isdigit()}


def to_markdown(results: list[dict]) -> str:
    lines = ["# SARMAN experiments", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M}. Re-trained models use held-out spatial blocks (~10 km). "
             "The saved original model has a different training history. *manual* = hand-made labels, *auto* = WorldCover-assisted labels, "
             "*consensus* = hand labels that agree with WorldCover.", "",
             "| Model | Input | Trained on | manual | auto | auto macro-F1 | consensus | simulated 30 m | mixed map |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        t = r["test"]

        def g(k, m="accuracy"):
            return f"{t[k][m] * 100:.1f}%" if k in t else "-"
        name = r['model'] + (" + resolution augmentation" if r.get("multires") else "")
        lines.append(f"| {name} | {r['features']} | {r['labels']} | {g('manual')} | {g('auto')} | "
                     f"{g('auto', 'macro_f1')} | {g('consensus')} | {g('auto_30m')} | {g('map')} |")
    lines += ["", "Values are agreement with the stated label source. WorldCover supplies both training and test labels; "
              "this is not independent field accuracy. Simulated 30 m results are sensitivity tests, not real RTC validation.",
              "", "Per-class results of every run are in `models/experiments.json`."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original-train", type=Path, default=None,
                    help="training folder used for the original v2 model (to exclude it from its test)")
    ap.add_argument("--quick", action="store_true", help="fewer epochs, for testing the script")
    args = ap.parse_args()
    epochs = 3 if args.quick else None

    manual, auto = load("manual"), load("auto")
    sets = eval_sets(manual, auto)
    results = []

    def log(r):
        results.append(r)
        acc = {k: v["accuracy"] for k, v in r["test"].items()}
        print(f"{r['model']:28s} {r['features']:22s} {r['labels']:22s} {acc}", flush=True)
        (MODELS_DIR / "experiments.json").write_text(json.dumps(results, indent=1, ensure_ascii=False),
                                                     encoding="utf-8")

    seen = original_train_indices(args.original_train)
    v2_file = MODELS_DIR / "SAR_classifier_model_v2.keras"
    if v2_file.exists():
        excl = {"manual": np.isin(manual["idx"], list(seen)), "consensus": np.isin(manual["idx"], list(seen)),
                "auto": np.isin(auto["idx"], list(seen))}
        r = run_saved(str(v2_file), sets, "legacy", exclude=excl)
        r["model"] = "Original v2 (saved file)"
        log(r)
        (MODELS_DIR / "v2_evaluation.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    log(run_forest(manual, sets))
    log(run_forest(auto, sets))
    log(run_cnn(manual, sets, "legacy", "v2", epochs=epochs))
    log(run_cnn(manual, sets, "db3", "v3", epochs=epochs, save=str(MODELS_DIR / "sarman_v3_manual"),
                label_note="hand-made"))
    log(run_cnn(auto, sets, "legacy", "v3", epochs=epochs))
    log(run_cnn(auto, sets, "db3", "v3", epochs=epochs, save=str(MODELS_DIR / "sarman_v3"),
                label_note="WorldCover-assisted"))

    DOCS.mkdir(exist_ok=True)
    (DOCS / "EXPERIMENTS.md").write_text(to_markdown(results), encoding="utf-8")
    print("saved models/experiments.json and docs/EXPERIMENTS.md")


if __name__ == "__main__":
    main()
