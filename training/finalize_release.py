import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from training.experiments import to_markdown  # noqa: E402
from sarman.config import MODELS_DIR, ROOT  # noqa: E402


def main():
    path = MODELS_DIR / "sarman_v3_multires.json"
    card = json.loads(path.read_text(encoding="utf-8"))
    scores = card["metrics"]["test"]
    if scores["auto"]["accuracy"] < 0.95 or scores["auto_30m"]["accuracy"] < 0.90 or scores["map"]["accuracy"] < 0.85:
        raise SystemExit("Model did not meet the release checks; keep the previous default")
    card["recommended"] = True
    card["input"]["pixel_spacing_m"] = 10.0
    card["validation_scope"] = {
        "reference": "ESA WorldCover 2021 v200, also the training label source",
        "scene_date": "2025-11-24", "region": "Kyiv, Ukraine",
        "independent_field_validation": False,
        "real_opera_validation": False,
        "coarse_test": "3x3 linear-power average followed by bilinear interpolation to the input grid",
    }
    path.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    experiments = MODELS_DIR / "experiments.json"
    rows = json.loads(experiments.read_text(encoding="utf-8"))
    rows = [r for r in rows if not r.get("multires")]
    rows.append(card["metrics"])
    experiments.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "docs/EXPERIMENTS.md").write_text(to_markdown(rows), encoding="utf-8")
    print("Recommended model and experiment summary updated")


if __name__ == "__main__":
    main()
