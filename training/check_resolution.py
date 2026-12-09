from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sarman.classifier import SARClassifier  # noqa: E402
from sarman.preprocess import db3_features, simulate_coarse  # noqa: E402
from training.train import block_split, load, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/sarman_v3.json")
    ap.add_argument("--limit", type=int, default=512)
    ap.add_argument("--out")
    args = ap.parse_args()
    card_path = Path(args.model)
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["path"] = str(card_path.parent / card["file"])
    clf = SARClassifier(card)
    data = load("auto")
    idx = np.flatnonzero(block_split(data["rows"], data["cols"]) == 2)
    idx = np.random.default_rng(42).permutation(idx)[:args.limit]
    out = {}
    for label, factor in (("native_10m", 1), ("simulated_30m", 3)):
        x = []
        for patch in data["gamma0"][idx]:
            vv, vh = patch
            if factor > 1:
                vv, vh = simulate_coarse(vv, factor), simulate_coarse(vh, factor)
            x.append(db3_features(vv, vh, card["input"].get("norm"), pad=int(data["pad"])))
        out[label] = metrics(data["y"][idx], clf.predict(np.stack(x)).argmax(1))
        print(label, out[label]["accuracy"], out[label]["macro_f1"], flush=True)
    out["note"] = "Same held-out patches, power averaged 3x3 and bilinearly upsampled. Not real RTC validation."
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    if out["simulated_30m"]["accuracy"] < 0.85:
        raise SystemExit("FAIL: simulated coarse-resolution accuracy below 85%")


if __name__ == "__main__":
    main()
