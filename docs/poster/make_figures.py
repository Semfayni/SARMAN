import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from PIL import Image
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sarman.change import common_grid, sample_on_grid  # noqa: E402
from sarman.classifier import SARClassifier, colorize, list_models, read_thumbnail  # noqa: E402
from sarman.config import LOCAL_SCENE, PATCH  # noqa: E402
from sarman.preprocess import composite_rgb  # noqa: E402
from sarman.s1_safe import GRDScene  # noqa: E402

OUT = Path(__file__).resolve().parent
BBOX = (30.17, 50.28, 30.98, 50.78)


def radar_and_map(scene, clf):
    win = scene.window_from_bbox(BBOX)
    vv, vh, f, _ = read_thumbnail(scene, win, 1800)
    LON, LAT, _, _ = common_grid(BBOX, 1100)
    radar = sample_on_grid(scene, composite_rgb(vv, vh), win, f, LON, LAT)
    res = clf.classify(scene, win, stride=32)
    classes = sample_on_grid(scene, colorize(res.labels), win, res.cell, LON, LAT)[..., :3]
    empty = (radar.max(-1) == 0) | (classes.max(-1) == 0)
    top, right = 0, 0
    while empty[top:, :empty.shape[1] - right].any() and top < 60:
        top, right = top + 1, right + 1
    radar, classes = radar[top:, :radar.shape[1] - right], classes[top:, :classes.shape[1] - right]
    gap = np.full((radar.shape[0], 24, 3), 255, np.uint8)
    Image.fromarray(np.hstack([radar, gap, classes])).save(OUT / "fig1_radar_vs_sarman.png", optimize=True)


def class_examples(scene, clf):
    picks = {"buildings": (30.52, 50.45), "plane": (31.45, 50.30), "trees": (30.05, 50.62), "water": (30.47, 50.80)}
    tiles = []
    for k, (name, (lon, lat)) in enumerate(picks.items()):
        r, c = scene.to_rowcol(np.array([lon]), np.array([lat]))
        best = None
        for dr in range(-6, 7, 2):
            for dc in range(-6, 7, 2):
                win = Window(int(c[0]) + dc * PATCH - PATCH // 2, int(r[0]) + dr * PATCH - PATCH // 2, PATCH, PATCH)
                x, nod = clf.features_for_strip(scene, win, [(0, 0)])
                p = clf.predict(x)[0]
                if nod[0] == 0 and (best is None or p[k] > best[0]):
                    best = (p[k], win)
        vv, vh = scene.read(best[1], "gamma0")
        tiles.append(np.asarray(Image.fromarray(composite_rgb(vv, vh)).resize((320, 320), Image.NEAREST)))
        print(name, f"p={best[0]:.3f}")
    gap = np.full((320, 18, 3), 255, np.uint8)
    row1 = np.hstack([tiles[0], gap, tiles[1]])
    row2 = np.hstack([tiles[2], gap, tiles[3]])
    grid = np.vstack([row1, np.full((18, row1.shape[1], 3), 255, np.uint8), row2])
    Image.fromarray(grid).save(OUT / "fig2_classes.png", optimize=True)


def qr_code():
    import qrcode

    img = qrcode.make("https://github.com/Semfayni/SARMAN", box_size=12, border=1)
    img.save(OUT / "qr_github.png")


if __name__ == "__main__":
    scene = GRDScene(LOCAL_SCENE["vv"], LOCAL_SCENE["vh"], LOCAL_SCENE["meta"])
    clf = SARClassifier(list_models()[0])
    radar_and_map(scene, clf)
    class_examples(scene, clf)
    qr_code()
    print("figures saved to", OUT)
