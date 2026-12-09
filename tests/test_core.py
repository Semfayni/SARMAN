from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sarman.config import CLASSES, LOCAL_SCENE, PATCH  # noqa: E402
from sarman.preprocess import db3_features, legacy_patch, lin_to_db  # noqa: E402
from sarman.s1_safe import CalibrationLUT, NoiseLUT, parse_scene_name  # noqa: E402


def test_calibration_lut_is_bilinear():
    lut = CalibrationLUT(lines=np.array([0.0, 100.0]), pixels=[np.array([0.0, 10.0])] * 2,
                         luts={"gamma": [np.array([1.0, 3.0]), np.array([5.0, 7.0])]})
    out = lut.evaluate("gamma", np.array([0.0, 50.0, 100.0]), np.array([0.0, 5.0, 10.0]))
    assert out.shape == (3, 3)
    assert out[0, 0] == pytest.approx(1.0)
    assert out[2, 2] == pytest.approx(7.0)
    assert out[1, 1] == pytest.approx(4.0)


def test_noise_azimuth_blocks_multiply_only_their_swath():
    noise = NoiseLUT(lines=np.array([0.0, 10.0]), pixels=[np.array([0.0, 9.0])] * 2,
                     values=[np.array([2.0, 2.0])] * 2,
                     azimuth=[{"first_line": 0, "last_line": 10, "first_sample": 0, "last_sample": 4,
                               "lines": np.array([0.0, 10.0]), "lut": np.array([0.5, 0.5])}])
    out = noise.evaluate(np.arange(3.0), np.arange(10.0))
    assert np.allclose(out[:, :5], 1.0)
    assert np.allclose(out[:, 5:], 2.0)


def test_parse_scene_name():
    d = parse_scene_name("S1C_IW_GRDH_1SDV_20251124T154507_20251124T154532_005158_00A3AF_5ED7")
    assert d["platform"] == "S1C" and d["mode"] == "IW" and d["pol"] == "DV"
    assert d["start"] == datetime(2025, 11, 24, 15, 45, 7)
    assert d["absolute_orbit"] == 5158


def test_legacy_patch_matches_original_patches_py():
    rng = np.random.default_rng(0)
    vv = rng.integers(1, 4000, (PATCH, PATCH)).astype(np.float64)
    vh = rng.integers(1, 900, (PATCH, PATCH)).astype(np.float64)

    def original(a):
        return ((a - a.min()) / (a.max() - a.min()) * 255).astype(np.uint8)

    x = legacy_patch(vv, vh, jpeg=False)
    assert x.shape == (PATCH, PATCH, 3)
    assert np.array_equal((x[..., 0] * 255).round().astype(np.uint8), original(vv))
    assert np.array_equal((x[..., 1] * 255).round().astype(np.uint8), original(vh))
    assert np.all(x[..., 2] == 0)


def test_db3_features_channels_and_norm():
    vv = np.full((PATCH, PATCH), 0.1, np.float32)
    vh = np.full((PATCH, PATCH), 0.01, np.float32)
    f = db3_features(vv, vh)
    assert f.shape == (PATCH, PATCH, 3)
    assert np.allclose(f[..., 0], -10, atol=1e-4)
    assert np.allclose(f[..., 1], -20, atol=1e-4)
    assert np.allclose(f[..., 2], -10, atol=1e-4)
    g = db3_features(vv, vh, {"mean": [-10, -20, -10], "std": [2, 2, 2]})
    assert np.allclose(g, 0, atol=1e-4)


def test_lin_to_db_handles_nan_and_zero():
    out = lin_to_db(np.array([np.nan, 0.0, 1.0]))
    assert np.isfinite(out).all() and out[2] == pytest.approx(0.0)


def test_spatial_split_keeps_blocks_together():
    from training.train import BLOCK, block_split

    rows, cols = np.mgrid[0:64, 0:64]
    s = block_split(rows.ravel(), cols.ravel())
    blocks = (rows.ravel() // BLOCK) * 1000 + cols.ravel() // BLOCK
    for b in np.unique(blocks):
        assert len(np.unique(s[blocks == b])) == 1
    assert np.array_equal(s, block_split(rows.ravel(), cols.ravel()))


def test_next_pass_forecast_uses_observed_revisit():
    from sarman.asf_client import predict_next_passes

    t0 = datetime(2026, 10, 1, 4, 2, tzinfo=timezone.utc)
    recs = [SimpleNamespace(track=138, direction="Descending", start=t0 + timedelta(days=6 * k)) for k in range(4)]
    now = t0 + timedelta(days=19)
    out = predict_next_passes(recs, now=now)
    assert out[0]["interval_days"] == 6
    assert out[0]["next"] == t0 + timedelta(days=24)


def test_bbox_to_wkt_closed_polygon():
    from sarman.asf_client import bbox_to_wkt

    w = bbox_to_wkt((30, 50, 31, 51))
    assert w.startswith("POLYGON((30 50") and w.endswith("30 50))")


@pytest.fixture()
def geotiff_pair(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    from sarman.sources import GeoTiffPair

    h = w = 256
    transform = from_origin(300000, 5600000, 10, 10)
    paths = []
    for name, val in (("x_VV.tif", 0.1), ("x_VH.tif", 0.02)):
        p = tmp_path / name
        with rasterio.open(p, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32",
                           crs="EPSG:32636", transform=transform) as dst:
            dst.write(np.full((h, w), val, np.float32), 1)
        paths.append(p)
    return GeoTiffPair(*paths)


def test_geotiff_pair_roundtrip_and_units(geotiff_pair):
    src = geotiff_pair
    assert src.units == "linear" and src.pixel_size_m() == pytest.approx(10)
    lon, lat = src.to_lonlat(np.array([10.0, 200.0]), np.array([20.0, 100.0]))
    r, c = src.to_rowcol(lon, lat)
    assert np.allclose(r, [10, 200], atol=1e-6) and np.allclose(c, [20, 100], atol=1e-6)
    vv, vh = src.read(src.full_window())
    assert np.allclose(lin_to_db(vv), -10, atol=1e-4)


def test_change_transitions_sum_to_valid_area(geotiff_pair):
    from sarman.change import compare
    from sarman.classifier import ClassificationResult, window_bbox

    src = geotiff_pair
    win = src.full_window()
    probs_a = np.zeros((4, 4, 4), np.float32)
    probs_a[..., 1] = 1
    probs_b = probs_a.copy()
    probs_b[:2, :, 1], probs_b[:2, :, 3] = 0, 1
    valid = np.ones((4, 4), bool)
    ra = ClassificationResult(probs_a, valid, win, 64, "m", "a", 10.0)
    rb = ClassificationResult(probs_b, valid, win, 64, "m", "b", 10.0)
    chg = compare(ra, src, rb, src, window_bbox(src, win), max_px=200)
    m = chg.transitions()
    assert m.sum() == pytest.approx(chg.summary()["valid_km2"])
    assert m[1, 3] > 0 and m[3, 1] == 0
    assert 0.3 < chg.summary()["changed_share"] < 0.7


needs_scene = pytest.mark.skipif(not LOCAL_SCENE["vv"].exists(), reason="bundled scene not present")


@needs_scene
def test_scene_calibration_values_are_physical():
    from sarman.s1_safe import GRDScene

    s = GRDScene(LOCAL_SCENE["vv"], LOCAL_SCENE["vh"], LOCAL_SCENE["meta"])
    r, c = s.to_rowcol(np.array([30.45]), np.array([50.85]))
    from rasterio.windows import Window

    vv, vh = s.read(Window(int(c[0]) - 32, int(r[0]) - 32, 64, 64), "gamma0")
    assert lin_to_db(np.nanmean(vv)) < -14


@needs_scene
def test_classifier_runs_on_scene_window():
    from sarman.classifier import SARClassifier, list_models
    from sarman.s1_safe import GRDScene

    cards = list_models()
    if not cards:
        pytest.skip("no models")
    s = GRDScene(LOCAL_SCENE["vv"], LOCAL_SCENE["vh"], LOCAL_SCENE["meta"])
    win = s.window_from_bbox((30.40, 50.40, 30.50, 50.46))
    clf = SARClassifier(cards[0])
    res = clf.classify(s, win, stride=32)
    assert res.probs.shape[-1] == len(CLASSES)
    assert res.labels.shape == (win.height // 32, win.width // 32)
    assert np.allclose(res.probs[res.valid].sum(-1), 1, atol=1e-3)
