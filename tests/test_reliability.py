from types import SimpleNamespace

import numpy as np
import pytest
from rasterio.windows import Window

from sarman.change import compare
from sarman.classifier import ClassificationResult, SARClassifier
from sarman.preprocess import simulate_coarse


def test_coarse_power_preserves_constant_and_missing_pixels():
    a = np.full((65, 67), 0.125, np.float32)
    a[4, 5] = np.nan
    b = simulate_coarse(a)
    assert b.shape == a.shape
    assert np.isnan(b[4, 5])
    assert np.allclose(b[np.isfinite(a)], 0.125)


def test_missing_vh_is_counted_as_missing_data():
    clf = SARClassifier.__new__(SARClassifier)
    clf.features, clf.pad = "db3", 0
    clf.inp = {}
    src = SimpleNamespace(read=lambda *a, **kw: (np.ones((64, 64)), np.full((64, 64), np.nan)))
    _, nodata = clf.features_for_strip(src, Window(0, 0, 64, 64), [(0, 0)])
    assert nodata[0] == 1.0


def result(name="same"):
    return ClassificationResult(np.ones((2, 2, 4), np.float32) / 4, np.ones((2, 2), bool),
                                Window(0, 0, 128, 128), 64, name, "scene", 10.0)


def test_change_rejects_grd_vs_rtc_before_sampling():
    a = SimpleNamespace(kind="grd", pixel_size_m=lambda: 10.0, info={})
    b = SimpleNamespace(kind="geotiff", pixel_size_m=lambda: 10.0, info={})
    with pytest.raises(ValueError, match="product"):
        compare(result(), a, result(), b, (30, 50, 31, 51))


def test_change_rejects_different_models_before_sampling():
    src = SimpleNamespace(kind="grd", pixel_size_m=lambda: 10.0, info={})
    with pytest.raises(ValueError, match="model"):
        compare(result("old"), src, result("new"), src, (30, 50, 31, 51))


def test_geotiff_pair_requires_aligned_polarizations(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from sarman.sources import GeoTiffPair

    paths = [tmp_path / "VV.tif", tmp_path / "VH.tif"]
    for p, offset in zip(paths, (0, 10)):
        with rasterio.open(p, "w", driver="GTiff", width=64, height=64, count=1,
                           dtype="float32", crs="EPSG:32636",
                           transform=from_origin(300000 + offset, 5600000, 10, 10)) as dst:
            dst.write(np.ones((64, 64), np.float32), 1)
    with pytest.raises(ValueError, match="grid"):
        GeoTiffPair(*paths)
