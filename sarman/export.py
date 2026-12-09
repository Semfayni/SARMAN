from __future__ import annotations

import csv
import io

import numpy as np

from .change import sample_on_grid
from .classifier import window_bbox
from .config import CLASS_RGB, CLASSES


def class_map_geotiff(source, res, bbox=None) -> bytes:
    import rasterio
    from rasterio.transform import from_bounds

    w, s, e, n = bbox or window_bbox(source, res.window)
    nx = min(4000, max(200, int(res.labels.shape[1] * 2)))
    ny = max(2, int(nx * (n - s) / (e - w) / np.cos(np.radians((s + n) / 2))))
    LON, LAT = np.meshgrid(w + (np.arange(nx) + 0.5) * (e - w) / nx,
                          n - (np.arange(ny) + 0.5) * (n - s) / ny)
    lab = sample_on_grid(source, res.labels, res.window, res.cell, LON, LAT, fill=-1)
    out = np.where(lab >= 0, lab + 1, 0).astype(np.uint8)
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=nx, height=ny, count=1, dtype="uint8", crs="EPSG:4326",
                      transform=from_bounds(w, s, e, n, nx, ny), nodata=0, compress="deflate") as dst:
            dst.write(out, 1)
            dst.write_colormap(1, {0: (0, 0, 0, 0), **{k + 1: (*rgb, 255) for k, rgb in enumerate(CLASS_RGB)}})
            dst.update_tags(classes=",".join(f"{k + 1}={c}" for k, c in enumerate(CLASSES)),
                            model=res.model_name, source=res.source_name)
        return mem.read()


def stats_csv(res) -> bytes:
    buf = io.StringIO()
    wr = csv.writer(buf)
    wr.writerow(["class", "area_km2", "share", "mean_confidence"])
    for s in res.stats():
        wr.writerow([s["class"], round(s["area_km2"], 3), round(s["share"], 4), round(s["mean_conf"], 3)])
    return buf.getvalue().encode()
