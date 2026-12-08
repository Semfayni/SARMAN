# Demo scene

`VV.tiff` and `VH.tiff` (Sentinel-1C IW GRD-HD, Kyiv region, 24 November 2025,
888 MB each) are not stored in Git. Download them here with:

```bash
python scripts/get_demo_scene.py
```

The calibration and noise metadata for this scene is already in
`training/scene_meta/`. Without the demo scene the app still works with
scenes downloaded from ASF (free NASA Earthdata account).

Contains modified Copernicus Sentinel data (2025), processed by ESA.
