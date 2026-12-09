# SARMAN

**Land-cover maps from radar satellites, through clouds, at night and in smoke.**

![Left: Sentinel-1 radar image of Kyiv. Right: the same area classified by SARMAN into built-up, fields, forest and water](docs/img/readme/radar_vs_sarman.jpg)

<sub>Left: Sentinel-1 radar image of Kyiv (VV/VH composite). Right: the same area after SARMAN.
<b>Red</b> built-up · <b>orange</b> fields &amp; grassland · <b>green</b> forest · <b>blue</b> water.</sub>

Clouds cover roughly two-thirds of the Earth at any moment, so optical satellites often see nothing.
Radar satellites such as ESA's Sentinel-1 send their own microwaves and see the ground in any weather,
day or night. The data is free, but a radar image is hard to read: brightness depends on surface
geometry, not colour.

SARMAN turns a raw Sentinel-1 scene into a land-cover map. It finds scenes in the NASA ASF archive,
calibrates them, and classifies every 640 × 640 m square with a convolutional neural network into
**built-up**, **fields & grassland**, **forest** or **water**. A full 40,000 km² scene takes
about 90 seconds on a laptop CPU.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-3-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

## How it works

```mermaid
flowchart LR
    A["Sentinel-1 scene<br/>NASA ASF archive"] --> B["Radiometric calibration γ⁰<br/>+ thermal-noise removal"]
    B --> C["3 input channels<br/>VV dB · VH dB · VH/VV"]
    C --> D["64 × 64 px patches<br/>≈ 640 × 640 m"]
    D --> E["CNN v3<br/>7 conv layers, 293k params"]
    E --> F["Map, areas, exports<br/>GeoTIFF · PNG · CSV"]
```

- **Why radar works:** calm water reflects the signal away like a mirror (dark). Buildings and the
  ground form corner reflectors (bright). Tree crowns scatter the wave many times and change its
  polarisation, so the **VH/VV ratio** highlights forest.
- **Labels:** 14,287 patches labelled from ESA WorldCover 2021, each at least 75% one class.
- **Honest split:** train, validation and test come from separate ~10 km blocks, so the model is
  tested on places it never saw.
- **Model:** 7 convolution layers with BatchNorm, global average pooling, dropout and label
  smoothing. Also trained on simulated 30 m data, so it holds up at coarser resolution.

## Results

| Test | Result |
|---|---|
| Held-out 10 km test blocks (1,441 patches) | **97.9%** agreement with WorldCover, macro-F1 0.98 |
| Same patches, simulated 30 m resolution | **97.9%** |
| Whole test map, including mixed village/field/forest squares (11,072 cells) | **88.6%** |
| Full scene, > 40,000 km² | ≈ 90 s on CPU |
| The original v2 model on the same test | 59.1% |

### The 59% moment

My first model (v2) reported **94%** on my own hand-labelled patches. When I tested it properly,
on 10 km blocks it had never seen and scored against ESA WorldCover, it dropped to **59%**.

So I rebuilt the whole pipeline instead of tuning the number: calibrated γ⁰ instead of raw JPEG
brightness, physically meaningful dB features with the VH/VV ratio, a 14k-patch dataset with a
spatial split, and a deeper network. The input change alone raised CNN agreement from 89.7% to
98.2%. Every experiment, including the ones that lost (a Random Forest baseline is competitive
on pure patches), is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). The limits are in
[docs/VALIDATION.md](docs/VALIDATION.md).

> Scores measure agreement with WorldCover-derived labels on one Kyiv acquisition. They are not
> field-verified accuracy. Other regions and seasons still need independent validation.

## The app

![SARMAN map page: a Kyiv land-cover map, class areas, and one patch with its class probabilities](docs/img/readme/app_classification.jpg)

A Streamlit app in Ukrainian and English. It opens on the bundled Kyiv scene, already classified.

- **Map:** classify a scene or area, show it on a satellite basemap, click any point to see that
  640 m patch and the model's class probabilities, compare with ESA WorldCover, and export
  GeoTIFF, PNG or CSV.
- **Changes:** compare two dates of the same orbit track, with guards against mismatched
  products.
- **Scenes:** search Sentinel-1 GRD and OPERA RTC acquisitions over any area, see footprints,
  the latest pass and an estimate of the next one, download scenes, and watch the ASF catalogue
  for new passes.
- **Model:** test results, confusion matrix, the spatial split map and the model history.
- **About:** how the pipeline works and why radar sees land cover.

## Run it

**Windows:** double-click `run_app.bat`.
**macOS:** in Terminal type `bash ` and drag `run_mac.command` into the window (see
[MAC_START.txt](MAC_START.txt)).
The first run creates a virtual environment and installs packages (Python 3.12, internet needed).

Manual setup:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt   # Windows: .venv\Scripts\python.exe
.venv/bin/python scripts/get_demo_scene.py            # optional Kyiv demo scene, 1.7 GB
.venv/bin/python -m streamlit run app.py
```

Then open **Classification**, choose the bundled Kyiv scene, the Kyiv preset and the recommended
model, and click **Classify**. Without the demo scene you can download any Sentinel-1 scene in
**Satellite data**. Search needs no login. Downloads need a free
[NASA Earthdata account](https://urs.earthdata.nasa.gov/users/new). Credentials stay in the app
session, and `.netrc` is supported.

Command line:

```bash
python -m sarman search   --preset kyiv --days 14
python -m sarman classify --scene local --preset kyiv --out kyiv.tif
python -m sarman watch    --preset kyiv --product GRD --interval 30 --auto
```

## Repository layout

```
app.py              Streamlit app
sarman/             core: ASF client, Sentinel-1 calibration, preprocessing, classifier, change detection
models/             trained models + model cards (metrics, split, preprocessing)
training/           dataset builders, training, experiments, map evaluation
tests/              pytest suite
docs/               validation notes, experiment table, figures, poster and video scripts
scripts/            demo-scene downloader
legacy/             the original v2 research scripts
```

## Limitations

- Output is a **patch classification** (640 m squares), not a 10 m pixel map. The 320 m step
  averages overlapping patches. It does not add true resolution.
- GRD geolocation uses the product's GCPs, not full DEM terrain correction, so areas are
  approximate.
- Trained and tested on one acquisition (Kyiv, 24 Nov 2025). WorldCover is both the label source
  and the reference.
- OPERA RTC (30 m) support is experimental until it is validated on separately labelled scenes.
- Change detection can confuse real change with season, soil moisture or weather. Check
  candidates against the images.

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
python -m pyflakes app.py sarman training tests scripts
python training/train.py --labels auto --features db3 --arch v3 --save models/sarman_v3
python training/train.py --labels auto --features db3 --arch v3 --multires --init models/sarman_v3.keras \
       --epochs 20 --save models/sarman_v3_multires --note WorldCover-assisted
python training/evaluate_map.py
```

Training caches stay local. The dataset builders need the original labelled patch folders, the
demo scene, the calibration metadata in `training/scene_meta/` and WorldCover access.

## Author

**Vsevolod Pugach**, Polytechnic Lyceum of Igor Sikorsky Kyiv Polytechnic Institute, Kyiv, Ukraine.
2nd Place, Junior Academy of Sciences of Ukraine (Kyiv), Aerophysics & Space Research · 3rd Place, InventorUA.

## Data and credits

- Contains modified Copernicus Sentinel data (2025), processed by ESA
- [ASF DAAC / NASA Earthdata](https://search.asf.alaska.edu/) and the
  [asf_search](https://docs.asf.alaska.edu/asf_search/basics/) library
- [NASA JPL OPERA RTC-S1](https://www.jpl.nasa.gov/go/opera/products/rtc-product/)
- [ESA WorldCover 2021 v200](https://esa-worldcover.org/en/data-access), CC BY 4.0
- Basemap: Esri World Imagery and OpenStreetMap contributors

Code: [MIT License](LICENSE).
