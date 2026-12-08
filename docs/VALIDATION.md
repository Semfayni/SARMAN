# Validation scope and known limits

The evaluation uses one Sentinel-1C IW GRD-HD acquisition over Kyiv, dated
24 November 2025. It does not establish accuracy across Ukraine or across seasons.

## Label sources and spatial split

There are 4,424 original hand-labelled patches and 14,287 patches selected using
ESA WorldCover 2021 v200. WorldCover classes are mapped into built-up, fields and
grassland, forest, and water. Patches in the second dataset require at least
75% of a selected reference class.

The WorldCover-derived dataset has 10,709 training, 2,137 validation and 1,441
test patches. A fixed hash assigns whole 16×16-patch blocks, about 10 km across,
to the three splits. Native and simulated versions of a patch stay in the same
split. Normalization comes from training data. Fine-tuning uses the same split
as the initial model. The test set does not select the best training epoch.

Blocks have no exclusion buffer around their boundaries. Nearby blocks can
share environmental conditions. More convincing generalization tests need
different acquisitions and independently labelled regions.

## Scores

The recommended multiresolution CNN achieves 97.92% agreement with WorldCover
labels on 1,441 native test patches, with macro-F1 0.9825. Its agreement on the
same test patches after simulated coarse sampling is also 97.92%. The confusion
matrices differ slightly; equal totals do not mean identical predictions.

The simulated test averages linear power over 3×3 blocks, then bilinearly
interpolates back to the input grid. On a fixed 512-patch subset, the original
calibrated v3 model falls from 98.44% to 50.20% agreement. The revised model
scores 98.44% on both versions of that subset. See `models/resolution_baseline.json`
and `models/resolution_multires.json`.

This test isolates sensitivity to smoothing. It does not reproduce OPERA's
terrain correction, geocoding, radar geometry, acquisition date, or all of its
multilooking and resampling. Real OPERA RTC classification remains experimental.

Full-map evaluation uses 11,072 valid cells inside the spatial test blocks,
including mixed landscapes. The reference is the dominant WorldCover class.
The final score, confusion matrix and runtime are in `models/map_evaluation.json`
and the recommended model card. The experiment table includes this result.

The Random Forest baseline reaches 98.2% on pure WorldCover-derived test patches.
The CNN is not proven superior to that baseline. The calibrated CNN trained on
the original hand labels reaches 75.3% against those hand labels, compared with
65.8% for a v2 network retrained on the same split. The saved original v2 model
has a separate training history and is not a fully controlled spatial baseline.

## What the scores do not prove

WorldCover supplies both training and test labels. Spatial separation checks
agreement in new parts of the same scene, not independent truth. WorldCover
itself is imperfect and refers to 2021, while the SAR acquisition is from 2025.
ESA reports 76.7% global overall accuracy for WorldCover 2021 v200. That global
number cannot be converted directly into a local SARMAN accuracy estimate.

Original hand labels agree with the dominant WorldCover class on about 48% of
patches. This disagreement alone cannot establish which label is correct.
Possible causes include labelling errors, mixed land cover, different class
definitions and real changes between the two dates.

Softmax outputs are displayed as model confidence. They have not been calibrated
as empirical probabilities of correctness.

## Map scale and change interpretation

The model assigns one class distribution to each 64×64-pixel patch, about
640×640 m on a 10 m grid. A smaller inference step overlaps patches. It does not
turn the model into a pixel segmentation network or add image detail.

GRD radiometric calibration uses product LUTs and thermal-noise vectors.
Its map location comes from interpolated GCPs, without DEM-based terrain
correction. Map areas are approximate. OPERA RTC has native 30 m posting and
is interpolated onto a 10 m grid to preserve the model's patch footprint.

Change detection rejects known differences in product processing, native or
input spacing, track and pass direction, and requires the same model. It uses
only common valid coverage. Unknown acquisition metadata, seasonal vegetation,
moisture, residual geometry errors and classifier errors can still produce
false transitions. Candidate changes need independent confirmation.

## Sources

- [NASA JPL OPERA RTC product](https://www.jpl.nasa.gov/go/opera/products/rtc-product/)
- [ASF OPERA RTC guide](https://hyp3-docs.asf.alaska.edu/guides/opera_rtc_product_guide/)
- [ESA WorldCover data and validation reports](https://esa-worldcover.org/en/data-access)

Machine-readable experiment outputs are retained in `models/`. To reproduce the
sensitivity and map checks, run `training/check_resolution.py` and
`training/evaluate_map.py` with the local training caches present.
