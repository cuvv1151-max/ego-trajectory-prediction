# HD map fusion on Pittsburgh development drives

A map-aware temporal Transformer reduced mean ADE by 5.4 mm relative to a matched fine-tuning control. The largest improvement was at starts. Hold error increased. This exploratory comparison uses the same 17 Pittsburgh development drives previously used for model selection. It leaves the prior test set untouched and does not establish fresh test performance.

![Paired changes in ADE](../figures/hdmap.png)

## Matched comparison

Each variant starts from the same mixed checkpoint per seed (17, 37, 73). Expand the query projection from 21 to 28 columns with zero weights for the new inputs. Fine-tune all parameters for one pass over the same 309,491 Pittsburgh training windows, using Adam at 0.0002, batch 256 and identical permutations. Control receives seven zeros. Geometry receives train-standardized features clipped to five standard deviations. The filter is applied at inference only. Error groups stay fixed across runs.

| Variant | ADE | FDE | ADE on 552 flagged windows |
|---|---:|---:|---:|
| Control | 0.59565 | 1.42043 | 0.85719 |
| Control + filter | 0.59480 | 1.41896 | 0.78322 |
| Geometry | 0.59126 | 1.40637 | 0.83337 |
| Geometry + filter | 0.59025 | 1.40445 | 0.74546 |

All error values are in metres. The overall paired ADE change for geometry plus filtering versus control is -0.00540 m (95% interval -0.00775 to -0.00296, 14 of 17 drives improve). Geometry alone accounts for -0.00439 m. Filtering adds -0.00101 m overall. Intervals resample whole drives 5,000 times after averaging errors across seeds. They condition on the trained models and do not correct for multiple subgroup comparisons.

| Development subset | Windows | Control ADE | Geometry + filter ADE |
|---|---:|---:|---:|
| Intersection | 8,215 | 0.69588 | 0.67994 |
| Deceleration | 2,993 | 0.59938 | 0.59321 |
| Start | 1,610 | 1.10324 | 1.06821 |
| Hold | 10,975 | 0.24914 | 0.26394 |

Filtering abstains inside intersections. The intersection gain therefore comes from geometry. Hold regression warrants a separate low-speed analysis before adoption. Future displacement defines evaluation groups only.

## Coordinates and topology

Join cached windows to current lidar_pc tokens and read only current ego pose from the original log. Convert the 9.17.1937 Pittsburgh GeoPackage from EPSG 4326 to EPSG 32617 using a local WGS84 UTM series. This reader expects the supplied little-endian 2D line and single-ring polygon encoding. Check all 594 connector endpoints against their exit and entry lanes within 1 cm. Use the current ego point to query 368 lane polygons, 594 connector polygons and 145 intersection polygons.

Choose a containing centerline with heading difference below 60 degrees by minimizing distance in metres plus absolute angle in radians. Compute a tangent over a 3 m span and a signed curvature from tangent change over up to 8 m, clipped at path ends. The seven inputs are a valid match flag, signed lateral offset, wrapped lane heading minus ego yaw, curvature, remaining centerline length capped at 40 m, intersection membership and connector membership. No future route is selected. Unmatched paths have zero geometry, retaining intersection membership.

On development, 47,625 of 48,023 windows match. Absolute offset and heading difference have medians of 0.217 m and 0.612 degrees among matches. Coverage is a diagnostic, not a lane accuracy measurement.

The filter retains the original candidate unless ego and candidate are each uniquely inside regular lanes and outside intersections. Allow the same lane or any successor reachable with up to 50 m of intermediate centerlines. This is an approximate connectivity test. For disconnected pairs, clear candidate columns 12 through 16 and 19 through 20 before normalization. Preserve ego motion and the independent Top-5 tensor. No replacement is selected. A removed lead can still occur in the Top-5 context. Of 15,486 candidate windows, 8,467 pass, 552 are cleared, and 6,467 are left unchanged due to ambiguity or insufficient coverage.

## Candidate audit

Among 552 flagged windows, filtering improves 356 when replaying the geometry model. Mean ADE falls from 0.83337 to 0.74546 m. The other 47,471 predictions are unchanged. Of 504 flagged candidates on lanes at least 135 degrees from ego yaw, 121 also have fitted longitudinal velocity below -1 m/s along the ego axis. In this subset 81 improve and ADE falls from 0.90273 to 0.73694 m. The other 383 lack this joint evidence. Another 36 are on lanes within 45 degrees and 12 are oblique. These post-hoc diagnostics cannot prove intent, actual direction or irrelevance to ego. The Pittsburgh results do not relabel any nuScenes case.

## Reproduction

Run the [joint training protocol](joint.md) first, preserving its per-log caches. Use the original Python dependencies plus PyTorch, SciPy and Matplotlib. Use a Python build with SQLite deserialize support. Replace the ZIP and GeoPackage paths below.

~~~bash
python -m experiments.map_poses /path/to/nuplan-v1.1_train_pittsburgh.zip
python -m experiments.prepare_hdmap /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg train dev
python -m experiments.train_hdmap
python -m experiments.audit_hdmap /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg
python -m unittest discover -s tests -p test_hdmap.py
~~~

The three aggregate CSVs go to artifacts/joint. Copy them to results to regenerate the figure using python -m experiments.plot_hdmap. Keep the per-window map_cases.csv and all data caches local. [Scores](../results/hdmap_scores.csv) / [Paired differences](../results/hdmap_paired.csv) / [Direction audit](../results/hdmap_direction.csv).
