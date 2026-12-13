# Boston transfer with frozen Pittsburgh checkpoints

**Keep the distilled student.** The 0.75 correction increased the fraction of recorded starts reaching 2 m, while false departures increased for every seed. The [locked comparison](holdout.md) requires higher mean start crossing and no higher mean hold crossing.

![Three split comparison](../figures/boston.png)

## Sampling and independence

The nuPlan v1.1 Boston Train archive contains 1,647 databases from 234 parent drives. Exclude all parent IDs present in Mini or the Pittsburgh split manifest (two exclusions). Sort remaining IDs by SHA-256 of the UTF-8 string `boston-v1:` followed by the parent ID. Lock the first 32 drives to match the Pittsburgh holdout drive count. The other 200 eligible drives remain in reserve. This is a custom sample of Boston Train.

The 235 selected databases contained 2,282 scenes. We kept 2,101 after the 2 Hz history, future availability and timestamp checks. Select the first eligible anchor per scene, require vehicle replay samples no more than 90 ms old, and discard incomplete six-second episodes. Scene IDs and anchor tokens were checked against all Pittsburgh partitions. The frozen weights and penalty were verified before replay. We used no Boston Train outcomes for fitting or threshold selection. The upstream model also trained on nuScenes, which includes Boston. This evaluation cannot establish that the model has never seen the city or similar routes.

## Boston map checks

Boston map 9.12.1817 specifies EPSG 32619. The shared map reader now selects the zone from metadata and handles a connector polygon with an interior ring. Pittsburgh remains on EPSG 32617. At the anchor, 2,066 of 2,101 poses matched a lane or connector. All recorded ego reference points after initialization were covered by lane or intersection polygons.

All 391 observed traffic light connector IDs existed in the map. Of these, 22 fall outside the shared-stop rule (1,683 of 113,341 signal rows). The model ignores these unsupported associations. At initialization 615 episodes met the approach criteria and 454 had an agreed red signal, 34 green. Missing or conflicting observations do not establish a color.

## Results

Six seconds of nonreactive replay, 12 decisions, fixed seeds 17, 37 and 73. Changes are calibrated minus student. Intervals resample 32 whole drives 5,000 times after averaging paired episode differences over seeds.

| Measure | Student | Calibrated | Change [95% interval] |
|---|---:|---:|---:|
| Start crossing, 137 episodes | 63.99% | 64.72% | +0.73 pp [0.00, 1.68] |
| False departure, 452 episodes | 8.26% | 8.55% | +0.29 pp [0.07, 0.60] |
| Vehicle box overlap | 6.73% | 6.76% | +0.03 pp [-0.03, 0.12] |
| Off map | 5.17% | 5.17% | 0.00 pp [0.00, 0.00] |
| Mean error | 1.6808 m | 1.6797 m | -0.00116 m [-0.00515, 0.00336] |
| Final error | 4.8004 m | 4.7956 m | -0.00483 m [-0.01888, 0.00989] |

Start and hold require initial speed below 0.5 m/s. Recorded peak displacement is at least 2 m for starts and at most 0.5 m for holds. A predicted crossing measures reaching 2 m from the initial position in any direction. It does not assess departure timing. Vehicle overlap and off-map events are replay proxies. Other traffic follows the log.

| Seed | Start crossings | False departures |
|---|---:|---:|
| 17 | 100 to 101 | 70 to 71 |
| 37 | 78 to 80 | 6 to 7 |
| 73 | 85 to 85 | 36 to 38 |

The pooled change across seed-episode pairs is three additional start crossings and four additional false departures. The same episode can contribute to several seeds. The observed seed variation is large relative to the calibration effect.

## Diagnostic slices

| Anchor or recorded motion | Episodes | Student mean error (m) | Calibrated (m) |
|---|---:|---:|---:|
| Inside intersection | 518 | 1.9642 | 1.9672 |
| Slowing | 369 | 2.6312 | 2.6324 |
| No lane match | 35 | 3.0765 | 3.0770 |

Slowing means speed over the last observed interval exceeds speed during the nominal 2.5 to 3 s future interval by more than 1 m/s. The three slices can overlap. No lane match can reflect heading or polygon coverage. Differences between slices do not isolate the effect of the map. The next training-side analysis should stratify braking errors by initial speed, lead gap and lane match before changing the model. Keep these 32 drives out of fitting.

## Reproduction

Complete the [frozen holdout protocol](holdout.md). Keep all checkpoints, split manifests and Pittsburgh caches. Set ZIP to the Boston Train archive, MINI to the extracted Mini directory and MAP to the Boston GeoPackage. Run from the repository root in Bash.

~~~bash
set -e
python -m experiments.prepare_boston "$ZIP" "$MINI"
for seed in 17 37 73
do
    python -m experiments.boston "$MAP" "$seed"
done
python -m experiments.report_boston "$MAP"
for table in audit scores paired changes
do
    cp "artifacts/joint/boston_$table.csv" results/
done
python -m experiments.plot_boston
python -m unittest discover -s tests
~~~

[Data checks](../results/boston_audit.csv) / [Scores](../results/boston_scores.csv) / [Paired intervals](../results/boston_paired.csv) / [Changes](../results/boston_changes.csv)
