# Mining false departures in six-second replay

**Decision.** Retain the distilled student as reference. Freeze the hard-mining head with an extent penalty of 0.75 for independent validation. The penalty was selected on development after seeing the uncalibrated results.

![Timing and operating points](../figures/departures.png)

## What single predictions missed

Replay each frozen student on 2,115 training episodes from 24 Pittsburgh drives. Among the 405 recorded holds (initial speed below 0.5 m/s and displacement at most 0.5 m over six seconds), flag a false departure when simulated displacement from the initial position reaches 2 m at any logged timestamp. Use the first crossing even if the car returns.

| Seed | Initial 3 s plan | Replay by 3 s | Replay after 3 s | Replay total |
|---|---:|---:|---:|---:|
| 17 | 0 | 13 | 46 | 59 |
| 37 | 1 | 6 | 4 | 10 |
| 73 | 0 | 3 | 43 | 46 |

Across seed-episode pairs, 93 of 115 first crossings occurred after 3 s. The 115 errors cover 80 unique episodes. Of those, 53 appeared in one seed, 19 in two and 8 in all three. Single-plan and replay counts differ in horizon, tracking dynamics and replanning. These comparisons cannot isolate a cause.

## Matched experiment

Use the seven logged training anchors per episode from [distillation](distill.md). Each anchor has its own logged 3 s target. Of 14,805 overlapping anchors, 4,077 are below 0.5 m/s. The student has already trained on these drives. Replay supplies an episode label for weighting only. No future states or error flags enter the deployed scorer. This experiment uses different training drives from [previous mining](mining.md).

Fit the same 13-parameter head from zero for 100 full-batch Adam steps (0.03, squared penalty 0.001). The generator and student stay frozen. Minimize weighted 3 s ADE on recorded states.

- Equal gives all eligible anchors unit weight.
- Hard triples each eligible anchor in a flagged hold episode, including anchors before the departure.
- Uniform spreads the same extra weight over all eligible anchors from recorded holds within each seed.

The development comparison uses 1,652 episodes in 17 disjoint drives, 12 replans and fixed logged traffic. Start and hold columns measure the fraction crossing 2 m among 94 recorded starts and 332 recorded holds. They do not measure start timing.

| Model | Start | Hold | Mean error (m) | Final error (m) |
|---|---:|---:|---:|---:|
| Student | 53.90% | 11.65% | 1.7443 | 4.9633 |
| Equal | 58.16% | 13.55% | 1.7520 | 4.9848 |
| Uniform | 58.16% | 13.35% | 1.7515 | 4.9834 |
| Hard | 58.16% | 13.05% | 1.7487 | 4.9728 |
| Hard + 0.50 | 57.09% | 12.05% | 1.7431 | 4.9532 |
| **Hard + 0.75** | **56.38%** | **11.65%** | **1.7417** | **4.9481** |
| Hard + 1.00 | 55.32% | 11.55% | 1.7411 | 4.9478 |
| Hard + 1.25 | 53.55% | 11.24% | 1.7407 | 4.9469 |

Hard versus uniform changes hold crossings by -0.30 percentage points (95% interval -0.82 to +0.19). The evidence for a benefit from targeting specific holds is weak.

## Calibration and limits

Subtract a shared penalty from weight zero, the coefficient on candidate peak displacement capped at 4 m and divided by 2, before clipping the correction. Rerun all episodes for each penalty. Choose the highest start crossing rate among tested penalties with mean hold crossings no higher than the student. Only the hard variant was swept. A calibrated equal-weight control is still needed to isolate the value of mining.

At 0.75 the changes in start counts by seed are +2, +3 and +2. Hold changes are +1, 0 and -1. The average hides a regression in seed 17. Paired 95% intervals from 5,000 drive resamples after averaging fixed seeds give +2.48 percentage points for starts [+0.87, +4.26], 0.00 for holds [-0.32, +0.27] and -0.00265 m for mean error [-0.00663, +0.00105]. These descriptive intervals exclude seed and selection uncertainty.

No test evaluation was performed. Before promotion, lock the models, penalty, crossing definitions and reporting rules. Audit drive IDs against all training and tuning logs. Run once on untouched drives and report paired start, hold, tracking, overlap and map metrics by seed and drive. Keep new validation results separate from this development sweep.

## Reproduction

Complete [mining](mining.md), retaining the replay inputs, distillation data, signal caches, checkpoints and mining metrics. Set MAP to the Pittsburgh GeoPackage. Run from the repository root in Bash.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.train_departures "$MAP" "$seed"
    python -m experiments.evaluate_departures "$MAP" "$seed"
    python -m experiments.calibrate_departures "$MAP" "$seed"
done
python -m experiments.evaluate_departures summary
python -m experiments.calibrate_departures summary
for table in departure_training departure_timing departure_scores departure_paired calibration_scores calibration_paired
do
    cp "artifacts/joint/$table.csv" results/
done
python -m experiments.plot_departures
python -m unittest discover -s tests
~~~

[Training](../results/departure_training.csv) / [Timing](../results/departure_timing.csv) / [Scores](../results/departure_scores.csv) / [Pairs](../results/departure_paired.csv) / [Sweep](../results/calibration_scores.csv) / [Sweep pairs](../results/calibration_paired.csv)
