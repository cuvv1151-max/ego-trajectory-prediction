# Start confidence and false departures

Keep the distilled student as the primary system. Retain hard-negative training as a candidate for independent validation. It halved hold crossings relative to the [probability-weighted branch](history57.md), with a measurable cost for slow rolling starts.

## Boston development replay

Three seeds (17, 37, 73), 1,683 clips from 30 development drives, six-second nonreactive replay. The crossing criterion is 2 m. The 105 starts comprise 84 near-rest starts below 0.1 m/s and 21 slow rolls from 0.1 to below 0.5 m/s. There are 357 holds. Errors are in metres.

| Policy | Replay mean | Start | Near rest | False departure | Overlap | Off-map |
|---|---:|---:|---:|---:|---:|---:|
| Weighted baseline | 1.9900 | 52.06% | 45.24% | 2.24% | 8.81% | 4.48% |
| Platt calibration | 1.9916 | 49.21% | 44.84% | 1.96% | 8.89% | 4.50% |
| Fixed threshold | 1.9959 | 51.43% | 43.65% | 2.43% | 9.07% | 4.50% |
| Dynamic threshold | 1.9960 | 50.79% | 42.86% | 2.33% | 8.99% | 4.50% |
| Two decisions | 2.0145 | 33.97% | 31.75% | 0.37% | 9.21% | 4.46% |
| Hard negatives | 1.9881 | 48.25% | 44.84% | 1.12% | 8.89% | 4.48% |

Hard negatives removed 12 of 24 false departures across 1,071 hold runs, adding none. Across 315 start runs they gained four crossings and lost sixteen (164 to 152). Near-rest crossings changed from 114 to 113 of 252. Slow rolls fell from 50 to 39 of 63. Each clip contributes three runs. The small slow-roll cohort warrants separate validation.

Relative to the baseline, hard-negative training changed hold crossing by -1.12 percentage points (95% interval -2.16 to -0.26) and start crossing by -3.81 points (-7.44 to -0.35). Hold mean error fell from 0.1202 to 0.0762 m but start error rose from 2.8224 to 2.9463 m. Overall change was -1.93 mm (-13.27 to +9.74 mm). Average seeds per clip before 5,000 paired bootstrap resamples of drives. These intervals omit seed and model selection uncertainty. Overlap and map departure are proxies.

## Matching the false departure budget

As a descriptive comparison, independently selecting the baseline for 40% of clips and confirmation for 60% would give an expected 1.12% false departure rate on these data. Expected start crossing is 41.21% versus 48.25% observed with hard negatives. The 7.05 point gap is relative to this interpolated reference only. The mix was computed after evaluation. It is neither an independently tested policy nor proof of superiority over all threshold choices.

## Calibration and training

Rebuild the original training row order and verify features, labels and drives. Each seed uses four drive-disjoint folds of 30 training drives, fitting on the other 90 for out-of-fold logits. No development data enter fitting. The reference expert and upstream gate use all 120 training drives. The independent test remains closed.

- Fit a positive-slope logistic calibration to held-out logits on 2,095 low-speed training examples. Among 490 low-speed development observations, mean ten-bin calibration error improved from 0.0329 to 0.0293 and log loss from 0.4358 to 0.4334. Brier score worsened from 0.1318 to 0.1325. AUC remained 0.7138.
- Fixed and dynamic filters use the 98th percentile of training hold out-of-fold scores. Dynamic adds 0.5 to the required calibrated logit after at least 1.5 s below 0.5 m/s and subtracts 0.5 for a moving lead candidate. This budget concerns initial classifier scores. Achieved six-second false departure rates can differ.
- Confirmation requires two consecutive original gate activations 0.5 s apart. All three filters use calibrated scaling when accepted. When rejected they keep the original linear prediction. Inactive gates keep the quadratic prediction.
- Separately triple binary loss weight for the highest-scoring 10% of training holds (157 of 1,562 per seed). Retrain the shared expert from scratch with the original timing and trajectory losses and raw probability scaling. It changes both the trajectory and confidence. Hard-negative Brier score worsened to 0.1386.
- Before first activation, policies are identical. Reuse never-active clips from the baseline. Recompute gates from simulated states on the remainder, checking first activation equality. A full seed 17 hard-negative rerun matched the optimized replay. No future gate schedule is passed into inference.

Next test a speed-dependent treatment on development data, retaining the baseline for slow rolls. Freeze the selection before evaluating new drives.

[Replay scores](../results/history58_scores.csv) | [Paired contrasts](../results/history58_pairs.csv) | [Calibration](../results/history58_quality.csv) | [Budget interpolation](../results/history58_budget.csv)

## Reproduce

After round 5.7 with BOS set to the same map in Bash, run the following.

~~~bash
set -e
python -m experiments.history58_fit prepare
for seed in 17 37 73
do
    python -m experiments.history58_fit "$seed"
    python -m experiments.history58 "$BOS" "$seed"
done
python -m experiments.history58 "$BOS" 17 --verify
python -m experiments.history58_report
cp artifacts/joint/history58_{scores,pairs,quality,budget}.csv results/
python -m unittest discover -s tests
~~~
