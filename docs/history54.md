# Residual timing and departures

Keep the student as the primary model. Relaxing the early residual constraint increases both true and false departures. The [previous fusion Transformer](history5.md) is the controlled baseline.

## Three-seed linear comparison

Boston development, seeds 17, 37 and 73. Errors are metres. Start and false departure count crossing 2 m in six seconds among 105 starts and 357 holds, respectively.

| Envelope | 3 s ADE | Replay mean | Start | False departure | Off-map | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| Quadratic | 0.5864 | 2.0417 | 7.30% | 0.19% | 4.48% | 9.74% |
| Linear | 0.5841 | 1.9835 | 13.65% | 2.24% | 5.45% | 9.84% |

Linear reduced replay error on 24 of 30 drives after seed averaging. The mean change was -5.82 cm (95% drive bootstrap interval -8.42 to -3.08 cm). Starts gained 6.35 percentage points but false departures rose 2.05 points. In start scenes the first 0.5 s predicted displacement rose from 4.26 to 4.74 cm while first-point error rose from 6.49 to 6.68 cm. Increased motion alone does not establish better timing.

[Scores](../results/history54_linear_scores.csv) and [paired contrasts](../results/history54_linear_pairs.csv).

## Matched four-way comparison

Only seeds 17 and 73 have complete replays across all variants. Seed 37 stopped during flat replay. Compare within this table.

| Envelope | 3 s ADE | Replay mean | Start | False departure | Off-map | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| Quadratic | 0.5926 | 2.0987 | 5.71% | 0.00% | 4.55% | 9.92% |
| Linear | 0.5860 | 2.0351 | 13.81% | 1.96% | 6.00% | 10.34% |
| Flat | 0.6337 | 2.3645 | 8.10% | 0.70% | 6.42% | 14.35% |
| Adaptive | 0.5833 | 1.9737 | 11.43% | 1.12% | 4.99% | 10.01% |

Adaptive reduced replay error by 24.27 cm on seed 17 and 0.73 cm on seed 73. The average gain is sensitive to initialization. Flat increased mean replay error on all 30 drives after averaging. Next examine whether observed stop duration and lead motion separate true starts from false departures.

[Scores](../results/history54_matched_scores.csv) and [paired contrasts](../results/history54_matched_pairs.csv).

## Protocol and reproduction

Use the same 7,416 train and 1,683 dev clips, inputs, initializations, schedule and intent loss as round 5. No independent test logs. At prediction step i, t=i/6. Multiply the learned correction to constant velocity by t squared, t, 1 or (1-w)t + w t squared, respectively. The adaptive weight w is current observed speed in m/s clipped to [0,1], recomputed at each replay update. It uses no future labels. Reload the frozen quadratic checkpoint, verify per-clip ADE and class against the original cache, and reuse its replay. Train each other variant from scratch.

First step is the norm of the first predicted XY point. First error is its distance to ground truth. Nonreactive replay updates every 0.5 s. Overlap and off-map are proxies. Differences are variant minus quadratic. Average seeds per clip before 5,000 paired resamples of drives. Intervals omit seed uncertainty. Negative drives count drives with lower values, which is unfavorable for start crossing.

After reproducing round 5, run in Bash with BOS set to the Boston map.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.history54 "$BOS" "$seed"
done
python -m experiments.history54_report --matched
cp artifacts/joint/history54_{matched,linear}_{scores,pairs}.csv results/
python -m unittest discover -s tests
~~~

The default report without --matched requires all twelve evaluations and writes separate history54_scores.csv and history54_pairs.csv artifacts.
