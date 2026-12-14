# Residual timing and departures

Keep the student as the primary model. Relaxing the early residual constraint increases both true and false departures. The [previous fusion Transformer](history5.md) is the controlled baseline.

## Complete three-seed comparison

Boston development, seeds 17, 37 and 73. Errors are metres. Start and false departure count crossing 2 m in six seconds among 105 starts and 357 holds, respectively.

| Envelope | 3 s ADE | Replay mean | Start | False departure | Off-map | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| Quadratic | 0.5864 | 2.0417 | 7.30% | 0.19% | 4.48% | 9.74% |
| Linear | 0.5841 | 1.9835 | 13.65% | 2.24% | 5.45% | 9.84% |
| Flat | 0.6147 | 2.1916 | 10.48% | 1.03% | 5.53% | 12.60% |
| Adaptive | 0.5960 | 2.1334 | 18.41% | 3.36% | 5.49% | 10.64% |

[Full scores](../results/history54_scores.csv) and [paired contrasts](../results/history54_pairs.csv).

Seed 37 reverses the preliminary adaptive result. Adaptive versus quadratic changed replay error by -24.27, +52.51 and -0.73 cm on seeds 17, 37 and 73. The full mean change is +9.17 cm (95% drive bootstrap interval +6.94 to +11.18 cm). Adaptive had the highest start crossing and false departure rates. Flat increased mean error by 14.99 cm. Linear had the lowest mean error among the four, but raised off-map rate by 0.97 percentage points and increased replay error on seed 73. None replaces the student (1.7201 m replay error).

Next compare observed stop duration and lead motion on starts and holds before training a gate. Evaluate at matched false departure rates, with off-map and overlap rates reported separately.

Linear reduced replay error on 24 of 30 drives after seed averaging. The mean change was -5.82 cm (95% drive bootstrap interval -8.42 to -3.08 cm). Starts gained 6.35 percentage points but false departures rose 2.05 points. In start scenes the first 0.5 s predicted displacement rose from 4.26 to 4.74 cm while first-point error rose from 6.49 to 6.68 cm. Increased motion alone does not establish better timing.

[Scores](../results/history54_linear_scores.csv) and [paired contrasts](../results/history54_linear_pairs.csv).

## Preliminary results

The historical [two-seed scores](../results/history54_matched_scores.csv) and [contrasts](../results/history54_matched_pairs.csv) include only 17 and 73. Their 12.50 cm adaptive improvement does not hold across the full cohort.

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
python -m experiments.history54_report
cp artifacts/joint/history54_{scores,pairs}.csv results/
python -m unittest discover -s tests
~~~

Append --resume to the seed command only after an interruption with unchanged code, map and inputs. The runner validates cached evaluation IDs and metadata, then loads available checkpoints for unfinished replay. The report option --matched reproduces the two preliminary cohorts separately.
