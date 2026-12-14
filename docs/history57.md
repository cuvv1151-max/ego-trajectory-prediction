# A dedicated start trajectory after the frozen gate

Keep the distilled student as the main model. A learned longitudinal start branch rescues near-rest departures, but the same branch amplifies mistaken activations on holds. This is Boston development analysis. No independent test data entered training or evaluation.

## Three-seed primary comparison

Seeds 17, 37 and 73 on the same 1,683 clips from 30 drives. Errors are metres. Start and false departure count reaching 2 m in six seconds among 105 starts and 357 holds. Near rest is the exploratory subset of 84 starts below 0.1 m/s from [round 5.6](history56.md).

| Policy | 3 s ADE | Replay mean | Start | Near rest | False departure | Overlap | Off-map |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen dynamic gate | 0.5865 | 2.0389 | 10.79% | 0.79% | 0.47% | 9.74% | 4.46% |
| Mean training start path | 0.5823 | 2.0419 | 0.95% | 0.00% | 0.00% | 9.74% | 4.46% |
| Conditional expert | 0.5703 | 1.9961 | 56.83% | 48.41% | 3.92% | 9.17% | 4.52% |

Across 315 start clip-seed runs the expert gained 145 crossings and lost none. Near rest went from 2 to 122 of 252. The 21 rolling starts went from 50.79% to 90.48%. Among 73 starts reaching 0.5 m/s forward within the forecast horizon, 63.93% crossed in replay. For the 32 later or slower starts, 40.63% crossed. Crossing by six seconds does not establish correct departure timing.

All three seeds improved mean replay error. The average change was -4.28 cm (95% paired drive interval -7.61 to -0.90 cm). Start error fell from 3.9101 to 2.7609 m. However, hold error rose from 0.0392 to 0.1625 m, hold overlap from 0.19% to 1.03%, and creep error from 0.2549 to 0.5485 m. False crossings went from 5 to 42 out of 1,071 hold runs. The gate activated at least once on the same 5.51% of holds. The student reference still has 1.7201 m replay error and 65.40% start crossing.

[Main scores](../results/history57_core_scores.csv) | [Paired differences](../results/history57_core_pairs.csv) | [Auxiliary tasks](../results/history57_core_aux.csv)

## Probability weighting on all three seeds

| Policy | 3 s ADE | Replay mean | Start | Near rest | False departure | Overlap | Off-map |
|---|---:|---:|---:|---:|---:|---:|---:|
| Probability scaled | 0.5703 | 1.9900 | 52.06% | 45.24% | 2.24% | 8.81% | 4.48% |

Seed 37 completed with a replay mean of 1.8811 m, 52.38% start crossing and 2.24% false departure. Its saved model was reused. Pooling all three seeds, scaling reduced false departures from 42 to 24 of 1,071 hold runs, but also reduced successful starts from 179 to 164 of 315 runs. Near-rest successes decreased from 122 to 114 of 252. Each clip contributes three runs.

Relative to the unscaled expert, the change in hold crossing was -1.68 percentage points (95% paired drive interval -3.25 to -0.48), and start crossing changed by -4.76 points (-9.03 to -1.33). Hold mean error improved from 0.1625 to 0.1202 m while start mean error increased from 2.7609 to 2.8224 m. Replay mean changed by -0.61 cm (-1.81 to +0.58 cm). The interval includes zero. Relative to the frozen gate, scaling improved replay mean by 4.89 cm (2.06 to 7.58 cm), but still yielded 19 more false departures in aggregate.

Retain scaling for calibration experiments. It does not replace the student. Compare start success at matched false departure budgets using drive-disjoint calibration data. Overlap and off-map proxies do not establish real-world safety.

[All scores](../results/history57_scores.csv) | [Paired differences including weighted versus expert](../results/history57_pairs.csv)

The historical [two-seed scores](../results/history57_matched_scores.csv) and [paired differences](../results/history57_matched_pairs.csv) use seeds 17 and 73 only.

## Method

Use 120 Boston training drives. The 2,095 low-speed examples contain 437 starts, 1,562 holds and 96 creeps. The network uses the 14 observed features of [round 5.5](history55.md). Normalize from training data and clip to five standard deviations. Two 32-unit SiLU layers predict a six-second start logit, seven onset logits and six acceleration parameters. Binary loss includes all low-speed examples. Timing and path losses use starts only. The onset label is the first half-second interval with average forward speed at least 0.5 m/s. The seventh class covers no such interval in three seconds (130 training starts).

At each step, multiply cumulative onset probability by a sigmoid acceleration scaled to 2.5 m/s squared. Integrate from observed speed at 0.5 s spacing using trapezoidal integration. This prior only permits nonnegative acceleration in the conditional trajectory. Acceleration is learned indirectly. Loss is binary cross entropy plus smooth L1 forward position loss plus 0.2 times onset cross entropy. Train 40 epochs with AdamW (0.003, default weight decay), batch 128, gradient clipping at 1. Auxiliary AUC covers all 490 low-speed development clips. Timing accuracy and conditional longitudinal MAE use the 105 starts.

At each 0.5 s decision, leave the original prediction untouched unless the frozen lead gate activates. Replace only local forward coordinates with the training start mean, conditional trajectory or conditional trajectory times the predicted start probability. Lateral points and controller are unchanged. First activation is identical per clip including never-active clips. Later decisions use each rollout's simulated state and can diverge. Nonreactive replay overlap and off-map are proxies. Average seeds per clip before 5,000 paired drive resamples. Intervals omit seed uncertainty. New and lost crossings count repeated clip-seed pairs.

## Reproduce

After round 5.6 with BOS set to the same map in Bash, run the following.

~~~bash
set -e
python -m experiments.history57 prepare
for seed in 17 37 73
do
    python -m experiments.history57 "$BOS" "$seed"
done
python -m experiments.history57_report
cp artifacts/joint/history57_{scores,pairs}.csv results/
python -m experiments.history57_report --partial
cp artifacts/joint/history57_core_*.csv artifacts/joint/history57_matched_{scores,pairs}.csv results/
python -m unittest discover -s tests
~~~

Append --resume to the seed command only with unchanged inputs, weights and code after interruption. The default report without --partial requires all variants on all seeds.
