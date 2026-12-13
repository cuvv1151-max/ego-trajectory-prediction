# Six-class longitudinal behavior on Boston development

Keep the frozen student. In all three seeds each new classifier labeled all 49 true starts as hold/creep. Overall accuracy obscures this failure. Start accounts for 202 of 7,416 training scenes and 202 of 2,095 initially slow scenes. Class imbalance is a plausible contributor. Test it with a matched loss ablation before drawing causal conclusions.

![Row-normalized confusion matrices](../figures/longitudinal.png)

| Model | Accuracy | Macro F1 | Start recall | ADE (m) | Replay (m) | Slowing (m) | False departure |
|---|---:|---:|---:|---:|---:|---:|---:|
| Student trajectory | 78.51% | 0.6946 | 33.33% | 0.50398 | 1.72005 | 2.69631 | 10.27% |
| Ego | 77.04% | 0.5938 | 0% | 0.50447 | 1.72028 | 2.72126 | 9.71% |
| Ego + lead | 76.73% | 0.5906 | 0% | 0.50488 | 1.72204 | 2.72545 | 9.71% |
| Ego + lead + tracks | 74.79% | 0.5685 | 0% | 0.50499 | 1.72322 | 2.73160 | 9.80% |

Average metrics across seeds 17, 37 and 73. Undefined precision is counted as zero. Conditional on low initial speed, mean ROC-AUC for start scores was 0.775, 0.709 and 0.567 for ego, lead and multi respectively. This measures ranking among 49 starts and 441 holds/creeps. A useful ordering can coexist with zero recall under the six-way argmax. No threshold was optimized here.

All policies crossed 2 m on 65.40% of recorded six-second starts. Replay uses a soft bonus, so the classifier's top class does not force a stop. Ego reduced false departures by 0.56 percentage points (paired 95% drive interval -0.99 to -0.19 points) but slowing error rose 2.50 cm. Overall replay changes for all three variants had intervals spanning zero. Intervals use 5,000 paired drive resamples after seed averaging. These are exploratory nonreactive replay results.

Next isolate low-speed decisions. Compare unweighted and class-weighted binary heads, choose thresholds on held-out training drives under a false-departure constraint and evaluate precision-recall alongside replay. Preserve the previous test split.

[Class metrics](../results/longitudinal_classes.csv) | [Confusion counts](../results/longitudinal_confusion.csv) | [Start scores](../results/longitudinal_start.csv) | [Replay and ADE](../results/longitudinal_scores.csv) | [Contrasts](../results/longitudinal_pairs.csv)

## Protocol

This six-class study extends the earlier four-way low-speed work. The labels describe realized behavior rather than driver plans. Use the [Boston training and development caches](neighbors.md) and [student replay](multicity.md). No test drive is needed. One anchor per scene gives 7,416 training examples from 120 drives and 1,683 development examples from 30 other drives.

| Class | Rule over three seconds | Train | Dev |
|---|---|---:|---:|
| Hold/creep | Initial speed below 0.5 m/s and peak displacement below 2 m | 1893 | 441 |
| Start | Same low initial speed and peak displacement at least 2 m | 202 | 49 |
| Accelerate | Moving, terminal speed up by more than 1 m/s | 1074 | 236 |
| Cruise | Moving, speed change within 1 m/s after stop check | 2826 | 620 |
| Decelerate | Moving, terminal speed down by more than 1 m/s after stop check | 1079 | 264 |
| Stop | Moving initially, terminal speed below 0.5 m/s | 342 | 73 |

Speeds use the last observed interval and the last half second of the target. All classifiers see five historical poses. Lead adds forward-strip relative position and motion with validity flags. Multi adds flattened five-frame tracks of up to five nearby vehicles ordered by current distance, potentially including the lead again. This is an input ablation, separate from the previous attention architecture. Zero unused channels in a 143-input, 48-hidden-unit SiLU network with matched initialization. Fit 150 full-batch AdamW updates at 0.01 with unweighted cross-entropy.

For the student reference apply the same class rules to its blended trajectory. For each new classifier take its most probable class for classification metrics. For planning, add the predicted probability of each candidate's motion class to its frozen logit before softmax. This leaves same-class odds unchanged. Recompute at 12 decisions in nonreactive log replay. The student retains its original inputs in all variants. Replay start and hold use the existing six-second labels (105 starts and 357 strict holds) and a 2 m crossing measure. These are distinct from the three-second classification labels.

## Reproduction

Set BOS to the Boston GeoPackage and run in Bash after the prerequisite caches are ready.

~~~bash
set -e
python -m experiments.longitudinal prepare
for seed in 17 37 73
do
    python -m experiments.longitudinal "$BOS" "$seed"
done
python -m experiments.longitudinal_report
python -m experiments.longitudinal_start
cp artifacts/joint/longitudinal_*.csv results/
python -m experiments.plot_longitudinal
python -m unittest discover -s tests
~~~
