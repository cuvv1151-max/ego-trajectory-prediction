# Class imbalance and low-speed decisions

Keep the student. Balanced sampling improved start recall and slowing replay error, but also increased classification false positives. Full replay error changed by -1.78 mm versus the student (95% paired interval -6.50 to +2.48 mm). No test data was used.

![Different costs of recovering starts](../figures/intent_balance.png)

| Fit | Macro F1 | Start recall | Hold FPR | Low-speed AP | Replay mean (m) | Slowing (m) | False departure |
|---|---:|---:|---:|---:|---:|---:|---:|
| Student reference | - | - | - | - | 1.72005 | 2.69631 | 10.27% |
| CE | .5911 | 0% | 0.15% | .2672 | 1.72064 | 2.72308 | 9.71% |
| Weighted CE | .6307 | 8.16% | 2.49% | .2188 | 1.71918 | 2.69438 | 9.90% |
| Focal | .5908 | 0% | 0.23% | .1974 | 1.72048 | 2.71051 | 9.90% |
| Balanced sampling | .6380 | 29.25% | 9.22% | .2522 | 1.71827 | 2.66995 | 10.27% |
| Hierarchical | .5882 | 0% | 0.91% | .2807 | 1.72224 | 2.72948 | 9.71% |
| Calibrated | .6093 | 9.52% | 3.48% | .2807 | 1.72496 | 2.72845 | 9.90% |

The fitting split contains 5,496 scenes (144 starts), calibration 1,920 (58 starts), development 1,683 (49 starts). Sampling recovered 16, 14 and 13 starts but averaged 40.7 false positives among 441 holds/creeps. Its AP fell relative to CE. More positive predictions need not imply better ranking. Moving the hierarchical boundary helped recall without appreciably changing AP. Calibration recall was 15.52% versus 9.52% on development.

Balanced sampling lowered slowing error by 2.64 cm (95% interval 1.13 to 4.17 cm), yet turn error rose from 4.7111 to 4.7332 m. Replay overlap and off-map rates rose by about 0.04 percentage points each. Weighted CE reduced the false departure rate by 0.37 points with unchanged start crossing. Keep these as exploratory alternatives. Evaluate lane-guided candidates separately at matched candidate counts.

## Protocol

Use the [six motion labels and scoring rule](longitudinal.md) and the frozen student. The 11 classifier inputs use ego history only. The student still sees traffic. Use the first three previously locked Boston training shards for fitting (90 drives), the fourth for threshold selection (30 drives), and the same development split for reporting (30 drives). The previous Boston test split stays sealed. Refit plain CE on the reduced sample for a matched comparison.

- CE uses unweighted cross-entropy. Weighted CE scales by inverse square root of fitting frequency. Focal loss uses gamma 2 without extra class weights. Balanced sampling draws one fitting-set size with replacement per step using inverse frequency.
- Hierarchical uses distinct binary and four-class networks split at 0.5 m/s. Calibrated uses the same initialization and training, then shifts the low-speed start logit by minus the log odds of the selected cutoff. This changes the soft candidate bonus as well as the decision boundary. It does not establish probability calibration.
- For each seed choose the highest recall with at most 5% false positives among calibration holds/creeps. Break ties by lower false positive rate then larger cutoff. The limit applies only to the calibration classifier. It does not constrain replay.
- Each network uses one 48-unit SiLU layer and 150 AdamW updates at 0.01. At every decision, add the probability of each candidate's motion class to its original logit. Recompute all six policies over 12 decisions with logged nonreactive traffic. Reuse the frozen reference after checking split and token order.

The 3 s classifier uses 49 starts and 441 holds/creeps among 490 low-speed scenes. AP is noninterpolated average precision with tied scores grouped together. Start precision, recall and F1 use the six-way prediction. Undefined precision is zero. The 6 s replay uses 105 starts and 357 strict holds. A departure means reaching 2 m from the initial pose. Metrics average seeds 17, 37 and 73. Contrast intervals use 5,000 paired drive resamples after averaging seeds and are exploratory.

[Classification](../results/balance_classes.csv) | [Threshold selection](../results/balance_calibration.csv) | [Replay and ADE](../results/balance_scores.csv) | [Paired differences](../results/balance_pairs.csv)

## Reproduce

Use the earlier longitudinal caches. Set BOS to the Boston GeoPackage in Bash. Append --resume only for interrupted jobs with unchanged inputs and code.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.intent_balance "$BOS" "$seed"
done
python -m experiments.intent_balance_report
cp artifacts/joint/balance_*.csv results/
python -m experiments.plot_intent_balance
python -m unittest discover -s tests
~~~
