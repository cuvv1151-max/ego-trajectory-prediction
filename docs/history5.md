# Five-pose temporal prediction

Keep the student and the Map-8 hard gate as the independent-confirmation candidate. A smaller open-loop error alone did not predict better closed-loop behavior.

## Three-seed comparison

| Model | 3 s ADE (m) | 6 s mean (m) | Start crossing |
|---|---:|---:|---:|
| Student reference | 0.5040 | 1.7201 | 65.40% |
| Map-8 hard gate reference | 0.5075 | 1.7006 | 65.40% |
| Constant velocity | 1.0868 | 2.9251 | 11.43% |
| MLP | 0.6435 | 2.1479 | 11.11% |
| GRU | 0.8366 | 2.4294 | 7.94% |
| Transformer | 0.6093 | 2.1905 | 6.03% |
| Transformer + intent | 0.6152 | 2.4180 | 6.67% |

![Boston development seed variation](../figures/history5.png)

Seeds 17, 37 and 73. Transformer minus MLP was -3.42 cm for open ADE (95% interval -4.58 to -2.32) and +4.26 cm in replay (+0.82 to +8.02). The Transformer had zero false departures but failed most starts. Its off-map rate was 16.48% compared with 6.79% for the MLP. The auxiliary loss raised mean replay error by 22.75 cm, with large seed variation. Macro F1 was 60.43% and start recall 2.04% for the three-second auxiliary task.

[Scores](../results/history5_scores.csv) | [Paired contrasts](../results/history5_pairs.csv) | [Auxiliary metrics](../results/history5_aux.csv)

## Matched fusion comparison on seeds 17 and 37

Seed 73 has no completed lane or fusion replay. For comparability, use only the two shared seeds in this table. The earlier table reports all three seeds.

| Model | 3 s ADE (m) | 6 s mean (m) |
|---|---:|---:|
| Transformer + intent | 0.6023 | 2.2516 |
| Add lane | 0.6051 | 2.2818 |
| Add nearby vehicles | 0.5926 | 2.1355 |
| Map-8 hard gate reference | 0.5073 | 1.7050 |

Adding vehicles reduced replay error by 14.63 cm vs lane alone in the two-seed average. Fusion still crossed 2 m in only 8.10% of start scenes. Inspect early predicted movement before adding capacity. A useful follow-up is to vary only the residual time envelope and track both starts and false departures.

[Matched scores](../results/history5_matched_scores.csv) | [Matched contrasts](../results/history5_matched_pairs.csv) | [Matched auxiliary metrics](../results/history5_matched_aux.csv)

To reproduce these two reporting cohorts instead of the complete three-seed analysis below, append --partial to the report command and copy history5_matched_*.csv to results as well.

## Controlled design

Use 7,416 Boston training scenes from 120 drives and 1,683 development scenes from 30 separate drives. No held-out test logs are used. Five observed poses form four intervals. Each token contains normalized local XY, measured XY velocity and elapsed time. Predict six future XY points at 0.5 s spacing as a residual on constant velocity. A quadratic time envelope scales the residual from 1/36 at the first point to one at the last. It can limit corrections at the beginning of the plan. Evaluate its effect separately before drawing causal conclusions.

- Compare a flattened MLP, one-layer GRU and single-layer four-head Transformer with learned positions. Total parameters including unused auxiliary outputs are 4,270, 4,488 and 4,418. All use the same output layout. These standalone models do not inherit the student weights.
- Add 0.1 times six-class [longitudinal cross-entropy](longitudinal.md) to mean displacement loss. All Transformer variants share initial weights per seed. Classification shares the encoder and hidden layer with the trajectory head.
- Lane adds a 12-value offset from constant velocity to the first [directed centerline proposal](route_bank.md) at matching progress, zero when unavailable. Fusion also adds positions and two-frame velocity estimates of up to four nearest vehicles, with zero velocity when history is missing. These are direct feature inputs. Neither variant has the full Map-8 bank or a low-speed fallback.

For each seed, use identical shuffled batches of 256 over 24 epochs, AdamW at 0.003, default weight decay 0.01, gradient norm cap 1, no dropout or early stopping. No architecture-specific search. The frozen student and hard gate are cached system references with additional inputs and training. They are not matched architecture comparisons.

Open ADE is the mean over six points. Nonreactive replay updates the prediction 12 times in six seconds. Overlap and off-map rates are proxies. Start and hold crossing measure reaching 2 m on 105 starts and 357 holds. Seed averages precede 5,000 paired bootstrap resamples of complete drives. Intervals describe drive variation conditional on the seeds and do not account for hyperparameter or seed uncertainty.

## Reproduce

Use the existing longitudinal, neighbor and [route gate](route_gate.md) caches. Set BOS to the Boston GeoPackage in Bash. Append --resume after the seed only for an interruption with identical code and inputs.

~~~bash
set -e
python -m experiments.history5 "$BOS" prepare
for seed in 17 37 73
do
    python -m experiments.history5 "$BOS" "$seed"
done
python -m experiments.history5_report
cp artifacts/joint/history5_{scores,pairs,aux}.csv results/
python -m experiments.plot_history5
python -m unittest discover -s tests
~~~
