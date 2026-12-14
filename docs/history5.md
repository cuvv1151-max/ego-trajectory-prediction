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
| Add lane | 0.5982 | 2.1736 | 10.79% |
| Add lane and nearby vehicles | 0.5864 | 2.0417 | 7.30% |

![Boston development seed variation](../figures/history5.png)

Seeds 17, 37 and 73. Transformer minus MLP was -3.42 cm for open ADE (95% interval -4.58 to -2.32) and +4.26 cm in replay (+0.82 to +8.02). The Transformer had zero false departures but failed most starts. Its off-map rate was 16.48% compared with 6.79% for the MLP. The auxiliary loss raised mean replay error by 22.75 cm, with large seed variation. Macro F1 was 60.43% and start recall 2.04% for the three-second auxiliary task.

[Scores](../results/history5_scores.csv) | [Paired contrasts](../results/history5_pairs.csv) | [Auxiliary metrics](../results/history5_aux.csv)

## Context fusion on three seeds

Adding nearby vehicles to the lane model lowered six-second mean error on all three seeds and on 28 of 30 drives after averaging seeds. The paired change was -13.19 cm (95% drive bootstrap interval -15.75 to -10.50 cm), or a 6.07% reduction. Open ADE changed by -1.17 cm (-1.65 to -0.66 cm). These results apply to this development sample.

The lane effect is sensitive to seed choice. On seeds 17 and 37, adding the lane increased replay error from 2.2516 to 2.2818 m on average. On seed 73 it reduced error from 2.7508 to 1.9571 m. The three-seed mean favors the lane by 24.45 cm. The historical [two-seed scores](../results/history5_matched_scores.csv), [contrasts](../results/history5_matched_pairs.csv) and [auxiliary metrics](../results/history5_matched_aux.csv) are supplementary. The report option --partial recreates the earlier cohorts and overwrites the primary artifact tables. Run the default report again before exporting complete results.

Fusion still trails the student by 32.16 cm in replay. Its mean final error was 6.109 m, off-map rate 4.48% and overlap rate 9.74%. Mean replay errors reached 2.804 m during deceleration and 4.747 m on turns. Only 7.30% of starts reached 2 m, while 0.19% of holds crossed that threshold. The separate three-second intent classifier achieved 59.04% macro F1 and zero start recall.

Next, vary only the quadratic residual envelope under the same seeds and data. Compare the first predicted displacement, start crossing, false departures and overall replay error. Early residual suppression is a hypothesis to test.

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
