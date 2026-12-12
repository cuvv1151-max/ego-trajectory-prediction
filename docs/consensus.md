# Online trajectory consensus

The medoid is a promising candidate for reducing false movement during recorded stops. Its mean position error fell on all 17 development drives relative to the average of separate member runs. It costs about three times as much per planning call in our serial CPU implementation.

![Development results](../figures/consensus.png)

## Motivation and method

Start from the [BC-regularized PPO](regularized.md) checkpoints at weight 0.5 for seeds 17, 37 and 73. Among 332 recorded holds, 69 had a crossing in at least one separate member replay. In 49 of those 69, only one member crossed. We used this development observation to motivate the method, so this comparison is exploratory.

Every half-second all three frozen policies receive identical simulated ego history and observed traffic. Each generates four trajectories and greedily selects one. Their mode indices need not correspond. We aggregate the three selected trajectories in the shared ego frame before passing one plan to the original controller.

- Mean plan averages the three coordinates at each of the six future times, separately for x and y.
- Medoid takes the member plan with the smallest average Euclidean distance to the others across six waypoints. Ties follow seed order. This preserves a proposed plan.
- Single average averages the metrics of three independent closed-loop runs. It is a reference statistic, not an executable policy.

Both ensembles replan from the evolving shared state for 12 decisions. The vote counts describe complete independent runs and are never inputs. No additional training or test-set evaluation was performed.

## Six-second Pittsburgh development replay

| Metric | Single average | Mean plan | Medoid | Medoid minus single average, 95% interval |
|---|---:|---:|---:|---:|
| Hold reaching 2 m (332) | 9.24% | 7.23% | 5.12% | -4.12 pp [-5.74, -2.12] |
| Start reaching 2 m (94) | 50.35% | 48.94% | 51.06% | +0.71 pp [-2.20, 3.92] |
| Mean error (m) | 1.794 | 1.707 | 1.707 | -0.087 [-0.106, -0.068] |
| Final error (m) | 5.127 | 4.820 | 4.814 | -0.313 [-0.397, -0.238] |
| Progress (m) | 25.787 | 25.972 | 25.943 | +0.156 [0.097, 0.217] |
| Vehicle box overlap | 4.26% | 4.12% | 4.00% | -0.26 pp [-0.79, 0.30] |
| Map departure | 7.18% | 6.96% | 6.72% | -0.46 pp [-1.02, 0.04] |
| Longitudinal jerk RMS (m/s^3) | 1.382 | 1.261 | 1.310 | -0.072 [-0.091, -0.055] |

All-episode metrics cover 1,652 episodes. Below 0.5 m/s initial speed, a logged peak displacement of at most 0.5 m defines a hold and at least 2 m defines a start. Simulated crossing means peak displacement of at least 2 m in any direction. Intervals use 5,000 paired resamples of complete drives, conditional on these fixed weights. They exclude retraining and method-selection uncertainty. The replay uses nonreactive vehicle tracks and geometric proxies.

| Member seed | Mean error (m) | Start crossings | Hold crossings |
|---|---:|---:|---:|
| 17 | 1.838 | 51/94 | 48/332 |
| 37 | 1.757 | 46/94 | 11/332 |
| 73 | 1.788 | 45/94 | 33/332 |
| Medoid | 1.707 | 48/94 | 17/332 |

Seed 37 had fewer hold crossings than the medoid. Among the 49 single-dissenter holds the medoid crossed in five. It also crossed in one hold where all independent runs stayed below 2 m. The changing state makes an online ensemble different from voting over final outcomes. Start, overlap and departure intervals include zero. The two ensembles have nearly identical mean error and the paired hold difference between them also spans zero.

## Cost and next step

The CPU benchmark times a planning call on the first 32 training states as a single batch. It uses three PyTorch threads, three warm-up calls per method and 30 timed calls with rotating order. It includes candidate generation and scoring but excludes observation construction, controller and replay. Median and 95th percentile in milliseconds were 83.6 / 87.9 for seed 17, 252.3 / 277.9 for medoid, and 253.1 / 268.0 for mean plan. These batch timings do not establish vehicle latency.

Keep the medoid as a candidate teacher. A lower-cost next experiment could distill its choices on training drives and compare a single student with the teacher on new drives.

## Reproduce

Retain the three reg05 checkpoints and reg_metrics caches from [regularization](regularized.md#reproduce). Set MAP to the Pittsburgh GeoPackage in Bash.

~~~bash
python -m experiments.ensemble_replay "$MAP" medoid
python -m experiments.ensemble_replay "$MAP" mean
python -m experiments.evaluate_consensus
python -m experiments.benchmark_consensus "$MAP"
python -c "from pathlib import Path; import shutil; [shutil.copy(p, 'results') for p in Path('artifacts/joint').glob('ensemble_*.csv')]"
python -m experiments.plot_consensus
python -m unittest discover -s tests
~~~

[Scores](../results/ensemble_scores.csv) / [Intervals](../results/ensemble_paired.csv) / [Disagreement](../results/ensemble_votes.csv) / [Timing](../results/ensemble_timing.csv)
