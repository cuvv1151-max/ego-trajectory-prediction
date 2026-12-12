# Retaining behavior cloning during PPO fine-tuning

A weight of 0.5 is a candidate for further evaluation. It recovered most of the start crossings lost during [unregularized fine-tuning](bc.md), while keeping fewer hold crossings than BC alone. No positive weight matched the low hold crossing rate of unregularized PPO on average. This is an exploratory development choice.

![Four development metrics by weight and seed](../figures/regularized.png)

## Matched setup

Starting from the same 10-epoch BC checkpoint per seed, optimize the existing clipped PPO objective, value loss and entropy term plus a weighted demonstration loss.

~~~text
total_loss = ppo_loss + lambda * mean(-log policy(teacher_action | recorded_state))
~~~

The teacher action minimizes three-second ADE among four frozen candidates using the recorded future. The actor sees only historical and current context plus candidate features. Each PPO minibatch draws the same number of demonstrations uniformly with replacement from 14,805 overlapping examples on 2,115 episodes from 24 training drives. A dedicated generator seeded with seed + 10,000 keeps these draws separate from policy sampling. The loss gives the actor a direct supervised gradient. The critic retains its value objective. Both use joint gradient norm clipping. Do not compare raw joint losses across weights.

Seeds 17, 37 and 73 use the same episode order, Adam settings, six rollout updates, four optimization passes per update, 25,380 decisions per seed and progress coefficient 0.05 as the baseline. Every first rollout batch matched the archived mean return for its seed before weight updates. The new weights are 0.1, 0.5 and 1.0. BC and weight zero reuse cached per-episode results from the previous experiment, aligned by episode index and parent drive. BC is the checkpoint before PPO. Weight zero includes all six PPO updates.

## Development results

Greedy six-second replay used 1,652 episodes from the same 17 development drives. No test logs were used. Each value averages the three final policies. The two crossing rates use peak displacement of at least 2 m in any direction. A recorded start begins below 0.5 m/s and reaches 2 m. A recorded hold starts below 0.5 m/s and stays within 0.5 m. Crossing does not establish correct timing or intent.

| Metric | BC | 0 | 0.1 | 0.5 | 1.0 |
|---|---:|---:|---:|---:|---:|
| Start crossing (94) | 50.71% | 42.20% | 46.10% | 50.35% | 51.77% |
| Hold crossing (332) | 10.74% | 6.02% | 7.33% | 9.24% | 10.64% |
| Mean error (m) | 1.804 | 1.850 | 1.815 | 1.794 | 1.790 |
| Final error (m) | 5.156 | 5.276 | 5.162 | 5.127 | 5.119 |
| Box overlap | 4.66% | 4.20% | 4.12% | 4.26% | 4.26% |
| Map departure | 6.86% | 7.00% | 6.72% | 7.18% | 7.12% |
| Progress (m) | 25.691 | 25.590 | 25.637 | 25.787 | 25.753 |
| Longitudinal jerk RMS (m/s^3) | 1.395 | 1.349 | 1.358 | 1.382 | 1.381 |

### Why retain 0.5 as a candidate?

| Weight 0.5 minus reference | Versus 0, paired 95% interval | Versus BC, paired 95% interval |
|---|---:|---:|
| Start crossing | +8.16 pp [5.07, 11.60] | -0.35 pp [-2.22, 1.52] |
| Hold crossing | +3.21 pp [1.74, 4.55] | -1.51 pp [-2.27, -0.76] |
| Mean error (m) | -0.0558 [-0.0724, -0.0383] | -0.0095 [-0.0201, 0.0019] |
| Box overlap | +0.06 pp [-0.37, 0.46] | -0.40 pp [-0.74, -0.07] |

All three seeds improved start crossing and mean error versus zero. The increase in hold crossings varied by +8.73, +0.90 and 0.00 percentage points. Weight 1.0 gained another 1.42 pp in start crossings over 0.5 but added 1.41 pp in hold crossings. Its mean error advantage was only 4.4 mm, with a difference interval spanning zero. Weight 0.1 had the lowest observed overlap and departure rates. Its overlap difference versus zero also spans zero.

Intervals resample entire drives 5,000 times after averaging paired episode differences across fixed seeds. They exclude retraining uncertainty and have no multiple-comparison correction. Other vehicles follow recorded trajectories. Box overlap and map departure are geometric proxies in this [replay protocol](closed_loop.md).

The next check should freeze 0.5, BC and weight zero before scoring on new drives excluded from training and tuning. Measure the timing of first sustained movement as well as crossing rates. The prior Pittsburgh test split has already been used in earlier reports.

## Reproduce

Complete the [BC experiment](bc.md#reproduce), retaining BC checkpoints, baseline training CSVs and per-seed metric caches. Set MAP to the Pittsburgh GeoPackage in Bash.

~~~bash
for seed in 17 37 73
do
    python -m experiments.train_regularized "$MAP" "$seed"
    python -m experiments.evaluate_regularized "$MAP" "$seed"
done
python -m experiments.evaluate_regularized summary
python -c "from pathlib import Path; import shutil; [shutil.copy(Path('artifacts/joint')/f, 'results') for f in ('reg_training.csv', 'reg_scores.csv', 'reg_paired.csv')]"
python -m experiments.plot_regularized
python -m unittest discover -s tests
~~~

[Per-seed scores](../results/reg_scores.csv) / [Paired differences](../results/reg_paired.csv) / [Training diagnostics](../results/reg_training.csv)
