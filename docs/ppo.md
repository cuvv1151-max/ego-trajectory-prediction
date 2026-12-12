# PPO pilot for selecting trajectories

PPO improved on maximum-logit selection, but the supervised reranker retained better tracking, progress and map coverage. Keep the supervised method as the reference. PPO was smoother and more reluctant to move at low speeds.

![Four trajectory selectors](../figures/ppo.png)

## Design

Start with the [closed-loop protocol](closed_loop.md). Hash the 112 training parent IDs with SHA-256 of the UTF-8 string `ppo-v1:` followed by the ID. Select the first 24 in digest order before training. Of 2,161 scenes, 2,115 meet the original replay checks. The other 46 fail the history or time-coverage check. Each of three seeds uses all 2,115 episodes once (25,380 decisions per seed). This is a small training run, with no convergence claim. All 17 development drives are separate. No test split was loaded.

At each half-second the frozen map-aware Transformer produces four trajectories. The actor adds a learned correction to each frozen logit. A shared two-hidden-layer network starts with zero output, reproducing the old distribution. The critic reads mean candidate features. Inputs include trajectory geometry and disagreement, current ego and lead motion, projected neighbor clearance and lane features. A signed log transform compresses feature scales. PPO training skips supervised ranker weights. The supervised reference itself was cross-fitted on development drives, so its training data and loss differ from PPO's.

Sample categorical actions during training and choose the largest adjusted logit during evaluation. The existing feedback controller executes five 0.1 s steps per decision. Each rollout lasts 12 decisions, including after overlap. Full episode rewards are computed after simulation. Logged future ego motion enters reward calculation and evaluation only. The per-decision reward is

~~~text
0.05 * progress - 0.12 * min(mean_position_error, 8)
- 2 * any_box_overlap - 1 * any_outside_map - 0.015 * mean_absolute_longitudinal_jerk
~~~

Progress projects simulated displacement onto recorded half-second displacement, dividing by recorded length floored at 0.1 m, clipped between -1 m and the recorded length. The evaluation progress metric instead uses the recorded waypoint nearest the final simulated pose. Overlap and departure penalties apply once per affected half-second, using the five sampled instants. Reward weights were chosen for this pilot. The training-only trajectory generator was frozen for policy fitting.

Each seed uses six on-policy batches (352 or 353 episodes each), four optimizer passes per batch and minibatches of 256 decisions. Adam uses 0.001, PPO clipping 0.2, gamma 0.97, GAE lambda 0.95, entropy coefficient 0.01 and gradient norm cap 0.5. Normalize advantages within a batch. Reload the last checkpoint without selecting by development performance. Logged returns sum undiscounted rewards. Different batches contain different scenes, so training return alone cannot establish learning.

## Development results

Mean of seeds 17, 37 and 73 across 1,652 reused six-second scenes. Traffic is nonreactive. Box overlap is a rectangular replay diagnostic. Map departure checks only a rear reference point. Neither is a real-world safety measurement.

| Method | Box overlap | Outside map | Mean error (m) | Progress (m) | Jerk RMS (m/s^3) | Return |
|---|---:|---:|---:|---:|---:|---:|
| Highest logit | 6.30% | 14.99% | 2.005 | 25.62 | 1.299 | -2.427 |
| One query | 5.35% | 12.75% | 1.989 | 25.75 | 1.417 | -2.293 |
| Supervised reranker | 5.10% | 8.07% | 1.831 | 25.85 | 1.364 | -1.868 |
| PPO | 5.61% | 9.62% | 1.936 | 25.22 | 1.246 | -2.046 |

PPO minus maximum-logit map departure was -5.37 percentage points (95% interval -6.24 to -4.53). Versus the supervised reranker, PPO increased departures by 1.55 points and reduced longitudinal jerk RMS by 0.117 m/s^3. Progress fell on all 17 drives, by 0.628 m on average (95% paired interval for the difference -0.735 to -0.516 m). Intervals use 5,000 whole-drive bootstrap draws after averaging over fixed seeds.

## Post-hoc progress audit

Use the full six-second recorded excursion for this audit. The earlier three-second window labels are different. Initial speed below 0.5 m/s defines the low-speed group. A recorded start reaches 2 m, a hold stays within 0.5 m, and the remaining low-speed episodes are creep.

- On 94 starts, PPO reaches 2 m in 43.97% of episodes versus 69.86% for the reranker. Mean progress is 3.78 versus 7.09 m.
- On 332 holds, PPO reaches 2 m in 8.84% versus 21.79%. The lower false-start frequency comes with lower start responsiveness.
- The 1,202 already-moving scenes account for 0.436 m of the aggregate progress gap and starts account for 0.188 m. Counts are per scene, rates average the three seeds.

Before changing reward weights, compare a larger fixed training budget on training-only validation drives. Monitor start responsiveness, false starts, overlap, map departure and progress together. Reserve untouched drives for confirmation.

## Reproduce

Run the preceding closed-loop experiment first, retaining its three baseline traces and original development replay. Use the same Python environment, ZIP and GeoPackage.

~~~bash
python -m experiments.prepare_replay /path/to/nuplan-v1.1_train_pittsburgh.zip train
python -m experiments.train_ppo /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg
python -m experiments.evaluate_ppo /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg
python -m experiments.ppo_audit
python -m unittest discover -s tests -p test_ppo.py
~~~

Copy the four aggregate PPO CSVs from artifacts/joint to results, then run python -m experiments.plot_ppo. Keep checkpoints and replay traces private.

[Evaluation](../results/ppo_scores.csv) / [Paired differences](../results/ppo_paired.csv) / [Progress audit](../results/ppo_audit.csv) / [Training diagnostics](../results/ppo_training.csv)
