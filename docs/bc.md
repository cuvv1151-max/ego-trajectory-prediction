# Behavior cloning before PPO

BC had the lowest mean tracking error of the four selectors in this experiment. PPO fine-tuning reduced movement during recorded stops and vehicle box overlap, but lost much of BC's advantage at starts. Keep BC as the next tracking baseline and retain the hybrid as a trade-off experiment.

![Four selectors on matched development replay](../figures/bc.png)

## What the model imitates

Follow the [candidate audit](oracle.md) with a train-only teacher. For each of the 2,115 training episodes from 24 drives, use seven recorded anchors from 0 to 3 s in half-second steps. Each anchor uses the five latest sampled poses and actor frames. Draw four trajectories from the frozen generator. Transform them into world coordinates and compute ADE against six recorded ego positions at half-second intervals following the actual anchor time. Interpolate by timestamp, holding the last position for up to 90 ms at the edge. The label is the index with minimum ADE. Ties use the first index. This is a proxy label derived from the logged demonstration. It does not imply a human chose one of the four candidates.

Each seed has 14,805 overlapping examples. The [V3 architecture](ppo_v3.md) sees current and historical features, candidate geometry and generator priors. Future positions enter the label and offline reward only. Optimize the adjusted categorical policy by negative log likelihood for 10 epochs (Adam, 0.001, batches of 256, gradient norm cap 0.5). Average training agreement increased from 37.28% for the prior to 51.26% after cloning. These are in-sample diagnostics.

BC + PPO starts from the final cloned actor and the untrained critic. Reset Adam and use the same six PPO updates, episode order, progress coefficient 0.05 and 25,380 decisions per seed as PPO V3. The hybrid has an additional supervised training stage. No checkpoint or seed was picked using replay scores.

## Six-second development replay

All four selectors use the same frozen generator, controller and 1,652 episodes from 17 disjoint development drives. Original selects the highest raw logit. PPO V3 uses PPO alone. We reused their saved development traces after checking episode indices and verified their aggregate metrics. Both cloned policies were rolled out greedily. Seeds are 17, 37 and 73. No test logs were queried. These development drives have been used in previous iterations.

| Metric | Original | PPO V3 | BC | BC + PPO |
|---|---:|---:|---:|---:|
| Mean error (m) | 2.005 | 1.911 | 1.804 | 1.850 |
| Final error (m) | 5.792 | 5.390 | 5.156 | 5.276 |
| Progress (m) | 25.617 | 25.301 | 25.691 | 25.590 |
| Start reaching 2 m (94) | 53.19% | 42.91% | 50.71% | 42.20% |
| Hold reaching 2 m (332) | 13.25% | 8.43% | 10.74% | 6.02% |
| Start mean error (m) | 2.689 | 2.967 | 2.560 | 2.798 |
| Hold mean error (m) | 0.331 | 0.152 | 0.297 | 0.181 |
| Vehicle box overlap | 6.30% | 5.43% | 4.66% | 4.20% |
| Map departure | 14.99% | 9.54% | 6.86% | 7.00% |
| Longitudinal jerk RMS (m/s^3) | 1.299 | 1.246 | 1.395 | 1.349 |

Below 0.5 m/s initial speed, recorded peak displacement of at least 2 m defines a start and at most 0.5 m defines a hold. Simulated crossings measure peak displacement in any direction. They cannot establish correct onset or intent. Vehicle tracks are nonreactive and box overlap is a geometric proxy. See [replay definitions](closed_loop.md).

## Effect of fine-tuning

Differences are BC + PPO minus BC. Intervals use 5,000 paired drive bootstrap samples after averaging episode differences across the three fixed seeds. They do not capture retraining uncertainty.

| Metric | Change | 95% interval |
|---|---:|---:|
| Start crossing | -8.51 pp | [-11.52, -5.77] |
| Hold crossing | -4.72 pp | [-6.34, -2.91] |
| Mean error | +0.046 m | [+0.035, +0.059] |
| Box overlap | -0.46 pp | [-0.86, -0.06] |
| Map departure | +0.14 pp | [-0.11, +0.37] |

All three seeds reduced both crossing rates and increased mean error. Against PPO V3, the hybrid reduced hold crossings by 2.41 pp but the start difference of -0.71 pp had an interval spanning zero [-5.62, +3.60]. This does not establish an improvement at starts. The earlier cross-fitted supervised reranker used different training data and is outside this four-way comparison.

Next test a fixed auxiliary BC loss during PPO updates. Compare with both BC and unconstrained fine-tuning on development drives, then freeze the rule before evaluation on fresh drives. Track start onset, false movement, overlap and tracking jointly.

## Reproduce

Complete [V3](ppo_v3.md#reproduce) and retain the original and V3 development traces, frozen generator and training replay. Set MAP to the Pittsburgh GeoPackage in Bash.

~~~bash
python -m experiments.train_bc "$MAP"
for seed in 17 37 73
do
    python -m experiments.evaluate_bc "$MAP" "$seed"
done
python -m experiments.evaluate_bc summary
python -c "from pathlib import Path; import shutil; [shutil.copy(p, 'results') for p in Path('artifacts/joint').glob('bc_*.csv')]"
python -m experiments.plot_bc
python -m unittest discover -s tests
~~~

[Scores](../results/bc_scores.csv) / [Paired intervals](../results/bc_paired.csv) / [Cloning](../results/bc_training.csv) / [Fine-tuning](../results/bc_ppo_training.csv)
