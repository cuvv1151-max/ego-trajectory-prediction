# PPO V2 | Does rewarding progress resolve missed starts?

Keep the supervised reranker as the project reference and V1 as the PPO baseline. V2 increased progress, but most of the gain came from moving episodes. It also increased departures from the mapped area and movement during recorded stops.

![Three selectors on matched development episodes](../figures/ppo_v2.png)

## Controlled change

Follow the [PPO pilot](ppo.md) and [six-second replay](closed_loop.md). Change only the weight on projected displacement from 0.05 to 0.20. Each half-second term projects simulated displacement onto recorded displacement, divides the dot product by the recorded length floored at 0.1 m, and clips the result between -1 m and the recorded length. The reference enters training rewards after rollout. Compare replay metrics across variants because the return scale changed.

Each seed (17, 37, 73) used 2,115 episodes from 24 training drives once, in six updates. The generator and controller stayed fixed. Greedy replay reused 1,652 episodes from 17 disjoint development drives. The supervised reference was cross-fitted on development drives and provides context only.

## Results

| Metric | V1 | V2 | V2 minus V1, paired 95% interval | Supervised |
|---|---:|---:|---:|---:|
| Progress (m) | 25.223 | 25.708 | +0.485 [0.418, 0.545] | 25.851 |
| Start reaching 2 m | 43.97% | 47.87% | +3.90 pp [1.22, 7.12] | 69.86% |
| Hold reaching 2 m | 8.84% | 9.94% | +1.10 pp [0.42, 1.79] | 21.79% |
| Outside map | 9.62% | 10.67% | +1.05 pp [0.74, 1.38] | 8.07% |
| Box overlap | 5.61% | 5.81% | +0.20 pp [-0.29, 0.72] | 5.11% |
| Mean error (m) | 1.936 | 1.958 | +0.022 [0.001, 0.047] | 1.831 |
| Final error (m) | 5.468 | 5.563 | +0.095 [0.019, 0.175] | 5.217 |
| Longitudinal jerk RMS (m/s^3) | 1.246 | 1.229 | -0.017 [-0.030, -0.001] | 1.364 |

For initial speed below 0.5 m/s, recorded peak displacement defines start (at least 2 m, 94 episodes), hold (at most 0.5 m, 332), or creep (24 between thresholds). The other 1,202 episodes start moving at or above 0.5 m/s. Reaching 2 m uses peak simulated displacement from the initial position in any direction. It cannot establish correct timing or intent.

Progress uses recorded arc length at the waypoint nearest the simulated endpoint. Moving episodes contributed 1,202 / 1,652 times 0.64569 m, or 96.8% of the overall gain. Start episodes gained 0.263 m each. All three seeds increased both start and hold crossing rates. Outside-map rates rose for two seeds and fell for one. The box overlap interval includes zero.

Intervals resample entire drives 5,000 times after averaging paired differences across the three fixed seeds. They exclude retraining uncertainty. Other vehicles follow fixed logs. Box overlap and rear-point map departure are replay proxies. These are exploratory development results with no independent test or convergence claim.

## Next experiment

Test a low-speed interaction feature based on observed lead motion and gap change. Compare against V1 with the same training budget. Freeze rules before opening fresh, disjoint parent drives. Report both crossing rates, progress, tracking and map departure with drive-level intervals. Exclude drives already used for tuning or training any component.

## Reproduce

Complete the [V1 steps](ppo.md#reproduce) first and retain its development traces, baseline traces and published scores. From the repository root run

~~~bash
python -m experiments.train_ppo /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg --variant ppo_v2
python -m experiments.evaluate_progress /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg
python -c "from pathlib import Path; import shutil; [shutil.copy(p, 'results') for p in Path('artifacts/joint').glob('ppo_v2_*.csv')]"
python -m experiments.plot_progress
python -m unittest discover -s tests
~~~

[Scores](../results/ppo_v2_scores.csv) / [Paired differences](../results/ppo_v2_paired.csv) / [Training diagnostics](../results/ppo_v2_training.csv)
