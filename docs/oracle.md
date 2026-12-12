# Where are starts lost?

The four trajectories often contain a much better match to logged motion than the selected trajectory. Investigate ranking first. Simply asking for a trajectory that reaches 2 m cannot distinguish starts from holds.

![Local candidate errors and closed-loop crossings](../figures/oracle.png)

## Scope

Use the 17 Pittsburgh development drives only. Reproduce [V3](ppo_v3.md) on 94 starts and 332 holds for seeds 17, 37 and 73. We matched episode indices and verified the replay against saved V3 states. No retraining or test queries. These are 426 distinct episodes, each evaluated three times. The simulator replays nonreactive traffic.

Initial speed is below 0.5 m/s. A recorded start reaches 2 m from the starting position in six seconds. Holds stay within 0.5 m. The event is displacement in any direction, not a direction or timing check. At the initial decision all start and hold runs offer at least one 2 m candidate, yet only 44 of 94 recorded starts cross within three seconds.

## Fixed-state ranking

To avoid treating late starts as immediate starts, choose the first half-second decision whose three-second horizon includes the first recorded 2 m crossing. Use decision zero for holds. This retrospective anchor uses future information only for analysis. Measure each candidate in world coordinates from the V3 simulated state, against six logged positions at 0.5 s spacing. Interpolate the recorded trajectory and hold the final sample for any missing fraction of the last tick (at most 90 ms). The 2 m threshold always uses the episode origin.

| Start anchor, 282 episode-seed pairs | Reaching 2 m in the plan | Mean 3 s ADE |
|---|---:|---:|
| Highest original generator logit | 56/282 (19.86%) | 1.162 m |
| Highest PPO V3 adjusted logit | 34/282 (12.06%) | 1.178 m |
| Lowest ADE among four | 206/282 (73.05%) | 0.379 m |

All 282 sets included a crossing option. PPO switched 22 crossing choices to non-crossing choices and made zero switches in the opposite direction. This compares rankings on identical V3 states, not two independent closed-loop runs. On holds the original and V3 choices averaged 0.069 and 0.057 m ADE. The best available averaged 0.048 m.

Over all 12 decisions, ignore forecast points after six seconds. Among 161 missed start runs, zero lacked a crossing option throughout, 160 never selected one, and one selected one but fell short. This last case could reflect replanning, timing or tracking. We cannot isolate a controller fault. Independently executing each candidate for five control ticks reproduced the actual selected state. At the start anchor the largest available half-second travel exceeded selected travel by just 0.077 m on average. The controller uses near-term targets and executes only half a second per plan.

## Replanned future-informed diagnostic

At each decision regenerate four candidates from the current simulated state. Select minimum ADE over up to six remaining half-second targets. Repeat after executing 0.5 s. This greedy oracle uses logged future positions and is neither deployable nor a global optimum. Later states can differ from V3.

| Six-second metric | V3 | Oracle | Oracle minus V3, 95% paired interval |
|---|---:|---:|---:|
| Starts reaching 2 m | 42.91% | 99.29% | +56.38 pp [47.32, 65.96] |
| Holds reaching 2 m | 8.43% | 3.41% | -5.02 pp [-6.36, -3.71] |
| Start mean error | 2.967 m | 0.691 m | -2.275 m [-2.875, -1.724] |
| Hold mean error | 0.152 m | 0.099 m | -0.053 m [-0.069, -0.037] |

The oracle also increased start map departures from 0 to 4.26%. Minimum error alone does not enforce road constraints. Intervals resample whole drives 5,000 times after averaging paired differences across fixed seeds. They do not include retraining uncertainty.

## Next controlled experiment

Freeze the generator and compare prior-only ranking, V3 and a supervised scorer trained on training-drive candidate errors. Use only observed inputs at inference. Log changes in both directions, including hold false starts, map departure and onset timing. Develop on these 17 drives and reserve fresh logs for confirmation. Earlier test drives have already informed prior reports.

## Reproduce

Use the V3 checkpoints and development traces. Set MAP to the Pittsburgh GeoPackage in Bash. Per-episode trajectories stay local.

~~~bash
python -m experiments.oracle_replay "$MAP"
python -m experiments.audit_oracle "$MAP"
python -c "from pathlib import Path; import shutil; [shutil.copy(p, 'results') for p in Path('artifacts/joint').glob('oracle_*.csv')]"
python -m experiments.plot_oracle
python -m unittest discover -s tests
~~~

[Per-seed and mean scores](../results/oracle_scores.csv) / [Paired intervals](../results/oracle_paired.csv)
