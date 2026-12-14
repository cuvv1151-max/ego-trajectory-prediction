# Round 7 development

This page records development for the [round 7 plan](round7_plan.md). The round 7 test drives and the untouched remainder have not been read.

## 7a: MPC implementation

The executor lives in `src/models/mpc.py`. A new replay loop, `src/simulation/executor.py`, accepts any executor. The round 6 replay code is untouched, so the earlier locks stay valid.

- **Equivalence.**
  - The pursuit executor reproduces the existing replay bit for bit, on synthetic scenes and on 400 real clips.
  - An MPC whose only candidate is the zero offset also reproduces it exactly.
- **Drivable area.** The union of lane, connector and intersection polygons is rasterized once per map at 0.5 m cells, with pixel centres on the grid. The Boston map has polygons with holes; each covers its exterior minus its holes, as in the metric, and a hole never removes area covered by another polygon. The first Boston grid run stopped at the earlier no-holes check, before any replay. Cell-level errors at polygon edges only affect the cost. The map-departure metric still uses the exact polygon test. On a small test map with a long perimeter, the raster agreed with the exact test on 99.3% of random points at 0.25 m cells.
- **Other vehicles.** A vehicle is checked only if it could reach the ego vehicle within 3 s. The bound uses both speeds, the ego vehicle's 2.5 m/s² acceleration limit, both rectangles and the margin. No vehicle that could touch the ego vehicle is skipped.
- **Ties** go to the unmodified pursuit command.
- **Speed.** On 400 clips with the calibrated switch and two CPU threads, one replay took 6 to 7 s with the pursuit tracker and 13 to 14 s with the MPC. For timing and the code path, the MPC ran on 400 clips of the round 6b Singapore test cache. Their outcomes were not computed or used for any decision.

## Scale check behind Amendment 1

Each synthetic scene is a straight 12 m wide road with one stopped vehicle ahead. The planner keeps driving at the initial speed, so the pursuit tracker hits the vehicle in every scene. Each cell gives the share of three episodes, with slightly different gaps, in which the MPC still touched the vehicle. The settings were w_m = 10, m = 0 and the registered 0.9 discount.

| Contact weight w_c | 5 m/s, 25 m | 10 m/s, 40 m | 10 m/s, 60 m | 15 m/s, 80 m |
|---:|---:|---:|---:|---:|
| 10 | 1.00 | 1.00 | 1.00 | 1.00 |
| 100 | 0 | 0 | 0 | 1.00 |
| 1000 | 0 | 0 | 0 | 0 |

w_c = 10 cannot stop for a stopped vehicle at urban speeds. [Amendment 1](round7_plan.md#amendments) therefore replaced the grid's contact weights {10, 100} with {100, 1000}. It was recorded before any MPC replay on real development data.

## Running the 7a grid

For each city and seed, `dev` replays R0 and the eight configurations on every development clip. It never overwrites an output. The R0 replay is also compared with the round 6.5 calibrated replay; they should match exactly.

~~~text
python -m experiments.round7_mpc dev BOSTON_MAP boston SEED
python -m experiments.round7_mpc dev SINGAPORE_MAP singapore SEED
python -m experiments.round7_mpc report boston
python -m experiments.round7_mpc report singapore
python -m experiments.round7_mpc choose
~~~

`choose` applies the plan's rule to both cities. It writes `results/round7_executor.json`, which names the configuration that goes forward, or the pursuit tracker if none qualifies.

## 7a results: no configuration qualifies

Each configuration ran against R0 on every development clip with all three seeds, in both cities. The R0 replays matched the round 6.5 calibrated replays exactly in both cities and all seeds. The full tables are in `results/round7_mpc_boston.csv` and `results/round7_mpc_singapore.csv`.

The table compares each configuration with R0, averaged over seeds. Overlap and mean error are point estimates. False departure is the upper bound of the 95% interval. R0's overlap rate is 7.84% in Boston and 3.32% in Singapore; its false-departure rate is 1.68% and 1.81%.

| Config | w_c | w_m | m | Boston overlap | Boston false departure | Boston mean error | Singapore overlap | Singapore false departure | Singapore mean error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mpc0 | 100 | 1 | 0 | −4.97 pp | +4.96 pp | +0.026 m | −1.85 pp | +3.40 pp | +0.029 m |
| mpc1 | 100 | 1 | 0.5 | −5.43 pp | +7.58 pp | +0.040 m | −2.20 pp | +4.49 pp | +0.032 m |
| mpc2 | 100 | 10 | 0 | −5.03 pp | +4.96 pp | +0.023 m | −1.85 pp | +3.40 pp | +0.016 m |
| mpc3 | 100 | 10 | 0.5 | −5.39 pp | +7.58 pp | +0.037 m | −2.19 pp | +4.49 pp | +0.019 m |
| mpc4 | 1000 | 1 | 0 | −5.09 pp | +7.18 pp | +0.039 m | −1.91 pp | +4.96 pp | +0.035 m |
| mpc5 | 1000 | 1 | 0.5 | −5.74 pp | +8.04 pp | +0.057 m | −2.24 pp | +6.23 pp | +0.044 m |
| mpc6 | 1000 | 10 | 0 | −5.07 pp | +7.18 pp | +0.036 m | −1.90 pp | +4.96 pp | +0.022 m |
| mpc7 | 1000 | 10 | 0.5 | −5.70 pp | +8.04 pp | +0.054 m | −2.22 pp | +6.23 pp | +0.031 m |

**Reading.**
- **Overlap falls by about two thirds.** The MPC cuts box overlap from 7.84% to 2.1–2.9% in Boston and from 3.32% to 1.1–1.5% in Singapore.
- **It does so partly by moving vehicles that should stay put.** False departure on holds rises in every configuration, and the upper bound of the rise is 3.4 to 8.0 pp, well past the 1.5 pp guardrail.
- **Near-rest starts and the map weight.** Near-rest crossing rises by 4 to 12 pp. With w_m = 10, map departure falls by about 0.6 pp in Boston and 3 pp in Singapore.
- **The likely cause.** Traffic in the replay does not react to the ego vehicle, and constant-velocity extrapolation of vehicles behind or beside it predicts contacts. The cheapest escape is often to move. This explanation has not been tested.

`results/round7_executor.json` records the outcome: no configuration qualifies, so 7a stops and 7b used the pursuit tracker. A contact cost restricted to vehicles ahead, or a hold-preserving constraint, would need its own plan and fresh data.

## 7b: PPO implementation

`experiments/round7_ppo.py` follows the plan. A few details the plan left open:

- **Observation.** The 32 inputs pass through a signed log transform, sign(x)·log(1 + |x|), as in the earlier PPO pilot. No statistics are fitted.
- **Losses.** One Adam optimizer covers both networks. The loss is the clipped surrogate, plus 0.5 times the squared value error, minus 0.001 times the entropy.
- **Sampling.** Actions are sampled in the pre-tanh space; the probability ratio is taken there, where the tanh Jacobian cancels. Evaluation uses the mean action. Randomness comes from generators seeded with the planner seed.
- **Identity check.** An identity residual reproduces its executor's replay exactly, as a test confirms.
- **Training log.** Each batch records the mean return, mean scale and shift, the two standard deviations, the approximate KL, the clip fraction and the run time. The log is stored in the checkpoint.
- **Stop rule.** Each seed's final policy and the identity policy run on all Boston training part 3 episodes. The mean undiscounted return is compared, and the result is written to `results/round7_ppo_stop.json`.

The code path was run end to end on 300 clips of the round 6b test cache: three batches of 96 episodes, then the stop rule, development replay and report. Those numbers were not used for any decision.

~~~text
python -m experiments.round7_ppo train BOSTON_MAP SEED
python -m experiments.round7_ppo stop BOSTON_MAP
python -m experiments.round7_ppo dev BOSTON_MAP boston SEED
python -m experiments.round7_ppo dev SINGAPORE_MAP singapore SEED
python -m experiments.round7_ppo report boston
python -m experiments.round7_ppo report singapore
~~~

`dev` and `report` refuse to run unless the stop rule says continue.

## 7b results on development

**Training.** Each seed ran 40 batches, between 5 and 15 s each on the user's machine. The residual stayed close to the identity:
- the mean speed scale per batch stayed between 0.996 and 1.007;
- the mean lateral shift stayed under 1 cm;
- both standard deviations fell from 0.10 to about 0.084;
- the approximate KL stayed below 0.007 and the clip fraction below 0.08.

**Stop rule.** On the episodes of Boston training part 3, the final policy beat the identity for all three seeds, so the verdict was **continue**.

| Seed | Identity return | Final return | Difference |
|---|---:|---:|---:|
| 17 | −3.267 | −3.135 | +0.133 |
| 37 | −2.995 | −2.934 | +0.061 |
| 73 | −2.989 | −2.985 | +0.004 |

**Development, R2 against R0.** Seed means, with 95% intervals:

| Outcome | Boston | Singapore |
|---|---:|---:|
| Mean error, primary | −0.0005 m (−0.019 to +0.017) | −0.0085 m (−0.018 to +0.001) |
| False departure, holds | 0 (upper bound +0.28 pp) | 0 |
| 2 m crossing, near-rest starts | 0 | 0 |
| Box overlap | −0.85 pp (−1.26 to −0.47) | −0.47 pp (−0.61 to −0.34) |
| Map departure | −0.26 pp | +0.12 pp (upper bound +0.28) |
| Progress | +0.25 m | +0.36 m |
| Jerk RMS | −0.012 m/s³ | −0.044 m/s³ |

**Reading.**
- **The mean error gain comes from seed 17.** In Singapore, seed 17 falls by 0.093 m (−0.106 to −0.080). Seeds 37 and 73 together rise by 0.034 m (+0.025 to +0.043).
- **The policy has learned to go slightly faster.** This helps the seed that still plans short and overshoots for the other two.
- **The other effects are consistent across seeds.** Overlap and jerk fall, and progress rises.

## Selection

`python -m experiments.round7_confirm select` writes `results/round7_selection.json`:
- C1 is not run, because 7a stopped.
- C2, R2 against R0, goes forward: in both cities the mean error moved down and every guardrail held.
- The test run replays R0, R2 and the distilled student S.

The development interval for Singapore mean error already reaches +0.001 m. C2 may well end as not confirmed, even though its guardrails hold.

## Confirmation run

1. Lock with `python -m experiments.round7_confirm lock SINGAPORE_MAP`, then push `results/round7_lock.json`. The public lock unseals the 70 test drives.
2. Ingest them with `python -m experiments.round7_prepare ARCHIVE SINGAPORE_MAP`, then push `results/round7_test_ingest.json`.
3. Replay with `python -m experiments.round7_confirm eval SINGAPORE_MAP SEED` for each seed.
4. Report with `python -m experiments.round7_confirm report`. It writes:
   - the C2 scores and decision;
   - R0 against S;
   - the side of the first contact for each system;
   - run times.

The full path was checked on 120 clips of the round 6b test cache, without using any outcome. An untrained residual reproduced R0 exactly.
