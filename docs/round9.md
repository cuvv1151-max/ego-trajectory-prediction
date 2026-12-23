# Round 9: Las Vegas

**Verdict.**
- **C1 is confirmed.** On 100 sealed Las Vegas drives, the hold-rule MPC (R1) cut box overlap from 7.00% to 3.94%: −3.06 pp, with a 95% interval of −3.34 to −2.78. All four guardrails held. Overlap fell in 99 drives and rose in none.
- **C2 is not confirmed.** The diffusion planner with v1's start switch (G) had more replay error than R1, not less: +0.151 m (+0.128 to +0.176), in 89 of 100 drives and with every seed. Its guardrails held.
- **C3 is descriptive.** PDM-Closed (P) had the fewest overlaps, 2.90%, and by far the largest replay error, 2.896 m. It drove off in 69% of the clips in which the logged car stayed put.

The rules were fixed in the [plan](round9_plan.md) before any Las Vegas log was read. Three amendments covered [archive integrity](round9_amendment01.md), [transport](round9_amendment02.md) and the [scoring harness](round9_amendment03.md). None changed a system, a metric or a rule.

![Overlap and replay error per drive, and where the diffusion planner loses](../figures/round9.png)

*Left and middle: one dot per drive, averaged over its clips and the three seeds. Right: see [Where G's extra error arises](#where-gs-extra-error-arises).*

## Systems

| Name | Planner | Executor |
|---|---|---|
| R0 | Calibrated switch, confirmed in [round 6.5](round65.md) | Pursuit tracker |
| R1 | Same as R0 | Hold-rule MPC (H2), confirmed in [round 8](round8.md) |
| G | At 2/3 m/s or faster, the medoid of 16 samples from a route-conditioned diffusion model; below that, R0's planner | H2 |
| P | PDM-Closed, a rule baseline | Pursuit tracker |

G is not a learned planner alone: its start decisions come from R0's planner, which made 43 to 44% of its plans here.

## Order of events

| Time (UTC+8) | Commit | Step |
|---|---|---|
| 18 Dec 15:57 | 82e8142, 46c04a6, 2339a44 | Plan, selection of G, and prelock |
| 18 Dec 16:14 | e0e781f | Amendment 01, before any database was opened |
| 18 Dec 16:22 | 7a084ce | Split of 569 eligible drives: 10 for integration, 100 for the test, 459 in reserve |
| 18 Dec 20:33 | 07a4418 | Reader and map checks on the integration drives |
| 18 Dec 20:41 | cd78cc2 | Lock |
| 21 Dec 09:04 | df8b13c | Amendment 02 |
| 21 Dec 23:51 | 55aab6f | 100 test drives ingested: 1,283 databases, 20,962 scenes, 19,941 clips |
| 23 Dec 08:56 | 5233654 | Amendment 03 and the harness on main, after the harness had reproduced the stored development replays |
| 23 Dec 08:57 to 10:56 | | Replays: ten runs over all 100 drives |
| 23 Dec 10:27 | 9ce70e3 | Program for the independent check pushed, before any outcome was printed |
| 23 Dec 11:00 | | Rules applied once |

## C1: R1, the hold-rule MPC, against R0

| Criterion | Rule | Value | Result |
|---|---|---:|---|
| Primary: box overlap | upper bound < 0 | −3.06 pp (−3.34 to −2.78) | pass |
| G1 false departure, holds | upper bound ≤ +1.5 pp | −0.21 pp (−0.29 to −0.12) | pass |
| G2 map departure | estimate ≤ +0.5 pp | −0.47 pp (−0.59 to −0.36) | pass |
| G3 mean error | estimate ≤ +0.05 m | +0.004 m (−0.003 to +0.012) | pass |
| G4 2 m crossing, near-rest starts | estimate ≥ −2 pp | −0.46 pp (−0.98 to +0.04) | pass |

## C2: G, the diffusion planner, against R1

| Criterion | Rule | Value | Result |
|---|---|---:|---|
| Primary: mean error | upper bound < 0 | **+0.151 m (+0.128 to +0.176)** | **fail** |
| G1 box overlap | estimate ≤ +0.5 pp | −0.53 pp (−0.72 to −0.35) | pass |
| G2 map departure | estimate ≤ +0.5 pp | −0.90 pp (−1.08 to −0.74) | pass |
| G3 false departure, holds | upper bound ≤ +1.5 pp | +0.01 pp (−0.01 to +0.05) | pass |
| G4 first contact with a vehicle ahead | estimate ≤ +0.5 pp | +0.23 pp (+0.12 to +0.33) | pass |

## Every outcome

| Outcome | R0 | R1 | G | P |
|---|---:|---:|---:|---:|
| Box overlap | 7.00% | 3.94% | 3.41% | 2.90% |
| First contact with a vehicle ahead | 3.22% | 0.69% | 0.92% | 1.47% |
| First contact beside or behind | 3.78% | 3.25% | 2.49% | 1.43% |
| Map departure | 1.84% | 1.37% | 0.46% | 0.28% |
| Mean error (m) | 1.350 | 1.354 | 1.505 | 2.896 |
| Final error (m) | 3.918 | 3.847 | 4.191 | 6.162 |
| Mean error, moving (m) | 2.034 | 2.056 | 2.316 | 3.255 |
| False departure, holds | 1.11% | 0.90% | 0.92% | 69.26% |
| 2 m crossing, near-rest starts | 43.26% | 42.80% | 43.73% | 95.38% |
| 2 m crossing, rolling starts | 65.11% | 63.43% | 63.55% | 97.12% |
| Progress (m) | 20.833 | 20.735 | 21.062 | 22.209 |
| Jerk RMS (m/s³) | 0.746 | 0.774 | 1.047 | 1.747 |

| Difference (95% interval) | C1: R1 − R0 | C2: G − R1 | C3: P − R1 |
|---|---:|---:|---:|
| Box overlap (pp) | −3.06 (−3.34 to −2.78) | −0.53 (−0.72 to −0.35) | −1.03 (−1.39 to −0.69) |
| First contact with a vehicle ahead (pp) | −2.54 (−2.77 to −2.30) | +0.23 (+0.12 to +0.33) | +0.79 (+0.58 to +0.99) |
| First contact beside or behind (pp) | −0.53 (−0.65 to −0.41) | −0.76 (−0.93 to −0.60) | −1.82 (−2.09 to −1.56) |
| Map departure (pp) | −0.47 (−0.59 to −0.36) | −0.90 (−1.08 to −0.74) | −1.09 (−1.28 to −0.91) |
| Mean error (m) | +0.004 (−0.003 to +0.012) | +0.151 (+0.128 to +0.176) | +1.542 (+1.470 to +1.617) |
| Final error (m) | −0.071 (−0.094 to −0.048) | +0.344 (+0.277 to +0.414) | +2.315 (+2.120 to +2.524) |
| Mean error, moving (m) | +0.021 (+0.010 to +0.033) | +0.260 (+0.223 to +0.297) | +1.199 (+1.108 to +1.297) |
| False departure, holds (pp) | −0.21 (−0.29 to −0.12) | +0.01 (−0.01 to +0.05) | +68.36 (+65.22 to +71.54) |
| 2 m crossing, near-rest starts (pp) | −0.46 (−0.98 to +0.04) | +0.92 (+0.40 to +1.47) | +52.58 (+49.15 to +55.94) |
| 2 m crossing, rolling starts (pp) | −1.68 (−3.82 to +0.21) | +0.12 (+0.00 to +0.38) | +33.69 (+28.37 to +38.74) |
| Progress (m) | −0.098 (−0.114 to −0.082) | +0.327 (+0.265 to +0.388) | +1.475 (+1.385 to +1.566) |
| Jerk RMS (m/s³) | +0.028 (+0.018 to +0.038) | +0.273 (+0.261 to +0.285) | +0.973 (+0.952 to +0.993) |

The clips: 19,941 in all, 11,740 moving at the start, 6,647 holds in 99 drives, 866 near-rest starts in 94 drives and 278 rolling starts in 84 drives.

Per seed:

| Comparison | Seed | Overlap (pp) | Map departure (pp) | Mean error (m) |
|---|---|---:|---:|---:|
| C1 | 17 | −2.31 (−2.58 to −2.04) | −0.33 | +0.014 (+0.007 to +0.022) |
| C1 | 37 | −3.61 (−4.02 to −3.21) | −0.19 | +0.006 (−0.003 to +0.015) |
| C1 | 73 | −3.27 (−3.60 to −2.94) | −0.90 | −0.007 (−0.014 to +0.001) |
| C2 | 17 | −1.38 (−1.70 to −1.07) | −0.71 | +0.036 (+0.008 to +0.064) |
| C2 | 37 | −0.12 (−0.33 to +0.09) | −0.50 | +0.120 (+0.096 to +0.145) |
| C2 | 73 | −0.09 (−0.37 to +0.19) | −1.51 | +0.297 (+0.265 to +0.329) |

Cost, measured with two CPU threads on 100 test clips, one at a time:

| | Parameters | Planning time per call, p50 / p95 | Replay time per seed, four runs in parallel |
|---|---:|---:|---:|
| R0 | 12,832 | 84.3 / 90.7 ms | 5 min |
| R1 | 12,832 | same planner | 34 to 41 min |
| G | 1,176,514 for the diffusion model, 10 steps, 16 samples | 21.9 / 87.2 ms | 84 to 85 min |
| P | none | 7.3 / 10.9 ms | 48 min |

G's median call uses the diffusion model alone; its slow calls are R0's planner at low speed. P found no lane in 0.005% of its plans, scored every proposal zero in 1.3%, and used its emergency brake in 0.7%.

## Reading

**C1.**
- **Round 8's result replicates.** Overlap fell by 48% in Singapore and falls by 44% here. The effect holds with every seed, and leaving out any one drive moves it by at most 0.05 pp.
- **Most of it is contacts with a vehicle ahead,** which fall by 79%, from 3.22% to 0.69%. Those beside or behind fall by 14%: traffic in the replay does not react to the ego vehicle.
- **The price is small.** Moving clips gain 2 cm of mean error, and the car covers 10 cm less in six seconds.

**C2.**
- **The verdict is not confirmed, and the interval lies wholly on the wrong side.** G replays the logged drives less closely than R1.
- **Its lower overlap and map departure are guardrails, not claims.** The overlap gain comes almost entirely from seed 17, and G meets a vehicle ahead slightly more often than R1.
- **Development had warned of this.** G was 0.277 m better than R1 in Boston and 0.134 m worse in Singapore ([development log](v2_dev.md)). G's diffusion model trained on Boston and Pittsburgh drives. It has beaten R1 only in Boston.

**C3.** PDM-Closed drives toward the speed limit and has no notion of why a logged driver waits, so distance from the log says little about its quality. Its few overlaps come together with very different driving: it leaves 69% of the holds.

## Where G's extra error arises

Written after the verdicts. The groups were chosen after seeing them, so this suggests where to look and decides nothing. The table covers the 11,740 clips that start at 0.5 m/s or faster; the other 8,201 contribute −1% of the total gap.

| What the logged car did in six seconds | Clips | R1 (m) | G (m) | G − R1 (95% interval) | Share of the total gap |
|---|---:|---:|---:|---:|---:|
| Kept its speed within 2 m/s | 5,406 | 1.561 | 2.095 | +0.533 (+0.480 to +0.587) | 96% |
| Came to rest | 1,402 | 1.401 | 1.762 | +0.360 (+0.287 to +0.437) | 17% |
| Turned by more than 30° | 1,357 | 2.507 | 2.793 | +0.286 (+0.185 to +0.386) | 13% |
| Slowed by more than 2 m/s | 1,983 | 1.982 | 2.117 | +0.135 (+0.065 to +0.210) | 9% |
| Sped up by more than 2 m/s | 1,592 | 4.017 | 3.395 | −0.623 (−0.714 to −0.526) | −33% |

- **The gap is about speed, not direction.** At steady speed, the mean distance from the log along the road is 1.98 m for G and 1.47 m for R1; sideways it is 0.39 and 0.29 m.
- **G is the better planner when the logged car speeds up.** After six seconds R1 is 11.2 m behind the logged car on average, G 7.4 m.
- **A likely reason, not tested:** R0's planner corrects a constant-velocity forecast, which is hard to beat when the car keeps its speed. The diffusion model has to produce that speed itself.

Tables: [per drive](../results/round9_drives.csv), [by logged motion](../results/round9_motion.csv). `round9/describe.py` makes both, and the figure.

## Independent check

`round9/recheck.py` recomputes the round from the saved traces without the repository's metrics, bootstrap or rules. It takes rectangle contacts and the map area from shapely and the projection from pyproj. It was written, tested on Boston development replays and pushed while the replays ran, before any outcome was printed.

- **Clips.** Over all 199,410 replayed clips (ten runs of 19,941), no overlap, map departure, 2 m crossing or side of the first contact differs, and no other metric by more than 10⁻⁹.
- **Tables.** All 1,193 numbers and 1,079 counts in the [scores](../results/round9_scores.csv), [systems](../results/round9_systems.csv) and [decision](../results/round9_decision.csv) tables match to the last printed digit, and the verdicts are the same.
- **Traces.** Every replay starts from the logged state and stays within the vehicle model's limits.
- **Intervals.** Five other bootstrap seeds leave both primary outcomes on the same side of zero.

It checks what was made of the replays. The replays themselves ran once, in the locked environment. Before them, `round9/score.py verify` had [reproduced](../results/round9_scoring_check.json) the stored development replays of all four systems there.

## Consequences

- **The hold-rule MPC is now confirmed on sealed drives of two cities.** R1 stays the recommended system for contacts.
- **The diffusion planner does not replace R0's planner.**
- **These 100 drives are used up.** From now on they can only serve development. The 459 reserve drives of the split have not been opened.

## Limits

- **Held-out drives, not an unseen city.** The plan asks for a check of every upstream training and selection manifest before claiming transfer to a new city. That claim does not hold: 25 Las Vegas drives, all from nuPlan Mini, had been used before. Six tested the frozen [MLP](experiment_report.md); 19 selected and tested an early [low-speed gate](learned_gate.md) that no system here uses. The [split](../results/round9_split.json) excluded all 25. None of the systems was trained on Las Vegas logs: their models come from nuScenes, Pittsburgh and Boston.
- **Log replay.** Other vehicles follow their recordings. Box overlap is a simulation proxy without fault, not a collision, and nothing here ranks the systems on the official nuPlan benchmark.
- **One diffusion planner was tested.** G was picked among nine candidates on two reused development sets. Another one might do better or worse.
