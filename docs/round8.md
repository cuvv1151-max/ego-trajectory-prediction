# Round 8: an MPC that cannot leave a planned stop

**Verdict.**
- **C1 is confirmed.** The MPC executor with the hold rule (candidate H2) cut box overlap on the last 70 untouched Singapore drives from 3.79% to 1.97%: −1.82 pp, with a 95% interval of −2.10 to −1.54. All four guardrails held, and map departure fell by 2.8 pp.
- **C3 is rejected.** The calibrated switch had 14.5 cm less replay error than the distilled student, but 0.58 pp more overlap, just past the +0.5 pp guardrail.

The rules were fixed in the [plan](round8_plan.md) before any of these drives was read. The [pilot](round8_pilot.md) and [development page](round8_dev.md) record how H2 was chosen.

## Order of events

| Time (UTC+8) | Commit | Step |
|---|---|---|
| 00:32:42 | 6bbdc9b | Exploratory pilot on development data |
| 00:36:01 | 9569c74 | Plan merged into main |
| 00:40:46 | ed398bb | Candidates H0 to H2 and the development replay code |
| 08:07:05 | 307d38a | Development results and selection: H2 only, C1 and C3 |
| 08:17:21 | 8d08949 | Lock, ingestion and report code |
| 08:19:49 | 0a5edc7 | `results/round8_lock.json` pushed; the ingestion refuses to run without it |
| 08:21:19 | 50bba5d | 70 test drives ingested: 486 databases, 5,791 scenes, 5,377 episodes, 5,320 with the initial pose on the map |
| 08:30:29 | 41a3107 | Replays and report |

No code changed between the lock and the report.

## C1: R1, the hold-rule MPC with H2, against R0

| Criterion | Rule | Value | Result |
|---|---|---:|---|
| P1 box overlap | upper bound < 0 | −1.82 pp (−2.10 to −1.54) | pass |
| G1 false departure, holds | upper bound ≤ +1.5 pp | −0.12 pp (−0.44 to +0.08) | pass |
| G2 map departure | estimate ≤ +0.5 pp | −2.78 pp (−3.18 to −2.41) | pass |
| G3 mean error | estimate ≤ +0.05 m | +0.016 m (+0.005 to +0.028) | pass |
| G4 2 m crossing, near-rest starts | estimate ≥ −2 pp | −0.81 pp (−2.02 to 0) | pass |

| Outcome | R0 | R1 | Difference (95% interval) |
|---|---:|---:|---:|
| Box overlap | 3.79% | 1.97% | −1.82 pp (−2.10 to −1.54) |
| Map departure | 7.30% | 4.51% | −2.78 pp (−3.18 to −2.41) |
| Mean error (m) | 1.661 | 1.677 | +0.016 (+0.005 to +0.028) |
| Final error (m) | 4.909 | 4.891 | −0.018 (−0.051 to +0.016) |
| 2 m crossing, rolling starts | 56.8% | 54.5% | −2.3 pp (−4.8 to −0.4) |
| Progress (m) | 24.00 | 23.88 | −0.13 (−0.15 to −0.10) |
| Jerk RMS (m/s³) | 0.840 | 0.773 | −0.067 (−0.080 to −0.053) |

Per seed:

| Seed | Overlap | Map departure | Mean error |
|---|---:|---:|---:|
| 17 | −1.64 pp (−1.97 to −1.32) | −1.71 pp | +0.021 m |
| 37 | −2.05 pp (−2.43 to −1.67) | −2.29 pp | +0.039 m |
| 73 | −1.77 pp (−2.14 to −1.40) | −4.35 pp | −0.013 m |

Share of clips whose first overlap involves a vehicle ahead, or a vehicle beside or behind:

| System | Vehicle ahead | Vehicle beside or behind | Run time per seed (s) |
|---|---:|---:|---:|
| R0 | 2.10% | 1.69% | 19 to 20 |
| R1 | 0.55% | 1.43% | 136 to 139 |
| S | 1.78% | 1.43% | 17 to 18 |

**Reading.**
- **Contacts fall about 74% where the MPC can act.** Contacts that begin with a vehicle ahead drop from 2.10% to 0.55%. Those starting beside or behind change little, because traffic in the replay does not react to the ego vehicle.
- **The ego vehicle leaves the map less often** and drives more smoothly.
- **The cost is small.** Mean error rises by 1.6 cm, progress falls by 13 cm, and rolling starts lose 2.3 pp.
- **The hold rule did its job.** Held vehicles stay put, and near-rest starts stay within the guardrail.
- **The effect holds for every seed.**
- **Run time is high.** The MPC executor costs about seven times the pursuit tracker's run time.

## C3: R0 against the distilled student S

| Criterion | Rule | Value | Result |
|---|---|---:|---|
| P1 mean error | upper bound < 0 | −0.145 m (−0.190 to −0.100) | pass |
| G2 map departure | estimate ≤ +0.5 pp | −2.99 pp (−3.89 to −2.06) | pass |
| G3 box overlap | estimate ≤ +0.5 pp | **+0.58 pp (+0.14 to +1.02)** | **fail** |

Start behaviour, reported without a verdict as the plan required:

| Outcome | S | R0 | Difference |
|---|---:|---:|---:|
| False departure, holds | 17.1% | 1.7% | −15.4 pp (−17.7 to −13.0) |
| 2 m crossing, near-rest starts | 34.3% | 9.8% | −24.6 pp (−28.7 to −20.6) |
| Jerk RMS (m/s³) | 1.260 | 0.840 | −0.421 |

**Reading.**
- **The verdict is rejected.** R0's replay error is lower by a wide margin, and so is its map departure. But its overlap rate is 0.58 pp higher, and the plan set a 0.5 pp guardrail. The gap is largest for seed 17, at +0.89 pp.
- **R0 cannot replace the student on these grounds.** That holds for the combination tested here.
- **R1 is not covered by C3.** R1 has 1.97% overlap, against the student's 3.21%, but it was not the system named in C3, and no conclusion about it is drawn here.

## Independent check

A separate script recomputed the results from the nine raw replay files, with its own bootstrap code. It confirmed:
- the lock stamp in every file;
- that the test cache hash matches the published ingestion summary;
- every C1 and C3 criterion above, to every printed digit.

## Consequences

- **The hold-rule MPC with H2 is the first executor confirmed to improve the round 5 family's closed-loop safety proxies.** It is confirmed on the last untouched Singapore drives, with the pursuit tracker as reference.
- **The student remains the primary system** for replay comparisons, because C3 was rejected.
- **No untouched drives remain in the downloaded archives.** Any further confirmation needs new data, for example another nuPlan city or newly released logs.
