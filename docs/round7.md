# Round 7: MPC execution and PPO refinement

**Verdict.**
- **7a, the MPC executor,** stopped in development. It cut box overlap by about two thirds, but it moved vehicles that should have stayed still.
- **7b, the PPO residual,** went to the 70 sealed Singapore drives. It was **not confirmed**. Replay mean error changed by −0.002 m, with a 95% interval of −0.012 to +0.007 m. All four guardrails held.

The rules were fixed in the [plan](round7_plan.md) and its Amendment 1 before the relevant data were read. The [development page](round7_dev.md) records how each component was built and selected.

## Order of events

| Time (UTC+8) | Commit | Step |
|---|---|---|
| 20:51:25 | 1897123 | Plan merged into main |
| 20:52:20 | b3eee07 | Test split published: ranks 1 to 70 of the 140 untouched reserve drives |
| 21:01:24 | 4ef08cf | MPC, development grid and Amendment 1, before any MPC replay on real data |
| 23:22:47 | 648285f | 7a development results: no MPC configuration qualifies |
| 23:34:47 | 22e8f8c | 7b stop rule and development results |
| 23:39:42 | 13f6866 | Selection (C2 only) and the lock, ingestion and report code |
| 23:42:51 | 82375c1 | `results/round7_lock.json` pushed; the ingestion refuses to run without it |
| 23:45:35 | a291bcd | 70 test drives ingested: 493 databases, 5,863 scenes, 5,449 episodes, 5,378 with the initial pose on the map |
| 23:49:08 | f6d4ab6 | Replays and report |

No code changed between the lock and the report.

## C2: PPO residual (R2) against the calibrated switch with the pursuit tracker (R0)

| Criterion | Rule | Value | Result |
|---|---|---:|---|
| P1 mean error, all clips | upper bound < 0 | −0.0023 m (−0.0118 to +0.0070) | fail |
| G1 false departure, holds | upper bound ≤ +1.5 pp | 0 (1.80% in both) | pass |
| G2 map departure | estimate ≤ +0.5 pp | +0.01 pp (−0.20 to +0.22) | pass |
| G3 box overlap | estimate ≤ +0.5 pp | −0.37 pp (−0.51 to −0.24) | pass |
| G4 2 m crossing, near-rest starts | estimate ≥ −2 pp | 0 (13.96% in both) | pass |

| Outcome | R0 | R2 | Difference (95% interval) |
|---|---:|---:|---:|
| Mean error (m) | 1.669 | 1.667 | −0.002 (−0.012 to +0.007) |
| Final error (m) | 4.909 | 4.859 | −0.050 (−0.083 to −0.017) |
| Box overlap | 3.66% | 3.30% | −0.37 pp (−0.51 to −0.24) |
| Map departure | 7.67% | 7.68% | +0.01 pp |
| Progress (m) | 23.97 | 24.33 | +0.36 (+0.33 to +0.39) |
| Jerk RMS (m/s³) | 0.852 | 0.808 | −0.044 (−0.049 to −0.039) |

Mean error per seed:

| Seed | Difference (95% interval) |
|---|---:|
| 17 | −0.084 m (−0.099 to −0.069) |
| 37 | +0.043 m (+0.031 to +0.053) |
| 73 | +0.034 m (+0.023 to +0.045) |

**Reading.**
- **The test repeated the development pattern.** The residual learned to drive slightly faster. That corrects seed 17, which still plans short after calibration, and overshoots for seeds 37 and 73. Averaged over seeds, mean error does not move.
- **Several effects are consistent across seeds.** Overlap, final error, progress and jerk all improve. None of them was the primary outcome, so none is claimed as confirmed.
- **Low-speed behaviour is untouched.** No hold and no near-rest start changed its 2 m outcome.

## Descriptive: the student and the calibrated switch

No verdict was registered for this comparison. Seed means over the 70 test drives:

| Outcome | Student S | R0 | R0 minus S (95% interval) |
|---|---:|---:|---:|
| Mean error (m) | 1.846 | 1.669 | −0.177 (−0.215 to −0.141) |
| Map departure | 11.32% | 7.67% | −3.66 pp (−4.67 to −2.70) |
| Box overlap | 3.49% | 3.66% | +0.18 pp (−0.27 to +0.64) |
| False departure, holds | 14.95% | 1.80% | −13.1 pp (−15.3 to −11.0) |
| 2 m crossing, near-rest starts | 35.3% | 14.0% | −21.4 pp (−25.5 to −17.4) |
| Progress (m) | 24.53 | 23.97 | −0.56 (−0.66 to −0.46) |
| Jerk RMS (m/s³) | 1.287 | 0.852 | −0.435 (−0.451 to −0.419) |

In round 6b, before calibration, the round 5 family trailed the student in Singapore by 10.5 cm. The calibrated system now leads it by 17.7 cm, departs the map far less often and drives more smoothly. The trade-off at low speed remains: the student starts from near rest more than twice as often as R0, but it also leaves about one hold in seven.

### First contact and run time

Share of clips whose first overlap involves a vehicle ahead of, or not ahead of, the ego rectangle's centre:

| System | Vehicle ahead | Vehicle not ahead | Run time per seed (s) |
|---|---:|---:|---:|
| R0 | 2.09% | 1.58% | 18 to 19 |
| R2 | 1.83% | 1.47% | 21 to 22 |
| S | 2.34% | 1.15% | 16 |

About 43% of R0's overlaps begin with a vehicle beside or behind the ego vehicle. Traffic in the replay does not react to the ego vehicle. This is consistent with the 7a finding that avoiding predicted contacts often meant leaving a stop.

## Independent check

A separate script recomputed the results from the nine raw replay files, with its own bootstrap code. It confirmed:
- the lock stamp in every file;
- that the test cache hash matches the published ingestion summary;
- every criterion above, to every printed digit;
- the comparison with the student.

## Consequences

- **The round 5 family reference stays R0:** the calibrated fixed switch with the pursuit tracker.
- **Neither an MPC executor nor a PPO residual is adopted.**
- **Candidate questions for later rounds,** each needing its own plan; the 70 remaining untouched Singapore drives are the only fresh data left:
  - an MPC whose contact cost covers only vehicles ahead, or that cannot leave a planned stop;
  - a per-seed residual, or a further calibration of seeds 37 and 73;
  - a pre-registered comparison between R0 and the distilled student, which may replace the student as the primary system.
