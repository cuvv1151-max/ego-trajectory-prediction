# Round 6.5 development

This page records the development results of the [round 6.5 plan](round65_plan.md). Nothing here touches the Singapore holdout or the round 6 test drives.

## Fix A on Boston development

Calibration was fitted on the 5,321 moving clips of the 120 Boston training drives, with the form fixed in the plan. Every one of the 1,683 development clips (30 drives) was replayed twice per seed: once with the current fixed switch, once with the calibrated quadratic base model. Differences are calibrated minus current, with paired drive bootstrap intervals over seed means.

The uncalibrated replays matched the round 5.9 full replays exactly. The largest per-clip difference in mean error was 0 for all three seeds.

| Outcome | Clips | Current | Calibrated | Difference (95% interval) | Drives lower / higher |
|---|---:|---:|---:|---:|---:|
| Mean error, all clips (m) | 1,683 | 1.990 | 1.770 | −0.220 (−0.245 to −0.197) | 30 / 0 |
| Final error, all clips (m) | 1,683 | 5.952 | 5.120 | −0.832 (−0.928 to −0.742) | 30 / 0 |
| Mean error, moving clips (m) | 1,193 | 2.512 | 2.203 | −0.309 (−0.336 to −0.284) | 30 / 0 |
| 2 m crossing, rolling starts | 21 | 79.4% | 79.4% | 0 | 0 / 0 |
| 2 m crossing, near-rest starts | 84 | 44.4% | 44.4% | 0 | 0 / 0 |
| False departure, holds | 357 | 1.68% | 1.68% | 0 | 0 / 0 |
| Box overlap | 1,683 | 8.85% | 7.84% | −1.01 pp (−1.42 to −0.59) | 23 / 5 |
| Map departure | 1,683 | 4.48% | 4.02% | −0.46 pp (−0.79 to −0.14) | 16 / 7 |

Mean error per seed:

| Seed | Current (m) | Calibrated (m) | Difference (95% interval) | Drives lower / higher |
|---|---:|---:|---:|---:|
| 17 | 2.289 | 1.810 | −0.479 (−0.539 to −0.424) | 30 / 0 |
| 37 | 1.880 | 1.757 | −0.123 (−0.150 to −0.096) | 29 / 1 |
| 73 | 1.801 | 1.743 | −0.058 (−0.075 to −0.042) | 28 / 2 |
| 37 and 73 | 1.841 | 1.750 | −0.090 (−0.112 to −0.070) | 28 / 2 |

**Reading.**
- **Seed 17's gap mostly closes.** The spread of the three seeds' mean error shrinks from 0.49 m to 0.07 m.
- **Seeds 37 and 73 also improve.** They had a small opposite bias, overshooting the driven distance by 1 to 2%, and calibration removes it.
- **The closed-loop gain is larger than the open-loop one.** Seed 17's open-loop error on moving development clips falls 9%, from 0.754 to 0.689 m, while its replay mean error falls 21%. A small per-plan bias compounds over twelve replans.
- **Low-speed outcomes do not change.** Below 0.5 m/s the quadratic envelope keeps base plans near zero, and the start experts take over there.
- **One caveat.** Seed 17's map departure rises by 0.36 pp (−0.35 to +1.04), while its overlap falls by 2.85 pp.

**Status against the selection rule.** On Boston development, fix A lowers the primary outcome and stays inside every guardrail. Singapore development is next.

**Caveat.** Boston development has been used in six earlier rounds, so these estimates are optimistic. The calibration itself was fitted on training drives only, and its form was fixed before this run.

The table comes from `python -m experiments.round65_calibrate report boston`, which writes `results/round65_calibration_boston.csv`.

## Still to run

- **Fix B1 feasibility**, on Boston training drives only: `python -m experiments.round65_cue MAP` writes `results/round65_cue.json`.
- **Singapore development ingestion**, covering ranks 1 to 100 of the reserve: `python -m experiments.round65_prepare development ARCHIVE MAP` writes `results/round65_development_ingest.json`. It also keeps the traffic light statuses that fix B would need.
- **Fix A on Singapore development:** `python -m experiments.round65_calibrate sgdev MAP SEED` for each seed, then `report singapore`.
