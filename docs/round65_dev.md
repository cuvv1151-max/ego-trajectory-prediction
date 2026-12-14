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

**Status against the selection rule.** On Boston development, fix A lowers the primary outcome and stays inside every guardrail.

**Caveat.** Boston development has been used in six earlier rounds, so these estimates are optimistic. The calibration itself was fitted on training drives only, and its form was fixed before this run.

The table comes from `python -m experiments.round65_calibrate report boston`, which writes `results/round65_calibration_boston.csv`.

## Singapore development data

Ranks 1 to 100 of the reserve were ingested with the round 6b extraction, as summarized in `results/round65_development_ingest.json`:
- 707 databases and 8,654 scenes;
- 8,075 episodes, with 579 scenes rejected under the Boston sampling rule;
- 7,981 initial poses on the map;
- 267,640 traffic light status records: 237,167 red and 30,473 green.

All 197 signal connectors exist in the Singapore map, and 86 approaches have a shared stop line.

## Fix A on Singapore development

The calibration is the same one fitted on Boston training drives. Nothing was refitted for Singapore.

| Outcome | Clips | Current | Calibrated | Difference (95% interval) | Drives lower / higher |
|---|---:|---:|---:|---:|---:|
| Mean error, all clips (m) | 8,075 | 1.861 | 1.615 | −0.246 (−0.257 to −0.236) | 100 / 0 |
| Final error, all clips (m) | 8,075 | 5.688 | 4.787 | −0.901 (−0.942 to −0.862) | 100 / 0 |
| Mean error, moving clips (m) | 6,343 | 2.160 | 1.847 | −0.313 (−0.325 to −0.302) | 100 / 0 |
| Mean error, initial pose on map (m) | 7,981 | 1.856 | 1.610 | −0.246 (−0.257 to −0.235) | 100 / 0 |
| 2 m crossing, rolling starts | 117 | 57.3% | 57.3% | 0 (−0.85 to +0.82 pp) | 1 / 1 |
| 2 m crossing, near-rest starts | 324 | 12.0% | 12.0% | 0 | 0 / 0 |
| False departure, holds | 1,200 | 1.81% | 1.81% | 0 | 0 / 0 |
| Box overlap | 8,075 | 3.77% | 3.32% | −0.45 pp (−0.61 to −0.30) | 64 / 16 |
| Map departure | 8,075 | 7.18% | 7.53% | +0.36 pp (+0.16 to +0.55) | 29 / 53 |

Mean error and map departure per seed:

| Seed | Mean error, current (m) | Mean error, calibrated (m) | Difference (95% interval) | Map departure change |
|---|---:|---:|---:|---:|
| 17 | 2.406 | 1.756 | −0.650 (−0.677 to −0.624) | +0.97 pp (+0.58 to +1.34) |
| 37 | 1.559 | 1.498 | −0.061 (−0.073 to −0.050) | +0.01 pp (−0.29 to +0.29) |
| 73 | 1.619 | 1.591 | −0.027 (−0.034 to −0.021) | +0.09 pp (−0.18 to +0.35) |
| 37 and 73 | 1.589 | 1.545 | −0.044 (−0.053 to −0.036) | +0.05 pp (−0.17 to +0.26) |

**Reading.**
- **The Boston pattern holds in Singapore.** Every drive improves on average over the seeds, and the spread between seeds shrinks from 0.85 m to 0.26 m.
- **Map departure rises, almost entirely in seed 17.** Before calibration seed 17 departed least, at 4.28% against 6.11% and 11.15% for the other seeds, because it planned too short. Planning the full distance brings it to 5.25%, still the lowest of the three. The lateral term was fitted in Boston, where traffic keeps right, and may also contribute in left-hand Singapore. The plan fixed the form, so it is not tuned here.

**Status against the selection rule.** Fix A qualifies for confirmation:
- the primary outcome falls;
- false departure is unchanged;
- overlap falls;
- map departure rises by 0.36 pp, within the +0.5 pp guardrail.

Map departure is the guardrail most at risk on the holdout, because the upper end of its development interval reaches +0.55 pp.

## Fix B1 on Boston training drives

There are 883 stopped situations without a lead vehicle, taken from 119 of the 120 training drives: 162 starts and 721 holds. `results/round65_cue.json` has the full record.

| Model | Cross-validated AUC | 95% drive interval |
|---|---:|---:|
| 14 gate inputs | 0.698 | 0.640 to 0.752 |
| 14 gate inputs plus candidate cues | 0.710 | 0.657 to 0.766 |

The verdict is **feasible**: 0.710 is above the 0.70 stop threshold, so B2 runs as planned. Three points weaken this:
- **The margin is narrow.** 0.710 sits just above 0.70.
- **The cues add little.** Almost all of the score comes from the existing gate inputs; the candidate cues add 0.012.
- **Signal color carries no contrast.** Of the 706 situations on a mapped signal approach, 697 were red at t = 0, none were green and none had a recent change. A vehicle first in line typically sees red until it moves, and five half-second frames of history rarely catch the change.

The stop rule tested the combined model, not the increase from the cues. That was a weakness of the plan, and it is recorded here rather than changed. B2 is expected to change little; the development comparison decides.

## Still to run

**Fix B2.** `python -m experiments.round65_signal fit MAP` fits the second gate on the B1 situations. Then run `dev BOSTON_MAP SEED` and `sgdev SINGAPORE_MAP SEED` for each seed, followed by `report boston` and `report singapore`.

The baseline is the current fixed switch replays from fix A. A closed second gate reproduces those replays exactly.
