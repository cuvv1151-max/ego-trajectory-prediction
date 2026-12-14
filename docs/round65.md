# Round 6.5: seed calibration confirmed on fresh Singapore drives

**Verdict: confirmed.** Calibrating each seed's quadratic base model lowered replay mean error on 50 sealed Singapore drives by 0.248 m. The 95% interval runs from −0.264 to −0.232 m, and every drive improved. All three guardrails held.

The rules were fixed in the [plan](round65_plan.md) before any reserved drive was read. The [development page](round65_dev.md) covers how fix A was chosen and why fix B was not.

## What was tested

| Item | Content |
|---|---|
| Reference | Current fixed switch: round 5 dynamic routing with the hard and weighted start experts |
| Fix A | The same system, with each seed's quadratic base model calibrated on Boston training clips: x′ = a<sub>k</sub>·x, y′ = y + c<sub>k</sub>·v₀ |
| Data | 50 holdout drives, reserve ranks 101 to 150: 339 databases, 4,052 scenes, 3,776 episodes, 3,738 with the initial pose on the map |
| Replays | Every clip, seeds 17, 37 and 73; per-clip seed means and 5,000 paired drive resamples |

## Order of events

| Time (UTC+8) | Commit | Step |
|---|---|---|
| 20:34:19 | 4ac5c7a | Selection record and lock code pushed |
| 20:37:09 | b2dfdd7 | `results/round65_lock.json` pushed. Lock stamp fe135496… covers the plan, selection, split, models, calibrations, map, code and runtime |
| 20:38:11 | 7fcee99 | Holdout ingested; `results/round65_holdout_ingest.json` pushed. The ingestion script refused to run without the public lock |
| 20:39:56 | 6bb1f84 | Six replays and the report pushed |

No code changed between the lock and the report.

## Result

| Criterion | Rule | Value | Result |
|---|---|---:|---|
| P1 mean error, all clips | upper bound < 0 | −0.248 m (−0.264 to −0.232) | pass |
| G1 false departure, holds | upper bound ≤ +1.5 pp | 0 (1.61% in both) | pass |
| G2 box overlap | estimate ≤ +0.5 pp | −0.64 pp (−0.87 to −0.40) | pass |
| G3 map departure | estimate ≤ +0.5 pp | +0.21 pp (−0.05 to +0.45) | pass |

| Outcome | Clips | Current | Calibrated | Difference (95% interval) | Drives lower / higher |
|---|---:|---:|---:|---:|---:|
| Mean error (m) | 3,776 | 1.857 | 1.609 | −0.248 (−0.264 to −0.232) | 50 / 0 |
| Final error (m) | 3,776 | 5.691 | 4.792 | −0.900 (−0.961 to −0.840) | 50 / 0 |
| Mean error, moving clips (m) | 2,938 | 2.170 | 1.852 | −0.318 (−0.336 to −0.301) | 50 / 0 |
| Mean error, initial pose on map (m) | 3,738 | 1.856 | 1.608 | −0.248 (−0.263 to −0.232) | 50 / 0 |
| 2 m crossing, rolling starts | 54 | 65.4% | 65.4% | 0 | 0 / 0 |
| 2 m crossing, near-rest starts | 153 | 13.5% | 13.5% | 0 | 0 / 0 |
| False departure, holds | 599 | 1.61% | 1.61% | 0 | 0 / 0 |
| Box overlap | 3,776 | 4.06% | 3.43% | −0.64 pp (−0.87 to −0.40) | 35 / 7 |
| Map departure | 3,776 | 7.00% | 7.21% | +0.21 pp (−0.05 to +0.45) | 16 / 24 |

Per seed:

| Seed | Mean error, current → calibrated (m) | Difference (95% interval) | Map departure change |
|---|---:|---:|---:|
| 17 | 2.414 → 1.759 | −0.655 (−0.699 to −0.612) | +1.27 pp (+0.82 to +1.74) |
| 37 | 1.564 → 1.503 | −0.061 (−0.080 to −0.041) | −0.37 pp (−0.80 to +0.05) |
| 73 | 1.594 → 1.566 | −0.028 (−0.040 to −0.015) | −0.26 pp (−0.78 to +0.19) |
| 37 and 73 | 1.579 → 1.535 | −0.044 (−0.060 to −0.029) | −0.32 pp (−0.71 to +0.05) |

`results/round65_confirm_scores.csv` and `results/round65_confirm_decision.csv` contain the full tables.

## Reading

- **The development estimate held.** Singapore development gave −0.246 m; the holdout gives −0.248 m. Boston development gave −0.220 m.
- **The seeds now agree.** The spread of mean error across seeds fell from 0.85 m to 0.26 m. Seed 17 carries most of the gain. Seeds 37 and 73 also improve, by 4 to 6 cm: they had slightly overshot the driven distance.
- **The low-speed results are unchanged.** In the 599 holds, the 54 rolling starts and the 153 near-rest starts, every seed reached 2 m exactly as before. The 2 m crossing changed on only 12 clips, all moving. The calibration therefore leaves the round 6 start routing untouched.
- **Map departure is the one cost, and it comes from seed 17.**
  - Seed 17 departs more (+1.27 pp) because it now plans the full distance.
  - The other two seeds depart slightly less.
  - Over the three seeds the change is +0.21 pp, inside the guardrail.

## Independent check

A separate script recomputed the verdict from the six raw replay files, with its own bootstrap code. It confirmed:
- the lock stamp in every file;
- that the holdout cache hash matches the published ingestion summary;
- the primary result, overlap and map departure, to every printed digit;
- that no hold changed its 2 m outcome in any seed.

## Consequences

The calibrated system replaces the uncalibrated one as the round 5 family reference for round 7. Fix B, a second start gate for stops without a lead vehicle, did not reach the holdout. On Singapore development it raised near-rest crossing by 10.3 pp, but its false-departure bound reached +1.59 pp. It remains a candidate for a later round with its own plan. That round would develop on drives not used so far, such as the 140 untouched reserve drives.
