# Round 6b: fixed switch on Singapore drives

**Verdict: confirmed.** On 50 Singapore drives that played no part in training or selection, the [fixed 0.1 m/s switch](history59.md) crossed far more slow-roll starts than the hard-negative expert. The added false departures stayed within the margin, and overlap and map departure were essentially unchanged. The gain matched the development estimate, rather than shrinking as it did on the [Boston test drives](round6a.md).

As in round 6a, this answers only the pre-registered question: switch versus hard negatives. The distilled student remains the primary system. It crosses many more starts and has lower replay error when averaged over seeds, but it also departs falsely on 16.84% of Singapore holds.

[Protocol and Amendment 1](singapore.md) | [Lock](../results/singapore_lock.json) | [Ingestion summary](../results/singapore_ingest.json) | [Decision](../results/singapore_decision.csv) | [Scores](../results/singapore_scores.csv) | [Paired contrasts](../results/singapore_pairs.csv)

## Pre-registered outcome

All contrasts are fixed switch minus hard negatives. Each uses per-clip means over seeds 17, 37 and 73 and a 95% interval from 5,000 paired drive resamples. The rule is [Amendment 1](singapore.md#amendment-1-decision-rule), fixed before any Singapore Train log was opened.

| Criterion | Outcome | Rule | Estimate (95% interval) | Result |
|---|---|---|---|---|
| P1 | Slow-roll 2 m crossing | Lower bound > 0 | +18.45 points (+10.91 to +27.01) | Pass |
| P2 | Hold false departure | Upper bound ≤ +1.5 points | +0.73 points (+0.30 to +1.21) | Pass |
| G1 | Overlap, all clips | Estimate ≤ +0.5 points | 0.00 points | Pass |
| G2 | Off-map, all clips | Estimate ≤ +0.5 points | +0.02 points | Pass |
| Minimum | Contributing drives | At least 2 per primary group | 33 slow-roll, 50 hold | Pass |

The switch added 13 false departures across 1,782 hold runs and removed none. It gained 31 slow-roll crossings across 168 runs and lost none.

## Data

| Stage | Count |
|---|---:|
| Singapore Train drives in the archive, after excluding prior use | 340 |
| Selected by hash before any trajectory was read | 50 |
| Kept in reserve and untouched | 290 |
| Databases ingested | 344 |
| Scenes | 4,183 |
| Scenes without an eligible window under the Boston sampling rule | 280 |
| Initial clips | 3,903 |
| Clips whose initial pose matched a mapped lane | 3,848 (98.6%) |

The three Singapore drives that appeared in nuPlan Mini were excluded by the freeze. The 50 selected drives share no drive, scene or anchor token with any earlier partition. Unmatched clips were kept, as the protocol requires.

The 3,903 clips divide into these cohorts:
- **Starts:** 205 across 49 drives, of which 149 start from near rest (46 drives) and 56 are slow rolls (33 drives).
- **Holds:** 594 across 50 drives.
- **Other:** 50 creeps and 3,054 moving clips.

Ego frames, tracks and map directions are used as recorded, with no mirroring for left-hand traffic.

## Results

Errors are in metres. The 3 s ADE is the open-loop error of the first plan.

| System | Replay mean | Endpoint | 3 s ADE | Start | Near rest | Slow roll | False departure | Overlap | Off-map |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard negatives | 1.8793 | 5.7327 | 0.5378 | 21.63% | 11.41% | 48.81% | 1.18% | 3.75% | 7.52% |
| Weighted | 1.8823 | 5.7389 | 0.5386 | 29.43% | 13.65% | 71.43% | 2.47% | 3.72% | 7.54% |
| Fixed switch | 1.8791 | 5.7293 | 0.5378 | 26.83% | 11.63% | 67.26% | 1.91% | 3.75% | 7.53% |
| Distilled student | 1.7739 | 5.3831 | 0.5171 | 46.34% | 37.36% | 70.24% | 16.84% | 2.90% | 11.84% |

**Fixed switch against hard negatives.**
- **Slow rolls:** 14 drives improved, 19 were unchanged and none got worse. Slow-roll mean error fell by 24.88 cm (−43.97 to −8.72).
- **Other starts:** near-rest crossing rose by 0.22 points (0.00 to +0.69), with one run gained. All-start crossing rose by 5.20 points (+3.04 to +7.54).
- **Holds:** mean error rose by 18.57 mm (+8.06 to +30.23).
- **Overall:** replay error changed by −0.22 mm (−3.22 to +2.58), and 3 s ADE by −0.06 mm (−0.51 to +0.40).

**Across the three data sets.** All rows are the fixed switch minus hard negatives, in percentage points with 95% intervals.

| Data | Slow-roll crossing | False departure |
|---|---|---|
| Development (30 Boston drives) | +17.46 (+4.17 to +31.88) | +0.56 (0.00 to +1.30) |
| Boston test (50 drives) | +6.35 (+1.52 to +12.50) | +0.36 (+0.05 to +0.76) |
| Singapore (50 drives) | +18.45 (+10.91 to +27.01) | +0.73 (+0.30 to +1.21) |

The direction held everywhere, and the false-departure cost was always small and positive. The size of the slow-roll gain varied by data set. On the Boston test it was about a third of the development gain. In Singapore it was about the same as on development.

**Fixed switch against weighted (secondary).** The same pattern as in Boston appeared:
- **Holds:** the switch removed 10 of the weighted expert's false departures (−0.56 points, −1.07 to −0.17).
- **Starts:** it lost 16 start crossings (−2.60 points, −4.55 to −1.10): 7 slow rolls and 9 from near rest.

The three experts again fall on one line:

| Expert | False departure | Start crossing |
|---|---:|---:|
| Hard negatives | 1.18% | 21.63% |
| Fixed switch | 1.91% | 26.83% |
| Weighted | 2.47% | 29.43% |

**Distilled student (descriptive).**
- **Where the switch is worse:**
  - Replay error is 105.17 mm higher (+60.72 to +152.41).
  - The endpoint is 346.20 mm further off (+200.61 to +501.12).
  - Overlap is 0.85 points higher (+0.32 to +1.41).
  - All-start crossing is 19.51 points lower (−24.15 to −15.00), mostly near rest: −25.73 points (−30.67 to −20.97).
- **Where the switch is better:**
  - False departures are 14.93 points lower (−17.04 to −12.92).
  - Off-map is 4.30 points lower (−5.51 to −3.07).
- **Where they are level:** slow-roll crossing differs by −2.98 points (−13.10 to +8.33).

Compared with the Boston test, the replay-error and overlap gaps to the student are much smaller here, and the student departs falsely more often (16.84% against 10.73%).

**Seed dependence.** Seed 17 is an outlier for the round 5 family on both test sets:

| Data | Seed 17 | Seed 37 | Seed 73 | Student (all seeds) |
|---|---:|---:|---:|---:|
| Singapore | 2.39 m | 1.60 m | 1.65 m | 1.74 to 1.83 m |
| Boston test | 2.32 m | 1.85 m | 1.78 m | — |

Seeds 37 and 73 have lower replay error than the student in Singapore. Seed 17 alone makes the seed-averaged family worse.

The student shows the opposite kind of instability. Its replay error is steady, but its false departures in Singapore vary widely by seed: 26.43%, 4.21% and 19.87%.

Neither observation was pre-registered.

**Near-rest starts transfer poorly for the family.** Its near-rest crossing is 11.41% to 13.65% in Singapore, against 40.35% to 43.42% on the Boston test. The student falls less, from 55.70% to 37.36%. The cause was not examined.

## Verification

**Order of events.** All times are 14 December 2026 (UTC+8). The first three steps happened before any trajectory was read:
- Amendment 1 reached GitHub at 16:34:18, on branch `round6-report`.
- The ingestion and evaluation code reached GitHub at 17:17:41, on branch `round6b`.
- The selection was written at 17:19:17. It reads only file names.

The remaining steps followed in order:
- The test cache was written at 17:21:27, and its summary was pushed as f25a887 at 17:21:32.
- The evaluation lock was written at 17:21:51 and pushed as 6e2e30e at 17:21:54.
- The first replay was saved at 17:22:12 and the last at 17:24:42.

All 12 outputs carry lock stamp `e209867b…37b9c0`.

**Lock contents.** Every fingerprint was checked against commit f25a887:
- All 81 code fingerprints and the five protocol texts match.
- The map hash equals the one recorded in the original freeze.
- The selection was made under that freeze, and its hash matches the ingestion summary. The cache hash matches both the summary and the lock.
- Amendment 1 pins the freeze hash.

The recorded environment is Python 3.13.5, PyTorch 2.15.0+cpu (MKL, two threads), NumPy 2.5.4 and SciPy 1.18.1.

**Change after the run.** Commit d5ecb07 replaced the status line at the top of `docs/singapore.md`. Nothing else in the locked texts, code or data changed. As a result, `python -m experiments.singapore_eval status` now reports that one text as changed. The protocol used for the run is the version at 6e2e30e, and `git diff 6e2e30e d5ecb07 -- docs/singapore.md` shows the single changed line. Rerunning `singapore_freeze --archive` reproduces the same selection, and ingestion refuses a second run, both by design.

**Disjointness.** Checked again from the cache and the exclusion list: there is no overlap in drives, scenes or anchor tokens.

**Reproduction.** A separate Linux environment with the same package versions rebuilt the tables from the 12 replay files and the cache. The decision table and every closed-loop value were byte-identical. 34 cells of the secondary 3 s ADE differed in the last floating-point digit, by at most 2.2e-16. The report computes that metric on each platform, and the Windows and Linux maths libraries round it differently.

**Independent re-derivation.** Separate code recomputed the primary outcomes from the raw arrays. It used its own cohort masks and a 20,000-draw bootstrap with another generator stream. Point estimates and event counts matched exactly. The intervals were +10.92 to +26.67 points for slow rolls and +0.29 to +1.21 points for false departures.

**Smoke test.** Before the test run, the ingestion, replay and report code ran end to end on three Singapore Mini logs, which are excluded from the test, with the real map and the seed 17 models.

## Limitations

- **Not fully new data.** This is a custom holdout within nuPlan Train. Singapore Mini logs and upstream nuScenes data from the same city were used earlier. It is not an official nuPlan benchmark.
- **Amended rule.** The decision rule was amended after the Boston test result and before any Singapore data was read. The original rule, which required fewer false departures, would have reported mixed evidence.
- **Correlated seeds.** The three seeds replay the same clips, so they are not independent evidence. Seed effects are large for both system families.
- **Replay setting.** Replay is nonreactive, and overlap and off-map are proxies. Left-hand traffic was not modelled.

## Reproduce

Follow the commands in [Run round 6b](singapore.md#run-round-6b).
