# Round 6a: fixed switch on the Boston test drives

**Verdict: confirmed.** On the 50 Boston test drives, the [fixed 0.1 m/s switch](history59.md) crossed more slow-roll starts than the hard-negative expert. The added false departures stayed within the pre-registered margin, and overlap and map departure did not change. The effect was about a third of the development estimate.

This answers only the pre-registered question: switch versus hard negatives. Every expert in the round 5 family remains well behind the distilled student on replay error and overlap, and crosses fewer starts. In exchange it departs falsely far less often. Keep the distilled student as the primary system.

[Protocol](round6_protocol.md) | [Lock](../results/round6_lock.json) | [Decision](../results/round6_decision.csv) | [Scores](../results/round6_scores.csv) | [Paired contrasts](../results/round6_pairs.csv)

## Pre-registered outcome

All contrasts are fixed switch minus hard negatives. Each uses per-clip means over seeds 17, 37 and 73 and a 95% interval from 5,000 paired drive resamples.

| Criterion | Outcome | Rule | Estimate (95% interval) | Result |
|---|---|---|---|---|
| P1 | Slow-roll 2 m crossing | Lower bound > 0 | +6.35 points (+1.52 to +12.50) | Pass |
| P2 | Hold false departure | Upper bound ≤ +1.5 points | +0.36 points (+0.05 to +0.76) | Pass |
| G1 | Overlap, all clips | Estimate ≤ +0.5 points | 0.00 points | Pass |
| G2 | Off-map, all clips | Estimate ≤ +0.5 points | 0.00 points | Pass |

The P2 interval excludes zero, so the switch does add false departures: 7 of 1,947 hold runs, with none removed. That cost lies inside the margin the protocol allowed.

## Boston test replay

The test set holds 3,146 initial clips from 50 drives: 1,605 in `test0` and 1,541 in `test1`. There are 194 starts: 152 from near rest below 0.1 m/s and 42 slow rolls from 0.1 to below 0.5 m/s. There are 649 holds. Errors are in metres.

| System | Replay mean | Endpoint | Start | Near rest | Slow roll | False departure | Overlap | Off-map |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard negatives | 1.9809 | 5.8426 | 46.39% | 40.35% | 68.25% | 1.23% | 10.52% | 4.53% |
| Weighted | 1.9788 | 5.8380 | 50.52% | 43.42% | 76.19% | 1.75% | 10.51% | 4.55% |
| Fixed switch | 1.9827 | 5.8476 | 48.11% | 40.79% | 74.60% | 1.59% | 10.52% | 4.53% |
| Distilled student | 1.6943 | 4.8519 | 62.03% | 55.70% | 84.92% | 10.73% | 6.18% | 5.30% |

**Fixed switch against hard negatives.**
- **Slow rolls:** 8 more crossings across 126 runs (42 clips, three seeds), none lost. Four drives improved, 23 were unchanged and none got worse. Slow-roll mean error fell by 16.65 cm (−35.30 to −0.52).
- **Other starts:** near-rest crossing rose by 0.44 points (0.00 to +1.10), with two runs gained. All-start crossing rose by 1.72 points (+0.49 to +3.23).
- **Holds:** mean error rose by 13.40 mm (+3.73 to +25.26).
- **Overall:** replay error changed by +1.76 mm (−2.00 to +5.68).

**Smaller than on development.** On the 30 development drives, the slow-roll gain was 17.46 points, with 12 runs gained and one lost of 63. On test it was 6.35 points. The false-departure cost was 0.56 points on development and 0.36 on test. Six rounds of selection on the development drives make some shrinkage expected. With only 42 slow rolls, the test interval is still wide.

**Fixed switch against weighted (secondary, not pre-registered).**
- **Holds:** the switch removed only 3 of the weighted expert's 34 false departures (−0.15 points, −0.33 to 0.00).
- **Starts:** it lost 15 near-rest crossings and 2 slow-roll crossings, while gaining 3 near-rest crossings. That is −2.63 points near rest (−5.16 to −0.40) and −2.41 points over all starts (−4.34 to −0.53).

On development, the switch removed 6 of 24 false departures with no significant loss of starts.

On test, the three experts fall on one trade-off line:

| Expert | False departure | Start crossing |
|---|---:|---:|
| Hard negatives | 1.23% | 46.39% |
| Fixed switch | 1.59% | 48.11% |
| Weighted | 1.75% | 50.52% |

The switch sits between the other two and does not dominate either. This does not change the verdict. It does weaken the case that the switch is the best point on that line.

**Distilled student (descriptive).**
- **Where the switch is worse:**
  - Replay error is 288.40 mm higher (+241.35 to +335.24).
  - Overlap is 4.34 points higher (+3.40 to +5.29).
  - Start crossing is 13.92 points lower (−18.68 to −8.84).
- **Where the switch is better:**
  - False departures are 9.14 points lower (−11.19 to −7.20).
  - Off-map is 0.76 points lower (−1.48 to −0.07).
- **Student seed spread:** the student's false departures vary strongly by seed: 17.87%, 4.47% and 9.86%.

The gap matches development. The round 5 family improved low-speed decisions within the family, but did not close the overall gap to the student. The student values come from the [multi-city evaluation](multicity.md) of the same episodes, with the same metric code. The lock fingerprints those files.

## Verification

**Order of events.** The lock was written at 16:05:06 on 14 December 2026 (UTC+8) and committed as 4bca732 at 16:05:07. GitHub's activity log shows it pushed at 16:05:16. The first replay was saved at 16:05:50 and the last at 16:12:32. All 18 outputs carry lock stamp `424efc4f…29b5db`, and each part and seed was replayed once.

**Lock contents.** Every fingerprint was checked against commit 8f95f8b:
- The protocol hash matches `docs/round6_protocol.md`.
- All 77 code fingerprints match.
- The two test caches, six student files and split file match.

The recorded environment is Python 3.13.5, PyTorch 2.15.0+cpu (MKL, two threads), NumPy 2.5.4 and SciPy 1.18.1.

**Reproduction.** A separate Linux environment with the same package versions rebuilt the three tables from the 18 replay files, the test caches and the student files. The CSVs were byte-identical to those produced on the original machine.

**Independent re-derivation.** Separate code recomputed the primary outcomes from the raw arrays. It used its own cohort masks and its own bootstrap, with a different generator stream and 20,000 draws. Point estimates and event counts matched exactly. The intervals were +1.52 to +12.28 points for slow rolls and +0.05 to +0.77 points for false departures.

## Limitations

- **Second use of the test drives.** The multi-city round already scored the student and the Frenet branch on these 50 drives. No round 5 choice used them.
- **Few slow rolls.** There are only 42. The three seeds replay the same clips, so they are not independent evidence.
- **Replay setting.** Replay is nonreactive, overlap and off-map are proxies, and all drives are in Boston.

## Next

Round 6b tests transfer to Singapore under its [own protocol](singapore.md).

The test results place the three experts on one trade-off line between starts and false departures. Rather than tuning another variant on the development drives, choose the operating point explicitly by stating how many missed starts one false departure is worth.

## Reproduce

Run this after round 5.9, from the repository root, with the locked environment and BOS set to the Boston map. On Windows CMD, use `%BOS%`.

~~~bash
python -m experiments.round6 lock
python -m experiments.round6 eval-all "$BOS"
python -m experiments.round6_report
cp artifacts/joint/round6_{scores,pairs,decision}.csv results/
~~~

A second run with unchanged inputs reports "Lock unchanged" and skips completed replays. `python -m experiments.round6 status` shows whether the lock still matches.
