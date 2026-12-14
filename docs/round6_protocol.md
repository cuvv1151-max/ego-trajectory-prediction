# Round 6a protocol: frozen low-speed routing on Boston test drives

This protocol is fixed before any round 6 replay is run. `python -m experiments.round6 lock` records its hash together with fingerprints of the replay code, models, test data, student results and environment. Replays refuse to start if any of them changes afterwards. Round 6b (Singapore) follows the separate [Singapore protocol](singapore.md).

## Question

Does the [fixed 0.1 m/s switch](history59.md) keep its development advantage over the hard-negative expert on drives that played no part in selecting it?

## Data

The data are the 50 Boston test drives in `test0` and `test1` of the [multi-city partition](multicity.md): 3,146 initial episodes, disjoint by drive, scene and token from training and development.

**This is the second use of these drives.** The multi-city round scored the student and the Frenet interaction branch on them. No round 5 model, gate, threshold or variant was fitted or selected on them. Every round 5 choice used the 30 development drives.

## Systems

All systems are frozen. Each runs with seeds 17, 37 and 73.

| System | Role | Definition |
|---|---|---|
| Fixed switch | Candidate | Hard-negative expert below 0.1 m/s, weighted expert at or above 0.1 m/s, only while the round 5.5 lead gate is open |
| Hard negatives | Primary comparator | Round 5.8 expert at every speed |
| Weighted | Secondary comparator | Round 5.7 expert at every speed |
| Distilled student | System reference | Per-episode results from the existing multi-city evaluation files. The student is not rerun |

The smooth blend and the learned router are not tested, because development data already rejected them.

## Replay

The replay matches round 5.9: six-second nonreactive replay, replanning every 0.5 s, the same map rings and metric code.

Every clip is replayed for every system. The development shortcut, which replays only clips whose gate ever opened, is not used. This removes the batch-composition effect found in the [round 5.9 audit](history59.md).

Each part and seed is run once. Existing output files are never overwritten.

## Cohorts

The cohorts are defined as in round 5:
- **Start:** initial speed below 0.5 m/s and logged peak displacement of at least 2 m.
- **Hold:** initial speed below 0.5 m/s and peak displacement of at most 0.5 m.
- **Near rest:** starts below 0.1 m/s.
- **Slow roll:** starts from 0.1 to below 0.5 m/s.

## Decision rule

All contrasts are fixed switch minus hard negatives. They use per-clip means over the three seeds and a 95% percentile interval from 5,000 paired drive resamples (generator seed 20261212).

| Criterion | Outcome | Passes if |
|---|---|---|
| P1 | Slow-roll 2 m crossing | Lower interval bound > 0 |
| P2 | Hold false departure (2 m crossing on holds) | Upper interval bound ≤ +1.5 percentage points |
| G1 | Overlap rate, all clips | Point estimate ≤ +0.5 percentage points |
| G2 | Off-map rate, all clips | Point estimate ≤ +0.5 percentage points |

The verdict follows from these criteria:
- **Confirmed** if all four pass.
- **Not confirmed** if P1 fails and P2, G1 and G2 pass.
- **Rejected** if P2, G1 or G2 fails.

Both primary criteria must pass, so no multiplicity correction is applied.

For reference, the development contrasts were:
- Slow-roll crossing: +17.46 points (+4.17 to +31.88).
- False departure: +0.56 points (0.00 to +1.30).
- Overlap: −0.04 points.
- Off-map: 0.00 points.

**Power is limited.** Development had 21 slow rolls among 1,683 clips. At that rate the test set holds roughly 40, so P1 may fail for lack of data. A failed P1 means the gain is not confirmed. It is not evidence of harm.

## Secondary outcomes

These outcomes are reported without a decision:
- **Contrasts:** near-rest and all-start crossing, replay mean and final error, and the fixed switch against the weighted expert.
- **Student reference:** all three experts compared with the student on replay error, overlap, off-map and crossing.
- **Drive counts:** lower, tied (|mean difference| ≤ 1e-6) and higher counts per drive, replacing the tie-sensitive negative-drive count.

## Environment

The environment is the one that reproduced the round 5.9 arrays exactly:
- Python 3.13.5
- PyTorch 2.15.0+cpu with MKL and two threads
- NumPy 2.5.4
- SciPy 1.18.1
- Matplotlib 3.11.2
- PyYAML 6.0.3

The lock records these versions, and replays refuse to start under a different environment. `python -m experiments.round6 status` shows whether the lock still matches and how many replays are saved.

## Commitments

Nothing in this protocol, the models, the gate or the analysis changes after the lock. Results are reported in full, including an unfavourable verdict. Any further analysis is labelled exploratory.

## Commands

Run from the repository root with the locked interpreter. On Windows CMD, use `%BOS%` in place of `"$BOS"`.

~~~bash
python -m experiments.round6 lock
git add results/round6_lock.json && git commit -m "Lock round 6a protocol" && git push
for part in test0 test1
do
    for seed in 17 37 73
    do
        python -m experiments.round6 eval "$BOS" "$part" "$seed"
    done
done
python -m experiments.round6_report
cp artifacts/joint/round6_{scores,pairs,decision}.csv results/
~~~

Push the lock before the first replay. The commit timestamp then shows that the protocol preceded the results.
