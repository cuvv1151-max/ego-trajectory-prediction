# Round 6 exploratory analysis: seed 17 and near-rest starts

**Status: exploratory.** This analysis reads the frozen outputs of [round 6a](round6a.md) and [round 6b](round6b.md). Nothing was refitted, tuned or rerun. It explains two observations that neither protocol had pre-registered. The findings are hypotheses: any fix must be developed on development data and confirmed on drives that this analysis has not touched. The round 6a and 6b verdicts are unaffected, because both observations lie outside the low-speed routing that those rounds tested.

All numbers come from `python -m experiments.round6_analysis`.

## Summary

1. **Seed 17's base model plans too slowly.** Its fusion model plans 3 to 5% less distance than was driven, and drifts about 0.2 m sideways. Closed-loop replay compounds this into 0.5 to 1.0 m more error on moving clips. The pattern was already present on development.
2. **The start gate needs a lead vehicle.** Without one, it rarely opens in either city. Singapore near-rest starts mostly have no lead vehicle (85%, against 48% on the Boston test). The Singapore failure therefore exposes a weakness that Boston already had.
3. **Seed 73 often leaves the map in Singapore.** Its off-map rate reaches 12% there, against 4% to 6% for the other seeds. This remains unexplained.

## 1. Seed 17 plans too slowly

The round 5 family shares one base trajectory model per seed. That model drives every clip unless the start gate opens. The hard-negative expert shows the base model most directly.

| Data | Seed 17 | Seed 37 | Seed 73 |
|---|---:|---:|---:|
| Development, replay mean | 2.343 m | 1.928 m | 1.854 m |
| Development, open-loop ADE | 0.611 m | 0.574 m | 0.574 m |
| Boston test, replay mean | 2.320 m | 1.845 m | 1.778 m |
| Singapore, replay mean | 2.396 m | 1.596 m | 1.646 m |

Development rows are the round 5.0 fusion model. Test rows are the hard-negative expert.

**The problem shows mainly in closed loop.** On development, seed 17 was 6% worse in open-loop ADE but 23% worse in replay. Its endpoint error was 7.3 m against about 5.5 m.

**It is a broad shift, not a tail.** On moving clips (initial speed at least 0.5 m/s), seed 17 was worse than the mean of the other two seeds by:

| Data | Mean excess | Median excess | Clips worse | Drives worse | Share from worst 5% of clips |
|---|---:|---:|---:|---:|---:|
| Boston test | 0.70 m | 0.78 m | 65% | 49 of 50 | 30% |
| Singapore | 0.99 m | 1.07 m | 71% | 50 of 50 | 21% |

The excess grows with speed. On the Boston test it was 0.35 m from 0.5 to 3 m/s and 1.04 m above 8 m/s.

**The first plan shows a systematic bias.** These are moving clips at 3 s:

| Data | Seed | Planned / driven distance | Longitudinal bias | Lateral bias |
|---|---|---:|---:|---:|
| Boston test | 17 | 0.966 | −0.69 m | −0.19 m |
| Boston test | 37 | 1.016 | +0.32 m | −0.03 m |
| Boston test | 73 | 1.009 | +0.19 m | −0.01 m |
| Singapore | 17 | 0.946 | −0.90 m | −0.22 m |
| Singapore | 37 | 1.006 | +0.11 m | +0.01 m |
| Singapore | 73 | 1.000 | 0.00 m | +0.03 m |

Seed 17 under-plans distance in both cities, so every replan asks for slightly too little speed. Replanning every 0.5 s lets the shortfall accumulate, which explains why the excess grows with speed. The student's first plan in Singapore is unbiased: its distance ratio is 0.999.

**What this means.** The seed spread reflects one biased training run rather than random variation. The seed-averaged gap to the student is inflated by seed 17: in Singapore, seeds 37 and 73 have lower replay error than the student. An MPC controller would not fix a biased plan.

## 2. Near-rest starts need a lead vehicle

The start gate is a logistic model of 14 features. Its threshold is the 98th percentile of training-hold scores. Without the gate, the family keeps its base plan. Near-rest starts whose gate never opened did not cross 2 m once, in either test set.

**When the gate opens, both cities behave alike.** Pooled over seeds, 72% of opened Boston near-rest starts crossed 2 m, against 68% in Singapore. Logged departures were similar too, with a median of 2.8 s in both cities. What differs is how often the gate opens.

| Data | Near-rest start | Clips | Gate ever open | Switch crossing | Student crossing |
|---|---|---:|---:|---:|---:|
| Boston test | With lead vehicle | 79 | 87% | 71% | 76% |
| Boston test | No lead vehicle | 73 | 23% | 8% | 33% |
| Singapore | With lead vehicle | 22 | 59% | 46% | 71% |
| Singapore | No lead vehicle | 127 | 10% | 6% | 32% |

The gate works mainly when a vehicle ahead is present and starts to move. Without one, it seldom opens in either city, and the switch rarely crosses. The student does better on starts without a lead vehicle, at about a third in both cities.

**Which inputs moved.** The largest drop in the gate logit came from the lead-moving feature (−0.24), followed by the acceleration term (−0.14).

**Traffic around the ego vehicle.**

| Data | Lead vehicle on moving clips | Lead vehicle on near-rest starts | Vehicles within 40 m |
|---|---:|---:|---:|
| Boston test | 25% | 52% | 12.0 to 12.4 |
| Singapore | 8% | 15% | 2.3 to 3.7 |

In every cohort, Singapore clips have a fifth to a third of the annotated vehicles of Boston clips. A lead vehicle is defined symmetrically: the nearest vehicle within 40 m ahead and 2 m to either side. Left-hand traffic therefore does not explain the shift. Whether it reflects lighter traffic around one-north or sparser annotation was not determined.

**What this means.** The near-rest failure in Singapore mostly reflects a different mix of starts, not a broken gate. Starts without a lead vehicle need another cue, such as signal state, stop lines or how long the vehicle has been stopped. The [signal pipeline](signals.md) already extracts traffic-light states and stop regions.

## 3. Seed 73 leaves the map in Singapore

Seed 73 left the map on 467 Singapore clips, against 175 for seed 17 and 238 for seed 37. 225 clips left the map only under seed 73:
- **Spread:** all were moving, across 49 of 50 drives, with no single drive dominating.
- **Starting position:** only 3 of them started off the map.
- **Boston:** the seed did not stand out on the Boston test (4.61%).

Its first plans are unbiased, so the cause is not the bias found for seed 17. It was not investigated further.

## Proposed next steps

These must be pre-registered before any new data is read.

**A. Seed 17 bias.** Measure each seed's longitudinal bias on the training and development drives only. Then compare two remedies on the 30 development drives: a scalar distance correction fitted on training drives, and dropping or retraining the biased seed with a rule chosen on development. Report results with and without seed 17.

**B. Starts without a lead vehicle.** Develop a gate cue that does not depend on a lead vehicle, such as signal state, stop-line distance and stopped time. Use the Boston development drives and a new Singapore development split.

**C. Singapore reserve.** 290 Singapore Train drives are still untouched. Before reading any of them, sort them by the existing hash:
- The first 100 become Singapore development.
- The next 50 become a new sealed holdout.
- The remaining 140 stay untouched.

A and B would be confirmed once, on the new holdout and on unused Boston logs if available.

**Effect on round 7.** An MPC tracking controller acts after the plan and after the gate. It would not change seed 17's biased plans or a closed gate. Round 7 can proceed independently, but these two issues will remain in its results unless addressed first.

## Reproduce

Run from the repository root after rounds 6a and 6b.

~~~bash
python -m experiments.round6_analysis
~~~
