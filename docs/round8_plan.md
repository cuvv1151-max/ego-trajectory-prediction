# Round 8 plan: an MPC that cannot leave a planned stop

**Status.** This plan is pre-registered from the commit that first merges it into main. That merge happens before any of the 70 remaining untouched Singapore drives is read. Later changes are allowed only as numbered amendments at the end of this page, each pushed before the data it concerns is read.

**Background.** Round 7a found that an MPC executor cut box overlap by about two thirds but pulled held vehicles away from stops. The [round 8 pilot](round8_pilot.md) used development data only. It showed that removing positive acceleration offsets while the plan stops (the hold rule) kept 87 to 96% of the overlap reduction and removed the extra false departures. Near-rest starts fell by 3 to 4 pp. This plan tests a repaired executor once, on the last untouched drives. It also settles one descriptive question from round 7.

## Systems

| Name | Planner | Executor |
|---|---|---|
| R0, reference | Calibrated fixed switch from [round 6.5](round65.md) | Pursuit tracker |
| R1 | Same as R0 | The MPC candidate selected in development below |
| S | Distilled student | Pursuit tracker |

Replay definitions, seeds 17, 37 and 73, and all metric definitions are those of [round 7](round7_plan.md).

## The MPC candidates

All candidates use the round 7 MPC:
- the 25 offsets;
- 3 s rollouts;
- the 0.9 discount;
- the tracking, acceleration and jerk terms;
- the registered configuration mpc2: w_c = 100, w_m = 10, m = 0.

Each candidate also applies the hold rule: while the current plan's last waypoint lies less than 1 m from the ego position, candidates with a positive acceleration offset are not allowed. The candidates differ only in how the contact cost treats other vehicles:

| Candidate | Contact cost |
|---|---|
| H0 | As in round 7: each vehicle keeps its heading and the constant velocity from its two latest observations about 0.5 s apart |
| H1 | Constant acceleration along each vehicle's direction of travel, estimated from three observations about 0.5 s apart. The acceleration is clipped to −4 to +3 m/s², and speed never drops below zero. A vehicle observed only twice keeps constant velocity; one observed once stays still |
| H2 | As H0, but a vehicle ahead of the ego rectangle's centre is left out if its velocity along the ego heading is at least the ego speed |

The hold rule, H1 and H2 respond to the pilot. They are fixed here and are not tuned further.

## Data roles

| Data | Drives | Role |
|---|---:|---|
| Boston development | 30 | Candidate selection |
| Singapore development | 100 | Candidate selection |
| Singapore round 8 test | 70 | **Sealed** until the round 8 lock. These are the `remainder` list in the round 7 split, record hash 14ac651d… |
| All earlier test and holdout drives | — | Not used |

No untouched drives will remain in the downloaded archives after this round.

## Development and selection

Each candidate is replayed on every clip of both development sets, with all three seeds. A candidate qualifies if, in both cities:
- box overlap moves down;
- every C1 guardrail below holds.

Among qualifying candidates, the one with the lowest overlap rate, averaged over the two cities, goes forward. If none qualifies, C1 is not run. C3 needs no development.

## Confirmation criteria

Each comparison runs once on the 70 sealed drives:
- every clip, seeds 17, 37 and 73;
- per-clip seed means;
- 5,000 paired drive resamples.

| Comparison | Primary outcome | Passes if |
|---|---|---|
| C1: R1 against R0 | Box overlap rate, all clips | Upper 95% bound < 0 |
| C3: R0 against S | Replay mean error, all clips | Upper 95% bound < 0 |

C1 guardrails:

| Guardrail | Limit |
|---|---|
| G1, false departure on holds | Upper bound ≤ +1.5 pp |
| G2, map departure | Estimate ≤ +0.5 pp |
| G3, mean error | Estimate ≤ +0.05 m |
| G4, 2 m crossing on near-rest starts | Estimate ≥ −2 pp |

C3 guardrails:

| Guardrail | Limit |
|---|---|
| G2, map departure | Estimate ≤ +0.5 pp |
| G3, box overlap | Estimate ≤ +0.5 pp |

**Verdicts.**
- **Inconclusive** if the primary group has fewer than two drives.
- **Rejected** if any guardrail fails.
- **Confirmed** if the primary outcome and all guardrails pass.
- **Not confirmed** if only the primary outcome fails.

C1 and C3 answer different questions and are decided separately, without a multiplicity correction.

**What C3 can and cannot show.** C3 compares replay error and its two safety proxies only, and only in Singapore. Start behaviour differs sharply between R0 and S: S starts from near rest far more often and leaves far more holds. That trade-off is reported, not judged. A confirmed C3 would make R0 the replay reference for Singapore. It would not show that R0 drives better overall.

**Descriptive, without a verdict.**
- near-rest crossing and false departure for every system;
- the side of the first contact;
- progress and jerk RMS;
- per-seed results, and results without seed 17;
- run times.

## Order of work

1. Merge this plan.
2. Implement H1 and H2 with tests, run the development replays, and record the choice with `select`.
3. Lock the plan, selection, split record, models, calibrations, MPC configuration, map, code and runtime, and push the lock.
4. Ingest the 70 test drives; ingestion refuses without the public lock. Push the ingestion summary.
5. Replay R0, R1 if selected, and S once each, and report every result.

## Commitments

- **What stays fixed:** the candidates, the selection rule, the data roles and the confirmation criteria do not change after the merge, except by a numbered amendment.
- **Development data:** development may compare the candidates. It may not touch the test drives.

## Amendments

None.
