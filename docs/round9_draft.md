# Round 9 draft: a generative planner against the confirmed system, in Las Vegas

[v2 plan](v2_plan.md) · [Round 8 plan](round8_plan.md) · [Experiment guide](experiments.md)

**Status. Draft, not registered.** Nothing on this page binds. The registered version will be `docs/round9_plan.md`, merged into main before any Las Vegas log is opened. Items marked *open* must be settled in that version. No Las Vegas log has been downloaded. Only the Las Vegas map is on disk.

## Systems

| Name | Planner | Executor |
|---|---|---|
| R0 | Calibrated fixed switch from [round 6.5](round65.md), the same model files and hashes as the round 8 lock | Pursuit tracker |
| R1 | Same as R0 | Hold-rule MPC H2, the same configuration as round 8 |
| S | Distilled student, as in round 8 | Pursuit tracker |
| G | Generative planner selected in v2 development and recorded in `results/round9_selection.json` | *Open:* pursuit or H2, chosen in development |
| P | PDM-Closed baseline from v2 | Pursuit tracker |

All systems use the v2 runner (`src/simulation/runner_v2.py`). For R0, R1 and S the runner must match `run_with` exactly; a test shows this before the lock. Replay definitions, seeds 17, 37 and 73, metric definitions and cohorts are those of [round 7](round7_plan.md).

## Data roles

| Data | Drives | Role |
|---|---:|---|
| v2 training pool, Boston and Pittsburgh | — | Training and hard-sample mining only |
| Boston development | 30 | Selection of G |
| Singapore development | 100 | Selection of G |
| Las Vegas integration | *open, about 10* | Reader and map checks before the lock. No replay metric is computed on them, and they are excluded from every comparison. |
| Las Vegas test | *open, about 100* | **Sealed** until the round 9 lock |
| Every earlier test and holdout drive | — | Not used |

**Split procedure (draft).**
1. List the log names in the Las Vegas archive without opening any log.
2. Sort the names and hash the list.
3. Rank drives by the SHA-256 of a registered salt plus the log name.
4. The first ranks go to the integration set and the next ranks to the test set.

The archive's file name and hash, the list hash and the salt go into the registered plan. *Open:* the set sizes, fixed after counting names.

## Comparisons (draft)

Each comparison runs once on the sealed Las Vegas test drives:
- every clip, all three seeds;
- per-clip seed means;
- 5,000 paired drive resamples.

| Comparison | Question | Primary outcome | Passes if |
|---|---|---|---|
| C1: R1 against R0 | Does the round 8 overlap gain replicate in a fourth city? | Box overlap rate, all clips | Upper 95% bound < 0 |
| C2: G against R1 | Does a generative planner beat the confirmed system? | Replay mean error, all clips | Upper 95% bound < 0 |
| C3: P against R1 | How does a literature rule baseline compare? | *Open:* confirmatory with C2's criteria, or descriptive only | — |

C1 guardrails are the round 8 C1 guardrails, unchanged:
- G1, false departure on holds: upper bound ≤ +1.5 pp.
- G2, map departure: estimate ≤ +0.5 pp.
- G3, mean error: estimate ≤ +0.05 m.
- G4, 2 m crossing on near-rest starts: estimate ≥ −2 pp.

C2 guardrails, proposed:
- Box overlap: estimate ≤ +0.5 pp.
- Map departure: estimate ≤ +0.5 pp.
- False departure on holds: upper bound ≤ +1.5 pp.
- First contact with a vehicle ahead: estimate ≤ +0.5 pp.

*Open:* the final C2 thresholds, and whether the first-contact guardrail is kept.

**Verdicts.** As in round 8:
- **Inconclusive** if the primary group has fewer than two drives.
- **Rejected** if any guardrail fails.
- **Confirmed** if the primary outcome and all guardrails pass.
- **Not confirmed** if only the primary outcome fails.

The comparisons answer different questions and are decided separately, without a multiplicity correction. *Open:* whether C2 is tested only if C1 is confirmed.

**Descriptive, without a verdict.**
- Every metric for every system, by cohort.
- Planning time per tick on two CPU threads, with p50 and p95.
- Model size and number of sampling steps.
- Results by nuPlan scenario type, if v2 extracts scenario tags.
- Per-seed results.

## Order of work (draft)

1. Finish v2 development. Record G's selection with the rule written in `docs/v2_dev.md`.
2. Merge `docs/round9_plan.md`. Download the Las Vegas archive and record its hash and the log-name list, without opening any log.
3. Ingest the integration drives and run the reader and map checks only. A reader fix found here happens before the lock.
4. Lock the plan, selection, split record, every model file, calibrations, MPC configuration, Las Vegas map, code closure and runtime. Push the lock.
5. Ingest the test drives. Ingestion refuses without the public lock. Push the ingestion summary.
6. Replay every system once and report every result. Recompute the results independently from the raw replay outputs, and add round 9 to `experiments/verify_locks.py`.

## Commitments (draft)

- **What stays fixed:** after the merge of `docs/round9_plan.md`, the systems, selection record, data roles and criteria change only by a numbered amendment pushed before the data it concerns is read.
- **Development:** v2 development may use the training pool and both development sets as often as needed. It may not open any Las Vegas log except the integration drives, and only for reader and map checks.
