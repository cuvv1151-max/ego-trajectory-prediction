# Round 9 | Las Vegas confirmation protocol

This supersedes [the draft](round9_draft.md). Registration takes effect when the plan and selection are published on main in that order. The local prelock binds the decision rules and existing implementation. Only a later public test lock authorizes test ingestion. Record numbered amendments before opening affected data and retain the original records.

## Systems and evidence

Use the six-second non-reactive v2 runner, clip eligibility, metric definitions and cohorts of [round 7](round7_plan.md) and [round 8](round8_plan.md). R0 is the calibrated switch with pursuit. R1 changes only the executor to H2. G is P2d's A3 route diffusion switch with H2, evaluated lazily under P5b and retained by P4. Below 2/3 m/s use R0's planner, otherwise use the medoid of 16 draws with 10 diffusion steps. P is the unmodified P3 PDM-Closed implementation with pursuit. P runs once and its deterministic output is shared across seeds. Omit S because no contrast uses it.

The seed 17 development checks for pursuit and H2 must match the original runner exactly in Boston and Singapore. No retuning, training, calibration, speed changes or candidate selection in Las Vegas. This is an internal nuPlan Train log-replay comparison. Box overlap is a simulation proxy. Verify absence of Las Vegas data from all upstream training and selection manifests before claiming unseen-city transfer.

## Split before reading logs

After publication of the prelock, inventory all parts of the nuPlan Train Las Vegas release. Before opening any database, record archive names, sizes and binary SHA-256 digests. Use only the sorted unique .db basenames from archive directories. Stop on duplicate basenames, missing parts or ambiguous city membership. Hash UTF-8 names sorted lexically, one LF after each. Group by experiments.prepare_boston.parent (strip the extension and terminal underscore-number-underscore-number). Exclude entire previously used parent drives, record exclusions and investigate any overlap before continuing.

Rank unique eligible parents by SHA-256 of UTF-8 "ego-r9-vegas-v1:" followed by the parent string, breaking ties lexically. Assign ranks 1-10 to integration, 11-110 to test, reserve the remainder unopened. Keep all chunks of a parent together. Stop if fewer than 110 eligible parents. Publish results/round9_split.json including all assignments and provenance before extracting integration logs. Never replace a drive because it yields few clips.

Integration permits only schema, timestamps, geometry, route, signal and map checks. No metrics or tuning. Publish reader fixes and checks. The final results/round9_lock.json must include the split, integration checks, map hash, exact runtime, input pipeline, complete code closure, models, configurations, selection, plan and prelock. Verify public ancestry on main before opening test logs, then publish results/round9_test_ingest.json with counts, exclusions and hashes before scoring. Fail closed on broken hashes, missing runs or unmatched clip IDs. Resume identical interrupted runs only. No dropping failed clips.

## Paired inference and fixed order

Average seeds 17, 37 and 73 within each clip first. Use candidate minus reference on identical clips. Use the clip-weighted mean and experiments.evaluate_temporal.paired with 5,000 parent-drive resamples, RNG 20261212 and percentile endpoints 2.5% and 97.5%. Compare unrounded values. Rates use percentage points (pp) below.

| Contrast | Primary upper 95% interval endpoint | Required guardrails |
|---|---|---|
| C1 R1 minus R0 | all-clip overlap < 0 | hold 2 m crossing upper <= +1.5 pp, off-map estimate <= +0.5 pp, mean error estimate <= +0.05 m, near-start 2 m crossing estimate >= -2 pp |
| C2 G minus R1 | all-clip mean error < 0 | overlap and off-map estimates each <= +0.5 pp, hold 2 m crossing upper <= +1.5 pp, first contact ahead estimate <= +0.5 pp |
| C3 P minus R1 | descriptive only | no verdict |

First contact ahead is the fraction of all clips with round7_confirm.contact_side equal to 1. Record this from each trace before aggregation. C1 tests executor replication first. C2 can be confirmed only if C1 is confirmed, limiting multiple claims. Always publish C2 estimates, including when gated. A required cohort with fewer than two parent drives or a missing/nonfinite required statistic gives inconclusive. Otherwise any failed guardrail gives rejected, passing all guardrails with a failed primary gives not confirmed, and passing both gives confirmed. C2 when gated and C3 are descriptive.

Publish per-seed and pooled round 8 rows, primary and guardrail estimates and intervals, first contacts, fallback rates, progress and jerk. Report model sizes, sampling steps and p50/p95 planning time on two CPU threads separately. Independently recompute from raw outputs before publishing results/round9_decision.csv. No claim of real-world collision reduction or official benchmark ranking.
