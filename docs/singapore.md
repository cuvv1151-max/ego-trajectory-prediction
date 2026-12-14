# Singapore evaluation protocol | P3.1

**Status: audit and freeze complete. No Singapore Train scores or selected drives yet. The decision rule was [amended](#amendment-1-decision-rule) on 14 December 2026, before any Singapore Train log was opened.**
[Protocol](../configs/singapore.yaml) | [Frozen hashes and counts](../results/singapore_freeze.json) | [Audit code](../experiments/singapore_freeze.py)

The question is whether the fixed speed switch from [round 5.9](history59.md)
transfers to independent Singapore driving logs without retraining. The system
reference remains the distilled student. This is a custom holdout within nuPlan
Train. Earlier work used Singapore Mini and the upstream nuScenes city split
was not independently reconstructed. Do not claim a completely unseen city,
route independence, or an official benchmark result.

## Prior exposure

All 64 Mini databases were checked against both split manifests and the
38,487-window cache. The original reserve was later assigned to gate development
and testing. Exclude all five Singapore parents, including other segments of
each drive.

| Singapore Mini usage | Databases | Parent drives | Overlapping windows |
|---|---:|---:|---:|
| External transfer | 1 | 1 | 585 |
| Gate development | 3 | 3 | 955 |
| Gate test | 2 | 1 | 1,112 |
| Total | 6 | 5 | 2,652 |

The Mini (52), Pittsburgh (201) and Boston (232) caches contain 485 distinct
inferred parent drives. Across the audited partitions, parent, scene and anchor
sets were disjoint. The local exclusion list also includes all scene and lidar
tokens from Singapore Mini, including frames without prediction windows.
It contains 35,513 scene and 650,605 frame identifiers. These are coverage
counts for the exclusion list, not an effective sample size. Boston test drives
were already scored for the [multi-city study](multicity.md).

The local sg-one-north 9.17.1964 map uses EPSG:32648. The loader read 1,189
lane paths, 1,547 connector paths and 385 intersections. Every twentieth
lidar-linked pose per Singapore Mini database was checked with the existing
polygon and heading matcher. 1,769 of 1,792 poses matched (98.72%). This
checks coordinate alignment only. It does not establish correct lane assignment
or forecast accuracy. Retain unmatched clips and report coverage on new data.

## Sampling and decision rules fixed before evaluation

1. Use the complete Singapore City Train log ZIP. Remove both segment offsets
   from database stems, exclude all prior parents, sort by SHA-256 of
   `singapore-v1:<parent>` and take the first 50 distinct drives. Keep the rest
   untouched. Stop if too few remain. Do not swap out difficult drives.
2. Before scoring, verify the archive provenance, location, internal log names,
   parent membership, scene and anchor disjointness against local exclusions.
   Stop on any mismatch. Use the [Boston sampling function](../experiments/prepare_boston.py)
   for one eligible window per scene. Record rejected scenes and reasons.
3. Keep the original ego frame, observed tracks and map direction. No mirroring
   or local calibration. Freeze seeds 17, 37 and 73, two CPU threads, lead
   gate level 0, the hard-negative and probability-weighted experts, the
   fixed switch and the student. Below 0.5 m/s the gate can open if its score
   exceeds the stored cutoff. While open, switch uses hard below 0.1 m/s and
   weighted otherwise. Run all clips for every policy, with no cached subset
   substitution. Replan every 0.5 s in 6 s of nonreactive bicycle replay.
4. Primary differences are switch minus hard. Measure false 2 m crossings
   on holds (lower is better) and 2 m crossings on rolling starts (higher is
   better). Holds begin below 0.5 m/s and logged maximum displacement is at
   most 0.5 m. Rolling starts begin in [0.1, 0.5) m/s and reach at least 2 m
   in the log. Near-rest starts begin below 0.1 m/s. Use the original
   [masks and replay metrics](../src/evaluation/replay.py).
5. Report counts and per-seed values. Average paired clip differences across
   seeds first. Resample whole parent drives 5,000 times with replacement,
   keeping clip weighting and reporting percentile 95% intervals. Empty groups
   are unavailable. With fewer than two contributing drives, give descriptive
   counts only. Decide with the rule in [Amendment 1](#amendment-1-decision-rule),
   which replaced the original joint-hypothesis rule before any Singapore
   Train log was opened. Report 3 s ADE, 6 s mean and endpoint errors,
   overlap, off-map, all-start and near-rest crossing as secondary checks.
   Do not promote a model solely on these two subgroup metrics.

## Amendment 1: decision rule

This amendment was made on 14 December 2026 (UTC+8). It came after the
[round 6a](round6a.md) Boston test result and before the Singapore Train
archive was inventoried or any Singapore Train log was opened. At that point
the local Singapore folder held only the exclusion list from the freeze, and
no selection file existed.

The [frozen v1 record](../results/singapore_freeze.json) and the
[configuration](../configs/singapore.yaml) are unchanged, because v1 stated
the decision rule only in this document. The amendment is also stored as
[machine-readable rules](../results/singapore_amendment.json), which pin the
SHA-256 hash of the frozen record.

**Replaced rule.** "Treat the joint hypothesis as supported only when both
primary intervals exclude zero in the intended directions. Otherwise report
mixed or inconclusive evidence."

**Reason.** The switch is designed to accept a few more false departures in
exchange for slow-roll starts. Requiring the false-departure interval to
exclude zero in the favourable direction asks for a reduction the design does
not aim at. Round 6a measured +0.36 points (+0.05 to +0.76) on the Boston
test drives. Under the original rule, Singapore would almost certainly have
reported mixed evidence even if the switch transfers as intended. The new
rule reuses the round 6a criteria and margin, which were fixed before any
Boston test replay. No new threshold was chosen.

**New rule.** All contrasts are switch minus hard, with the bootstrap of
rule 5.

| Criterion | Outcome | Passes if |
|---|---|---|
| P1 | Rolling-start 2 m crossing | Lower interval bound > 0 |
| P2 | Hold false departure | Upper interval bound ≤ +1.5 percentage points |
| G1 | Overlap rate, all clips | Point estimate ≤ +0.5 percentage points |
| G2 | Off-map rate, all clips | Point estimate ≤ +0.5 percentage points |

The verdict follows from these criteria:
- **Inconclusive** if either primary group has fewer than two contributing
  drives. Report counts only.
- **Confirmed** if all four criteria pass.
- **Not confirmed** if P1 fails and P2, G1 and G2 pass.
- **Rejected** if P2, G1 or G2 fails.

Everything else in rules 1 to 5 still applies. That includes sampling,
exclusions, replay settings, the bootstrap, the secondary checks and the
instruction not to promote a model on the two subgroup metrics alone.

## Run round 6b

The ingestion, evaluation and report code follows the rules above and Amendment 1.
It was smoke-tested end to end on three Singapore Mini logs, with the real map and
seed 17 models. Those logs are excluded from the test set.

Run from the repository root with the locked environment. Set `SGP` to the
sg-one-north map and `SGZ` to the Singapore Train ZIP. On Windows CMD, use `%SGP%`.
Push each committed file before starting the next step.

~~~bash
python -m experiments.singapore_freeze --original ../outputs --mini /path/to/mini --map "$SGP" --archive "$SGZ"
python -m experiments.singapore_prepare "$SGZ" "$SGP"
git add results/singapore_ingest.json && git commit -m "Ingest Singapore test drives" && git push
python -m experiments.singapore_eval lock "$SGP"
git add results/singapore_lock.json && git commit -m "Lock round 6b evaluation" && git push
python -m experiments.singapore_eval eval-all "$SGP"
python -m experiments.singapore_report
cp artifacts/joint/singapore_{scores,pairs,decision}.csv results/
~~~

What each script does:
- **Ingestion** stops before writing anything if any of these differs from what was
  locked: the freeze, the amendment, the exclusion list, the archive inventory, a
  database's location or internal log name, drive membership, or scene and anchor
  disjointness. It writes the local cache once and publishes counts only.
- **The evaluation lock** fingerprints the protocol texts, the cache, the map (it must
  match the hash in the freeze), every model, the code and the runtime.
- **Replays** cover every clip for the student and the three experts. They never
  overwrite an existing output.
- **The report** applies Amendment 1, including the two-drive minimum.

## Verify without scoring

Run from the repository root with the original split manifests and target.npz
in the original artifact directory, the prepared joint caches and matching
checkpoints. The public repository contains only the aggregate lock. Local
IDs remain under artifacts/joint/singapore/.

~~~bash
python -m experiments.singapore_freeze --original ../outputs --mini /path/to/mini --map /path/to/sg-one-north/9.17.1964/map.gpkg
~~~

The first local freeze used `--create`. Verification recomputes fingerprints
and rejects changes, including modifications to the listed source files.
Keep the frozen revision for evaluation. When the complete Train archive is
available, append `--archive /path/to/nuplan-v1.1_train_singapore.zip` to
lock a filename-only selection. This step does not read new trajectories.
A separate ingestion audit and evaluation are still required.

