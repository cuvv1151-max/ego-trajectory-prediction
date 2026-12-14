# Singapore evaluation protocol | P3.1

**Status: audit and freeze complete. No Singapore Train scores or selected drives yet.**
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
   counts only. Treat the joint hypothesis as supported only when both primary
   intervals exclude zero in the intended directions. Otherwise report mixed
   or inconclusive evidence. Report 3 s ADE, 6 s mean and endpoint errors,
   overlap, off-map, all-start and near-rest crossing as secondary checks.
   Do not promote a model solely on these two subgroup metrics.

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

