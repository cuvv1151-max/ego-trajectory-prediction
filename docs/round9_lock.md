# Round 9.5 | Las Vegas confirmation lock

The registration in docs/round9_plan.md and amendment 01 govern this run.
The integration base is 07a4418. The split excludes known Mini parents. Report
held-out drives only. A claim of full upstream city isolation needs separate evidence.

## Reproduction

Use the recorded Windows CPU environment, repo root and the Las Vegas 9.15.1915
GeoPackage. Substitute its path for MAP. Git must have the published history locally.
Text digests normalize CRLF to LF. Binary files use raw SHA-256. The prelock verifies
weights, calibration and selection again, including the registered Git fallback for
the P5 decision. The ZIP directory cache contains metadata only.

```sh
python -m unittest discover -s tests -p "test_round9*.py"
python -m tools.round9_lock create MAP
python -m tools.round9_lock check MAP
```

Publish the two tools, lock tests, this document and results/round9_lock.json together
on main. Then run the following read-only check.

```sh
python -m tools.round9_lock public MAP
```

A local lock alone grants no test access. Any drift stops the run. Preserve all original
records and publish numbered amendments before affected data access.

## Subsequent ingestion

Only after public verification, run python -m tools.round9_ingest MAP.
The command repeats the public check before contacting archive storage. It rechecks
all six ZIP identities, rankings and size totals. It visits all 100 test parents in
registered order with sorted chunks. No integration or reserve entries are requested.
Transport uses the published byte-range reader, checksums and checkpoint scheme.
Keep one temporary database at a time, then retain compressed arrays per drive under
artifacts/v2/vegas_test. Budget 153,681,343,958 compressed bytes on the network before
retries. Final cache size depends on the observed data. The 12 GB free-space check
per drive is a working reserve. A restart can refetch chunks of an unfinished drive.
Completed drive caches require matching lock, file list and hashes.

Use the original Boston eligibility rule, Singapore extraction and Round 6.5
signal frames. Build v2 routes across each whole drive with the original one-second
gap cutoff. Keep empty drives and all rejection counts. Signal lookup for replay
uses tools.round9_map.VegasSignalContext and the locked map adapter. Episode indices
are local to a drive. Join across systems by anchor token, checking scene and parent.
Never use a logged future pose as a planner input beyond the registered route encoding.

Publish results/round9_test_ingest.json with counts, exclusions and hashes before
any scoring. No performance estimate is made by the lock or input builder. Keep
V3 development separate. Use the registered v2 runner, models and decision rules.
