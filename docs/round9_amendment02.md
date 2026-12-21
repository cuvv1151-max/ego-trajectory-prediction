# Round 9 amendment 02 | Parallel transport for the test ingest

Applies on publication to main, after the public lock (cd78cc2) and during test
ingestion. Preserve the [plan](round9_plan.md), [amendment 01](round9_amendment01.md)
and the [lock](round9_lock.md). This changes transport only. It does not change:
- what is ingested, or in what order;
- how anything is checked;
- any system, metric, rule or decision.

## Status when written

- Test ingestion began on 2026-12-18 with tools/round9_ingest.py in the recorded
  environment.
- Four of the 100 test drives are complete and verified: registered ranks 1 to 4,
  7.77 of 153.68 GB compressed.
- No ingested output has been inspected, and no planning or scoring has run.

The ingest fetches one 1 MiB range at a time. On this connection that gives
about 0.7 MB/s per drive (ranks 2 and 3: 2.11 GB in 49 minutes, 1.88 GB in 42
minutes). At that rate, the remaining 145.9 GB would take about 2.4 days of
uninterrupted transfer. The integration download, with six databases in flight,
averaged 6.3 MB/s (artifacts/v2/round9_download.jsonl).

## Change

transport/round9_prefetch.py runs beside the unchanged ingest and works only on
drives after the one the ingest is processing, in registered order.

**What it requests.** For each database it requests exactly the ranges the
published reader will request: the 30-byte local header, the member name, then
1 MiB blocks of the compressed member. It uses the published inv.fetch, with
HTTPS, exact 206 ranges and If-Match identity, and batch.retry.

**Where it writes.** Each range goes into the ingest's checkpoint cache in the
published format, the SHA-256 of the data followed by the data. It is written
through a private temporary file and moved into place under the published key.
If the ingest holds the file at that moment, the move is skipped.

**What it never does:**
- decompress or open a database;
- write outside artifacts/v2/vegas_test/chunks;
- read any ingested output;
- keep working on a drive once the ingest reaches it.

**Limits.** It keeps at most 30 GB ahead of the ingest. It also leaves at least
30 GB of free disk, since the ingest requires 12 GB before each drive.

## What stays the same

- **The ingest:** its code, registered order and every check: public lock,
  archive identities, local headers, CRC32, sizes, digests and duplicate clips.
- **Outputs:** the drive caches and results/round9_test_ingest.json.
- **Cache use:** the ingest validates any cached range against its stored
  SHA-256 before use. A missing range it fetches itself, as before.
- **Corrupted data:** a corrupted or mismatched range fails the ZIP CRC32 and
  size checks and stops the run. The remedy is to delete that database's chunk
  folder and restart. No drive is replaced or skipped.

The tool lives outside src, experiments and tools because the lock check refuses
unknown Python sources there. That check is unchanged.

tests/test_round9_prefetch.py checks the transport without network access. The
frozen download rebuilds every synthetic database byte for byte from prefetched
ranges alone, and then removes the chunks as before. The tests also cover:
- the skipping of finished and current drives;
- the budget;
- the stop when the ingest reaches a drive;
- identity failures.

## Commands

On main, with the Las Vegas map as MAP, run the tests, then the two processes in
separate windows:

```sh
python -m unittest discover -s tests -p "test_round9*.py"
python -m tools.round9_ingest MAP
python -m transport.round9_prefetch
```

Before any request, the prefetcher verifies that four files are published on
main and identical locally: this amendment, the tool itself, the lock and the
split. A stopped prefetcher can be restarted at any time. Ranges already cached
are reused.

On Windows, transport/run_ingest.cmd and transport/run_prefetch.cmd run the same
two commands with the recorded environment. They restart after a failure, such
as a dropped connection that outlasts batch.retry, up to 30 times, a minute
apart. A restart redoes only the unfinished drive, from its cached ranges.
