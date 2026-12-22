# Round 9 amendment 03 | Scoring harness

Applies on publication to main, after the public ingest manifest (55aab6f) and before any test
clip is replayed. Preserve the [plan](round9_plan.md), [amendment 01](round9_amendment01.md),
[amendment 02](round9_amendment02.md) and the [lock](round9_lock.md). It adds the code that replays
and scores the ingested drives. It does not change:
- the systems, models, seeds or executors;
- the metrics, cohorts, contrasts, limits or their order;
- the test drives or any locked file.

## Status when written

The ingest is complete: 100 drives and 19,941 clips, published as counts and hashes only. No ingested
array has been opened and nothing has been replayed or scored.

## What the harness does

`round9/score.py` calls the locked modules and holds no planner, metric or statistic of its own.

| Step | Locked code it calls |
|---|---|
| R0 and R1 planner | `experiments/round65_calibrate.py` policy |
| G | `src/simulation/v2_lazy.py` with the D_route models |
| P | `src/models/pdm_closed.py` |
| Executors | pursuit for R0 and P; H2 from `src/models/mpc_hold.py` for R1 and G |
| Replay | `src/simulation/runner_v2.py` |
| Metrics and first contact | `src/evaluation/replay.py`, `experiments/round7_confirm.py` contact_side |
| Cohorts, seed means and intervals | `experiments/round6_report.py`, `experiments/round65_calibrate.py` table |
| Verdicts | `experiments/round9_prelock.py` verdict |

The locked start switch reads its map itself and does not know the Las Vegas zone. The harness hands it
the map already read by `tools/round9_map.py`, by the method that file uses. The same path is taken for
Boston and Singapore in the check below, so the adapter is tested there.

The code lives in `round9/` because the lock refuses unknown sources under src, experiments and tools.
That check is unchanged.

## Details the plan left open, fixed here

- **Batches.** Each drive is replayed on its own, because episode indices are local to a drive. G's
  starting noise is keyed by seed, the clip's place in its drive, and tick.
- **Threads.** Two CPU threads for every replay and every timing, whatever the number of jobs.
- **Traffic lights.** G and P read them through `Lights` in `src/datasets/scene_context.py`, as in every
  development replay. None of the four systems builds a SignalContext, so its Las Vegas version in
  `tools/round9_map.py` is not needed.
- **P.** One replay stands for each seed.
- **Too few drives.** The number compared with two is the smallest count of parent drives over the
  cohorts that a contrast's primary outcome and guardrails use.
- **Planning time.** After the replays, seed 17, one clip at a time: 100 clips drawn with NumPy generator
  0 from all test clips, after three more to warm up. R0 and R1 share one planner and one figure.
- **Tables.** The rows of round 8's confirmation, plus first contact ahead and first contact elsewhere.

## Before the first test clip

`run` refuses unless all of these hold:
1. The registered public lock check passes: plan, code, weights, map, runtime and public ancestry.
2. The ingest manifest on main belongs to this lock and lists the registered drives in order.
3. This page, the harness and its tests are identical on main.
4. `verify` has passed with the same harness, in the same environment.

`verify` starts with the lock's local check, so it runs only in the registered environment. It reads
development data and maps, never a Las Vegas log or cache:
- **Whole sets.** With seed 17 it repeats the stored development replays of R0, R1, G and P in Boston and
  Singapore. A system passes if at least 99% of clips are within 0.0001 of the stored replay on every
  metric and no metric's mean moves by more than 0.001.
- **Drive by drive.** It writes Boston in the ingest's layout and replays it one drive at a time, under
  the same rule. G's noise keys change with this layout, so its replay is compared on the first drive
  only (at least 90% of its clips, same limit on the means), and its input tokens must be identical on
  every drive.
- **Las Vegas map.** Every system must finish 25 invented clips on it. Nothing else is recorded.

The result is `results/round9_scoring_check.json`. Repeating `verify` keeps a passed record of the same
harness and environment.

## Checked before publication

On Linux with the same PyTorch version and the user's weights, so not in the registered environment.
`verify` repeats these checks there.

| Seed 17, share of clips within 0.0001 of the stored replay | R0 | R1 | G | P |
|---|---:|---:|---:|---:|
| Boston, 1,683 clips, whole set | 99.8% | 100% | 99.6% | 100% |
| Boston, drive by drive | 99.8% | 100% | 23 of 23 clips of the first drive; same inputs on all 30 | 100% |
| Singapore, 8,075 clips for R0 and the first 800 for the others | 99.7% | 100% | 99.5% | 100% |

No overlap, map departure or 2 m crossing changed for any clip. All four systems finished the invented
clips on the Las Vegas map.

The full sequence was rehearsed on ten Boston development drives (519 clips): all ten runs, one of them
killed and resumed, then latency and report. For R1 against R0 and P against R1, every mean, difference
and interval end agreed with the stored development replays to 0.000001. G's could not, because its
noise keys change; its seed means moved by less than the spread between seeds.

CI on main has failed since 18 December in `tests/test_round9_inventory.py`. The locked test passes with
the registered Python 3.13.5 and fails with 3.13.18, which CI now installs. It stays as it is until the
round is scored.

## During and after the run

Each finished drive is saved with its full trace and a stamp of the lock, the ingest and the harness.
An interrupted run continues with the next drive and refuses outputs with another stamp. The run prints
counts and time only.

`report` refuses while any replay is missing. It applies the rules once and writes the tables. They are
recomputed independently from the saved traces before results/round9_decision.csv is published.

## Commands

On a branch that holds this page, with the three maps as BOS, SGP and VEGAS:

```sh
python -m unittest discover -s tests -p "test_round9*.py"
python -m round9.score verify BOS SGP VEGAS
python -m round9.score run VEGAS
python -m round9.score latency VEGAS
python -m round9.score report
```

`python -m round9.score status` counts finished drives while it runs.
