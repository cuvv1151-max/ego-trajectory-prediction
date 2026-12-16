# v2 development log

[v2 plan](v2_plan.md) · [Round 9 draft](round9_draft.md) · [Experiment guide](experiments.md)

Development results for the [v2 plan](v2_plan.md), phase by phase. Each selection rule is written here before the comparison it governs runs. Development uses the training pool and the Boston and Singapore development drives only. No Las Vegas log is opened.

## P0 · Context

**Built.**
- **`src/simulation/runner_v2.py`.** It runs the replay loop of `run_with`, but the planner receives a `Context`: the ego state and its five observed poses, plus every vehicle row up to the current frame. Rows from later frames are removed before the planner is called, so even a careless planner cannot see the future. `V1Policy` wraps a v1 policy.
- **`src/datasets/scene_context.py`.** It turns a `Context` into encoder inputs in the current ego frame: the ego history, and up to k nearest vehicles within 60 m. Each vehicle carries position, heading, length, width and a valid flag in each of the five observed frames, matched by vehicle id.

**Data-free tests** (`tests/test_runner_v2.py`).
- **Equivalence.** A wrapped v1 policy reproduces `run_with` bit for bit, with and without an `on_plan` hook.
- **No future leakage.** Moving or deleting every vehicle row after tick 0, 5 or 30 leaves every context up to that tick unchanged. The test also checks that the change reaches later contexts, so it would notice if the change were never applied.
- **Masking.** Later frames are emptied and the 65-frame layout is kept.
- **Tokens.** Hand-computed ego-frame positions, nearest-first order, the radius cut, matching across frames, and an empty scene.

Two deliberate faults were each caught. Dropping the current frame from the visible set fails the equivalence tests. Keeping every frame fails the leakage test.

**Real-data gate: passed.** For each city and seed 17, the calibrated fixed switch was replayed twice with each executor, once through `run_with` and once through `run_v2`. Every trace was identical.

| City | Clips | Drives | Pursuit, v1 / v2 | H2, v1 / v2 | Largest difference |
|---|---:|---:|---|---|---:|
| Boston development | 1,683 | 30 | 9.8 s / 9.8 s | 133.3 s / 134.1 s | 0 |
| Singapore development | 8,075 | 100 | 27.2 s / 29.6 s | 196.1 s / 196.2 s | 0 |

The same run counted vehicles within 60 m at each clip's first planning tick:

| City | Median | 90th percentile | 99th percentile | Max | Clips above 32 |
|---|---:|---:|---:|---:|---:|
| Boston | 18 | 32 | 46.2 | 68 | 8.4% |
| Singapore | 2 | 10 | 31 | 66 | 0.9% |

**Agent slots: 48.** With 32 slots, 8.4% of Boston clips would lose vehicles. The rule is the smallest multiple of 16 that covers at least 99% of first ticks in both cities, which gives 48. `scene_tokens` now defaults to 48. Results: `results/v2_runner_check_{boston,singapore}_17.json`.

### Lanes and traffic lights

**Built.** `src/datasets/scene_context.py` gains three parts:
- **`MapIndex`** cuts every lane and lane connector centerline into pieces of at most 20 m and resamples each piece to 10 points with tangent headings.
- **`map_tokens`** returns the m segments nearest to the ego among those with a point within 60 m. Each segment carries its points in the ego frame plus three flags: lane connector, red light and green light.
- **`Lights`** reads the traffic light cache the way v1's `SignalContext` does: red, green, or unknown when the status is anything else or reports conflict.

Lights are read for the current frame only. Tokens are float32.

**Data-free tests** (`tests/test_scene_context.py`): segment cutting and headings, ego-frame geometry, nearest-first order, the radius and the slot cap, lights at the current frame only (a report for a later frame never changes an earlier context), conflicting reports, and an empty map.

**Lane slots, rule fixed before the check:** the smallest multiple of 16 that covers at least 99% of planning ticks in both cities. The check counts vehicles and lane segments within 60 m at all 12 planning ticks, confirms that the traffic light cache joins the development clips, and times both token builders at their working sizes:

~~~bash
python -m experiments.v2_context_check "$BOS" boston
python -m experiments.v2_context_check "$SGP" singapore
~~~

**Result.** Counts are taken over all 12 planning ticks of every development clip, with the pursuit tracker. The traffic light cache joined both development sets.

| | Boston (1,683 clips) | Singapore (8,075 clips) |
|---|---:|---:|
| Vehicles within 60 m: median / 99th percentile / max | 18 / 47 / 71 | 2 / 31 / 73 |
| Ticks with more than 48 vehicles | 0.83% | 0.14% |
| Lane segments within 60 m: median / 99th percentile / max | 59 / 117 / 130 | 63 / 161 / 169 |
| Ticks with more than 128 / 160 segments | 0.02% / 0% | 5.7% / 1.04% |
| Ticks with a red or green connector among the 96 nearest segments | 49.8% | 36.7% |
| Token time per clip and tick: vehicles / lanes | 0.57 / 0.11 ms | 0.33 / 0.28 ms |

**Lane slots: 176.** In Singapore, 160 slots cover 98.96% of ticks, just under the 99% the rule asks for. The next multiple of 16, 176, covers every tick seen. `map_tokens` now defaults to 176. Agent slots stay at 48: over all ticks, both cities stay within 1%.

Building tokens for all 8,075 Singapore clips takes about 5 s per planning tick, or about a minute per replay. The vehicle builder is the slower one: it loops in Python and can be vectorised if replays need it. Results: `results/v2_context_check_{boston,singapore}.json`.

**Caches.** The v1 replay caches already hold what the tokens need: ego poses, vehicle rows with heading and size, and traffic light reports. With the maps, tokens can be built on the fly from them. The zip archives are needed only to enlarge the training pool beyond the existing caches.

### Navigation

**Decision.** G is trained in two variants, with a route and without one, and development reports both. The registered round 9 plan names the variant that goes forward.

**What the route is.** It follows the nuPlan convention: roadblocks, meaning lane groups and the lane group connectors between them, taken from the logged drive. Parallel lanes share a lane group, so the route says which road to take but not which lane. An earlier note here said lane-level; roadblock-level is what nuPlan uses, and it gives away less.

**Why the whole drive.** The route starts at the clip's first planning tick and follows the logged drive for 200 m, past the end of the clip when the drive continues. A route cut at the end of the clip would hold only the current roadblock for a vehicle that keeps holding, and would reach the next roadblock for one that starts. The model could then read the start time from the route. That is the false departure problem of rounds 5 to 8 entering through the back door. Where the log ends before 200 m, the route continues along the lane graph by the straightest successor.

**Built.**
- **`src/datasets/route.py`** reads roadblock ids from the map and matches poses to lanes: the nearest centerline point within 5 m whose heading is within 60°. It then drops a branch matched only briefly at a fork, when the lane graph connects its neighbours directly. Each lane and roadblock counts once, in order of first appearance, because poses at the joint of two lanes can match either one.
- **`map_tokens`** gains a fourth flag: on route. It marks every segment whose roadblock is in the clip's route. Without routes the flag stays 0, which gives the route-free variant.
- **`experiments/v2_routes.py`** opens only the development drives' logs. It checks that each drive's pose at the clip's first planning tick equals the cached pose, then writes `artifacts/v2/routes_{city}.npz` and a summary.

**Data-free tests** (`tests/test_route.py`, `tests/test_v2_routes.py`):
- roadblock ids;
- heading and reach in matching;
- the fork rule;
- a straight drive with a lane change;
- a right turn;
- a log that ends early;
- reading logs from an archive, merging a drive's chunks and refusing missing drives.

One test checks the leak directly: a drive that holds for 120 poses and then turns has the same route as the same turn without the hold.

**Check on real data.** The summary compares routes of clips where the vehicle held (moved less than 0.5 m in 6 s) with clips where it moved. Routes from the whole drive should look alike in both groups.

~~~bash
python -m experiments.v2_routes "$BOS" boston "$ZIP"
python -m experiments.v2_routes "$SGP" singapore "$SGZ"
~~~
