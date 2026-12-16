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

**Caches.** The v1 replay caches already hold what the tokens need: ego poses, vehicle rows with heading and size, and traffic light reports. With the maps, tokens can be built on the fly from them. The zip archives are needed only to enlarge the training pool beyond the existing caches.

**Open before P1: navigation.** nuPlan gives planners the route as navigation, but v1's planners never had one. If G gets a route, a C2 win would mix the model with the extra input. The proposal: give G a lane-level route derived from the logged drive, as nuPlan does; train a route-free variant alongside; and report both in development. Round 9 then states which one goes forward.
