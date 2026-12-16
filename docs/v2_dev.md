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

**Real-data gate.** For each city and seed 17, the check replays the calibrated fixed switch twice with each executor (pursuit and H2): once with `run_with` and once with `run_v2`. Every trace must be identical. The check also counts vehicles within 60 m at each clip's first planning tick, to size the agent slots.

~~~bash
python -m experiments.v2_runner_check "$BOS" boston 17
python -m experiments.v2_runner_check "$SGP" singapore 17
~~~

Results go to `results/v2_runner_check_{city}_17.json`.

**Next in P0.** Add lane centerline polylines and route lanes from the map, then traffic light status. After that, write the token caches for the training pool and both development sets, and check clip counts and ego histories against the v1 caches.
