# v2 plan: generative planning under the v1 evaluation

[Project overview](../README.md) · [Experiment guide](experiments.md) · [Round 9 draft](round9_draft.md)

**Status.** In progress: P0 and P1 are done and P2 is under way ([development log](v2_dev.md)). v1.0 is frozen. This page sets the direction and the module layout. It is not a pre-registration: the round 9 decision rules become binding only through `docs/round9_plan.md` and its lock.

## The question

Under sealed closed-loop evaluation, v1 found that structure beat learning:
- The fixed start switch and the hold-rule MPC were confirmed.
- A PPO residual on the plan was not confirmed.
- The calibrated switch had less replay error than the distilled student but failed its overlap guardrail.

v2 asks whether a generative planner can beat the confirmed system on new sealed drives, and at what runtime cost:

1. Does a generative planner G, trained on the v1 training drives, beat R1 (calibrated switch with the hold-rule MPC) on replay error without giving up overlap, map departure or holds?
2. Does R1's overlap gain from round 8 replicate in a fourth city?
3. How does a rule baseline from the literature, PDM-Closed, compare with R1 and G?

A generative planner that loses to R1 is a valid result, as in round 7.

## Ground rules

- **v1 stays as tested.** Files fingerprinted by a lock are not edited, and the test suite enforces this. All new code goes into new modules. v1 code may be imported but not changed.
- **Same harness.** Every system is replayed for 6 s at 10 Hz on nonreactive traffic, with a new plan every 0.5 s. A plan is 6 positions at 0.5 s intervals over 3 s, in the ego frame. The executors are the pursuit tracker and the hold-rule MPC (H2).
- **Same statistics.** The analysis uses seeds 17, 37 and 73, the round 7 metric definitions and cohorts, and a paired drive bootstrap with 5,000 draws.
- **Same discipline.** Each development comparison has a selection rule written before it runs. Round 9 follows the plan, selection, lock, ingest, report order, and `experiments/verify_locks.py` gains a round 9 entry once it is registered.

## What v1 already provides

| Need | v1 source |
|---|---|
| Reading logs from the zip archives | `src/datasets/nuplan_log.py`, `src/datasets/nuplan.py` |
| Drive splits and split locks | `experiments/multicity_split.py`, `experiments/round7_split.py` |
| Map layers and drivable area, including polygons with holes | `src/features/hdmap.py`, `src/features/route_bank.py`, `src/models/mpc.py` |
| Traffic light status | `src/features/signals.py` |
| Closed-loop replay with a pluggable executor | `src/simulation/executor.py` (`run_with`, `Pursuit`) |
| Hold-rule MPC | `src/models/mpc_hold.py` (candidate H2) |
| Reference systems R0, R1 and S | as assembled in `experiments/round8_confirm.py` |
| Bootstrap, verdicts and reports | `experiments/round8_confirm.py` |
| Audit | `experiments/verify_locks.py` |

## New modules

The v1 policy interface `plan(mode, state, raw, actors)` passes only the 21 ego features and the five nearest actors. A scene encoder needs more context: more agents, lane geometry, the route and traffic lights. v2 adds a runner that passes a richer context and checks that it does not change v1 results.

| Path | Purpose |
|---|---|
| `src/simulation/runner_v2.py` | The `run_with` loop, but the planner receives a context object built only from frames up to the current tick. Wrapping a v1 policy must reproduce `run_with` exactly. |
| `src/datasets/scene_context.py` | Per-tick context: 2 s of ego history, up to 32 agents (pose, velocity, box, type) over the observed frames, lane centerlines within 60 m resampled to fixed-length polylines, route lanes and traffic light status. |
| `src/models/scene_encoder.py` | Polyline and agent tokens, a Transformer encoder and an ego query. |
| `src/models/regression_planner.py` | Deterministic head. This is the imitation baseline. |
| `src/models/diffusion_planner.py` | Denoiser over the future ego trajectory, a deterministic sampler with few steps, and guidance hooks for drivable area and collision cost. |
| `src/models/token_planner.py` | Trajectory tokenizer (a vocabulary of 0.5 s motion primitives) and an autoregressive decoder. |
| `src/models/pdm_closed.py` | PDM-Closed baseline, implemented from its paper: centerline from the route, IDM proposals over target speeds and lateral offsets, constant-velocity forecasts, and multiplicative scoring. |
| `src/deploy/` | Few-step distillation, INT8 quantization, ONNX export and a latency harness. Optionally a C++ inference path through pybind11. |
| `experiments/v2_*.py` | `v2_cache`, `v2_train`, `v2_dev`, `v2_mine`, `v2_latency`, `v2_report` |
| `experiments/round9_*.py` | `round9_split`, `round9_prepare`, `round9_confirm`, written after the plan is registered |
| `configs/v2/` | One YAML file per model and training run |
| `requirements-gpu.txt` | Training environment: the same PyTorch version with a CUDA build. Replays and confirmation stay in the pinned CPU environment. |

Data-free tests come with each module:
- **No future leakage.** Changing any frame after the current tick must leave the context unchanged.
- **Runner equivalence.** `runner_v2` with a wrapped v1 policy matches `run_with` exactly.
- **Tokenizer round trip.** Encoding then decoding a trajectory stays within a stated error bound.
- **Sampler determinism.** A fixed seed gives identical diffusion output.
- **PDM scoring.** On a synthetic blocked lane, a slower proposal wins.
- **Latency smoke test.** The harness runs end to end.

## Data roles

| Data | Role in v2 |
|---|---|
| Boston and Pittsburgh drives in the downloaded archives, except Boston development and Boston test | Training pool. Hard samples are mined here only. |
| Boston development, 30 drives | Development and selection |
| Singapore development, 100 drives | Development and selection; never used for training |
| Boston test and all Singapore test and holdout drives | Not used. They were spent by rounds 6a to 8. |
| One nuPlan v1.1 Train Las Vegas archive | Round 9 sealed test. It is split by log name before any log content is read. The Las Vegas map is already on disk and may be read during development. |

Development estimates on drives reused since round 7 are optimistic. Only round 9 decides.

## Phases and gates

| Phase | Work | Gate before the next phase |
|---|---|---|
| P0 · Context | `runner_v2`, `scene_context` and token caches for the training pool and both development sets | Clip counts and ego histories match the v1 caches exactly; the leakage and equivalence tests pass |
| P1 · Imitation baseline | Encoder with a regression head | Report open-loop ADE/FDE against the v1 MLP and closed-loop development results with both executors |
| P2 · Generative heads | Diffusion and token planners | Select G with a rule written in `docs/v2_dev.md` before the comparison runs: lowest mean error among candidates whose overlap and false departure stay within the round 8 C3 guardrail margins of R1 in both cities |
| P3 · Rule baseline | PDM-Closed, in parallel with P2 | Replayed on both development sets; reported, no selection |
| P4 · Hard samples | Replay G on the training pool, collect contacts, false departures and large errors, then reweight and retrain | Development comparison against P2's G; keep the retrained model only if the written rule from P2 still holds |
| P5 · Deployment | Distil G to few-step sampling, quantize and measure latency | G's planning time per tick must not exceed R1's in the same harness on two CPU threads. Measure the budget first, then fix it in `docs/v2_dev.md`. |
| P6 · C++ (optional) | C++ inference or MPC tracking through pybind11 | Matches Python outputs within a stated tolerance |
| P7 · Round 9 | Register, lock, ingest Las Vegas, replay, report | As in rounds 6.5 to 8 |

## Compute and storage

- Training runs on one rented 24 GB GPU. Model sizes are chosen so that one seed trains in under a day.
- Replays and confirmation run on the CPU, as in v1, so runtimes stay comparable.
- The token caches need the raw logs. Keep the three nuPlan zip archives until P0 is done.
- Check the size of the Las Vegas archive and the free disk space before downloading it.

## Risks

- **Small training set.** Published generative planners train on far more scenarios. If P1 or P2 overfits, the training pool is the first thing to grow, using more Boston and Pittsburgh drives from the existing archives.
- **Stochastic plans.** Diffusion sampling must be deterministic per clip and seed. The sampler seed is derived from the replay seed and the clip index.
- **Map version.** The Las Vegas map is version 9.15.1915; the other cities use 9.12 and 9.17. Map reading is checked in P0, before any Las Vegas log is opened.
- **Cost.** If P5 cannot meet the latency budget, G goes to round 9 with its measured cost reported, and the confirmation question stays the same.
