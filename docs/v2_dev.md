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

**Result.** Every clip's pose at its first planning tick matched its drive's log.

| | Boston development | Singapore development |
|---|---:|---:|
| Clips / drives | 1,683 / 30 | 8,075 / 100 |
| Clips without a route (first pose on no lane) | 0.24% | 0% |
| Clips whose 200 m came entirely from the log | 65.3% | 70.6% |
| Roadblocks per route: held / moving clips, mean (median) | 9.20 (9) / 9.68 (10) | 9.95 (9) / 10.48 (10) |
| Logged metres, 10th percentile: held / moving clips | 21 / 103 | 68 / 129 |

Held clips moved less than 0.5 m in 6 s: 362 in Boston and 1,239 in Singapore. Their routes reach about as many roadblocks ahead as those of moving clips, so the leak this design guards against is closed: a route that stops at the current roadblock whenever the vehicle holds.

A weaker difference remains. Held clips sit near the end of a log more often, so more of their route comes from the straightest-successor extension. Tokens see only the 60 m around the ego, so this matters only when the logged part is shorter than 60 m. P1 reports how often that happens for held and moving samples, and compares the two variants' false departures on those samples. Results: `results/v2_routes_{boston,singapore}.json`.

## P1 · Imitation baseline

### Samples

**Built.**
- **`src/datasets/v2_samples.py`** turns a replay cache into open-loop samples. A sample is the scene at one planning tick of a clip, as the logged drive saw it, and its target is the logged ego positions over the next 3 s in the ego frame (v1's `logged_xy`). The context is the one `run_v2` would build at that tick if the ego had followed its log. Ticks 0, 5, …, 30 have a full 3 s of future inside the clip, so each clip gives 7 samples. Lanes are stored as segment rows plus the ego pose and rebuilt by `lane_points`, which keeps the files small.
- **`experiments/v2_data.py`** lists what development may read: the two development sets and the Boston training parts `train0` to `train3`, 120 drives. No test or holdout set is reachable from it. `experiments/v2_routes.py` now takes any of these sets.
- **`experiments/v2_cache.py`** writes the samples, the city's lane segment table and a summary.

**Data-free tests** (`tests/test_v2_samples.py`):
- the frames match the runner at every tick;
- the tick-0 context equals the runner's;
- later frames are hidden;
- logged speed;
- targets of a straight drive;
- lanes rebuilt from segment rows equal `map_tokens` output.

~~~bash
for part in train0 train1 train2 train3; do python -m experiments.v2_routes "$BOS" $part "$ZIP"; done
for s in boston train0 train1 train2 train3; do python -m experiments.v2_cache "$BOS" $s; done
python -m experiments.v2_cache "$SGP" singapore
~~~

**Training pool for P1.** The four Boston training parts give about 6,700 clips, or 47,000 samples. That is small for a Transformer. If the model overfits, the pool grows with the Boston drives not yet cached and with Pittsburgh, as the plan says.

**Development samples.**

| | Boston development | Singapore development |
|---|---:|---:|
| Samples (clips × 7 ticks) | 11,781 | 56,525 |
| File size | 27.6 MB | 45.7 MB |
| Vehicles / lane segments per sample, mean | 18.4 / 59.0 | 4.3 / 68.3 |
| Samples with an on-route segment | 99.8% | 100% |
| Samples with a red or green connector | 50.0% | 36.8% |
| Held: logged ego moves under 0.5 m in 3 s | 24.9% | 18.0% |
| Logged displacement after 3 s: mean / 90th percentile | 14.5 / 30.0 m | 13.4 / 25.4 m |

The first attempt at the training parts' routes failed before saving. A loop variable in `v2_routes.py` overwrote the set name with a log name. It is fixed, and `tests/test_v2_routes.py` now runs the whole script on a synthetic drive. That test fails on the old code.

### Model and training

**Model** (`src/models/v2_planner.py`).
- **Tokens.** There is one ego token (5 poses, their times and the speed), one token per vehicle (its 5 observed frames, flattened) and one token per lane segment (a point-wise MLP max-pooled over its 10 points, plus the 4 flags). Positions are scaled to tens of metres.
- **Encoder and head.** A pre-norm Transformer encoder (width 128, 3 layers, 4 heads) mixes the tokens. Empty slots are masked. The ego token's output predicts six positions. Slots carry no position, so the output does not depend on slot order.
- **About 0.5 million parameters.**

**Training** (`experiments/v2_train.py`).
- **Data.** Training uses `train0` to `train2`. The kept epoch has the lowest ADE on `train3`. The development sets play no part in training or epoch choice.
- **Optimiser.** The loss is mean displacement over the six positions, with AdamW at learning rate 3e-4, batches of 256 and gradient clipping. Training runs for at most 30 epochs and stops after 5 without improvement.
- **Runs.** Seeds 17, 37 and 73, each in the route and route-free variants. A trained model is never overwritten.
- **Speed.** Most of the cost is attention over up to 225 tokens. Batches group samples with similar token counts and drop trailing slots that no sample in the batch uses. On the cloud workspace's two cores, this cut a full-size step from 7.2 s to under 2 s.

**Data-free tests** (`tests/test_v2_planner.py`, `tests/test_v2_train.py`):
- output shape;
- empty slots ignored;
- slot order ignored;
- trimming leaves the output unchanged;
- batches cover every row once;
- the route-free variant zeroes only the route flag;
- a small set is learned;
- training is repeatable for a seed and keeps the best epoch;
- predictions keep sample order.

### Open-loop comparison

`experiments/v2_eval_open.py` scores, on the same development samples, every trained P1 model, constant velocity, and R0's planner (the calibrated fixed switch, for each seed) given the same logged contexts. Besides ADE and FDE it reports two open-loop start measures:
- **Held departures:** held samples whose plan ends 2 m or more away.
- **Start reach:** samples at under 0.1 m/s whose logged ego moves 2 m or more, and whose plan reaches 2 m.

For the route variants, held departures are split by whether the route's logged part is shorter than 60 m. That is the residual noted under Navigation.

Open-loop numbers are descriptive. The P1 gate is the closed-loop development replay with both executors, which comes next.

~~~bash
python -m experiments.v2_train route 17
python -m experiments.v2_train free 17
python -m experiments.v2_eval_open "$BOS" boston
python -m experiments.v2_eval_open "$SGP" singapore
~~~

### CPU pilot and the move to a GPU

The first run, route variant with seed 17, trained on the CPU with a constant learning rate. Epochs took about 4 minutes after the first few. The run stopped itself after epoch 18, five epochs without improvement. It kept epoch 13, at 0.591 m, and took 100 minutes. Its record is `results/v2_p1_pilot_cpu_route_17.json`. Its model file was replaced by the GPU model of the same name. Every replay records the SHA-256 of the model it used.

| Epoch | 0 | 2 | 4 | 7 | 8 | 9 | 12 | 13 | 14 | 15 | 18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Training ADE (m) | 1.994 | 0.916 | 0.788 | 0.699 | 0.679 | 0.674 | 0.651 | 0.625 | 0.598 | 0.604 | 0.611 |
| train3 ADE (m) | 0.986 | 0.790 | 0.684 | 0.643 | 0.625 | 0.677 | 0.731 | 0.591 | 0.658 | 0.709 | 0.661 |

**What the pilot showed.**
- **No overfitting yet.** Validation error followed training error down.
- **Large swings from epoch to epoch,** up to 0.1 m, so the epoch kept would partly be luck.

**Two changes for every P1 run.**
- **Learning rate.** It follows a cosine from 3e-4 to zero over the 30 epochs. Nothing else in the configuration changed.
- **Hardware.** Every run trains on the GPU. On a GPU, `experiments/v2_train.py` keeps all samples as tensors on the device and slices batches there. `tests/test_v2_train.py` runs that path on the CPU and shows it trains alike, and `tests/test_v2_planner.py` shows it builds the same batches.

The training script needs only NumPy, SciPy and PyTorch (`requirements-gpu.txt`), plus the sample files. Maps, logs and v1 models stay on the local machine, where the evaluation runs.

~~~bash
# on the training server
git clone https://github.com/cuvv1151-max/ego-trajectory-prediction.git && cd ego-trajectory-prediction
python -m pip install -r requirements-gpu.txt      # after installing the CUDA build of PyTorch
mkdir -p artifacts/v2                              # then copy samples_train{0..3}.npz and segments_boston.npz here
for v in route free; do for s in 17 37 73; do python -m experiments.v2_train $v $s; done; done
# back on the local machine: copy artifacts/v2/p1_*.pt and results/v2_p1_train_*.json, then
python -m experiments.v2_eval_open "$BOS" boston
python -m experiments.v2_eval_open "$SGP" singapore
~~~

### Closed-loop development replay

The P1 gate is closed-loop. `src/simulation/v2_policy.py` wraps a trained model as a `run_v2` planner. At every planning tick it builds vehicle, lane and traffic light tokens exactly as the training samples were built; `tests/test_v2_policy.py` checks this at a logged context. The route variant gets the clip's route, and the route-free variant gets none.

`experiments/v2_dev_replay.py dev` replays every P1 model with the pursuit tracker and with H2 on every development clip, and never overwrites a replay. `report` makes these comparisons, seed by seed, with the paired drive bootstrap of rounds 6.5 to 8:

| Reference | Candidate | Question |
|---|---|---|
| R0 (calibrated switch, pursuit; round 7 replays) | P1 with pursuit | Is the learned planner better than v1's planner with the same tracker? |
| R1 (calibrated switch, H2; round 8 replays) | P1 with H2 | The same question with the hold-rule MPC |
| P1 route-free | P1 route | What does navigation add, for each executor? |

The rows are those of round 8: overlap, map departure and mean error over all clips; 2 m crossings on holds, near-rest starts and slow-roll starts; mean error while moving; progress and jerk. These are development numbers on drives reused since round 7, so they only steer P2.

Most of a replay's time goes to the MPC and to building tokens, both on the CPU; the model is a small part. So a GPU would barely help, and moving the replays to the training server would mean uploading maps, caches and v1 models first. Instead, `dev` takes a number of jobs and runs that many replays side by side on local cores. `tests/test_v2_dev_replay.py` runs a pursuit replay and an H2 replay end to end on a synthetic set.

~~~bash
python -m experiments.v2_dev_replay dev "$BOS" boston 4 && python -m experiments.v2_dev_replay report boston
python -m experiments.v2_dev_replay dev "$SGP" singapore 4 && python -m experiments.v2_dev_replay report singapore
~~~

**Trained models.** All six P1 models trained on the RTX 4090 at about 3 s an epoch, through all 30 epochs, with the cosine schedule. The lowest train3 errors:

| Variant | Seed 17 | Seed 37 | Seed 73 | Mean ADE / FDE |
|---|---|---|---|---|
| Route | 0.486 / 1.086 (epoch 27) | 0.491 / 1.095 (28) | 0.494 / 1.100 (29) | 0.490 / 1.094 m |
| Route-free | 0.499 / 1.127 (27) | 0.507 / 1.139 (28) | 0.498 / 1.121 (27) | 0.501 / 1.129 m |

With the decaying rate the last epochs moved by 0.002 m or less, where the pilot swung by up to 0.1 m. Training and train3 errors ended level, near 0.49 m: no overfitting, and room for a larger model or more data. The route variant is better in every seed, by about 2% in ADE and 3% in FDE. Its worst FDE (1.100) is below the route-free variant's best (1.121). This is open-loop on training drives; the closed-loop development replays decide whether the route helps where it matters.

### P1 results

Development numbers on drives reused since round 7: they steer P2 and decide nothing. The tables give the mean over seeds 17, 37 and 73, and closed-loop intervals are paired drive bootstraps. Results: `results/v2_p1_open_{boston,singapore}.json` and `results/v2_p1_closed_{boston,singapore}.csv`. The six GPU training records are still on the training server and will be added with P2.

**Open loop.** These are the same logged contexts for every planner. Held samples move under 0.5 m in 3 s. Starts are samples at under 0.1 m/s whose logged ego moves 2 m or more.

| | Boston ADE / FDE | Boston held departs / starts reached | Singapore ADE / FDE | Singapore held departs / starts reached |
|---|---|---|---|---|
| Constant velocity | 0.980 / 2.236 | 1.53% / 0% | 0.890 / 2.038 | 1.82% / 0% |
| R0's planner | 0.581 / 1.377 | 0.36% / 18.2% | **0.521 / 1.226** | **0.45%** / **4.2%** |
| P1 route-free | 0.513 / 1.157 | **0.27%** / 0.7% | 0.616 / 1.363 | 1.04% / 0.8% |
| P1 route | **0.500 / 1.115** | 0.45% / 2.2% | 0.578 / 1.261 | 1.44% / 1.3% |

**Closed loop against v1.** Each row is P1 route minus the v1 system with the same executor.

| City, executor | Mean error | Box overlap | Off map | 2 m on holds | 2 m on near-rest starts |
|---|---|---|---|---|---|
| Boston, pursuit (vs R0) | **−0.255 m** (−0.334 to −0.182) | −0.24 pp (−1.16 to +0.66) | −1.01 pp (−2.00 to −0.04) | −0.47 pp (−2.20 to +1.31) | **−36.5 pp** (−48.0 to −24.4): 44.4% → 7.9% |
| Boston, H2 (vs R1) | **−0.270 m** (−0.351 to −0.198) | +0.24 pp (−0.58 to +0.97) | −0.28 pp (−0.91 to +0.31) | −0.09 pp (−1.21 to +1.07) | **−38.1 pp** (−48.8 to −27.2): 42.9% → 4.8% |
| Singapore, pursuit (vs R0) | **+0.377 m** (+0.334 to +0.420) | +1.06 pp (+0.66 to +1.45) | +0.76 pp (+0.10 to +1.44) | **+5.42 pp** (+3.28 to +8.00): 1.8% → 7.2% | +5.45 pp (−0.20 to +10.76) |
| Singapore, H2 (vs R1) | **+0.248 m** (+0.210 to +0.286) | +0.29 pp (+0.05 to +0.54) | +2.25 pp (+1.67 to +2.87) | +1.31 pp (+0.31 to +2.37) | −2.06 pp (−6.83 to +2.60) |

**Route against route-free, closed loop.**
- **Mean error.** The route variant has lower error with both executors in both cities: −0.096 and −0.088 m in Boston, −0.207 and −0.144 m in Singapore, every interval below zero.
- **Singapore safety rows.** It leaves the map less (−2.94 pp with pursuit, −1.35 pp with H2). It reaches 2 m from holds more often (+1.92 and +1.61 pp), together with more correct starts.
- **Boston with H2.** Overlap is lower (−0.59 pp, −1.12 to −0.13).

**What this says.**
1. **In its training city, the learned planner follows the log far better than v1.** Mean error is 14% lower, and 0.40 m lower while moving. The plans are smoother (jerk −0.20 with pursuit), with no more overlap.
2. **It almost never starts from rest.** Near-rest starts reaching 2 m fall from 44% to 8% with pursuit and from 43% to 5% with H2. Open loop, P1 reaches 2 m in 1–2% of starts against 18% for R0's planner. This is the failure that rounds 5 to 5.9 were built to fix, and it returns as soon as one regression head has to cover both "go now" and "keep waiting". The average of the two is a creep that never reaches 2 m.
3. **It transfers badly to Singapore.** Every safety row is worse than v1's, and false departures from holds quadruple with pursuit. Training saw only Boston, which drives on the right; Singapore drives on the left. Las Vegas, the round 9 city, drives on the right, so Singapore is the harder test of the two.
4. **Navigation helps, and shows no sign of leaking timing.** Open loop in Singapore, both learned variants depart more often from holds when the route's logged part is under 60 m: 2.79% against 1.30% with the route, and 1.86% against 0.97% without it. Those holds are harder for any learned planner. The route variant is higher in both groups by a similar ratio. A model reading start time from the route would show the opposite: fewer departures where the route was extended.
5. **H2 roughly halves P1's overlap in both cities,** as it did for v1's planner.

**For P2, before any P2 comparison runs.**
- **Multimodal heads.** A diffusion or token planner can keep "wait" and "go" as separate modes instead of averaging them. P2 reports near-rest starts and hold departures alongside mean error.
- **Mirror augmentation.** Reflecting a training scene across the ego's heading turns right-hand traffic into left-hand traffic. It is compared in development as a fix for the Singapore gap.
- **More training data.** Pittsburgh (right-hand traffic) joins the training pool if P2 is data-limited.
- **The selection rule stands.** It is written in the plan: lowest mean error among candidates within R1's margins in both cities (overlap estimate at most +0.5 pp, upper bound of hold departures at most +1.5 pp). P1 route with H2 would fail it in Singapore, with an upper bound of +2.37 pp on hold departures.

