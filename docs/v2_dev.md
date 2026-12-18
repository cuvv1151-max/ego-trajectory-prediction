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

## P2 · Data, then a diffusion head

### Plan

Written before any Pittsburgh log is opened for v2 and before any P2 model is trained or replayed. P1 left two problems: the planner almost never starts from rest, and it transfers badly to Singapore's left-hand traffic. P2 takes the cheaper one first. P2a changes only the training data, with the P1 head. P2b trains a diffusion head on the data P2a chose.

**Training pool.**
- **Boston.** train0 to train2 train, and train3 chooses the epoch, as in P1.
- **Pittsburgh.** The 112 drives v1 trained on in Pittsburgh (`artifacts/joint/split.json`, checked against `artifacts/pittsburgh_split.json`). v1 never evaluated on them, and v2 never evaluates in Pittsburgh. They are ordered by the SHA-256 of `v2-pittsburgh:` plus the drive name and cut into pit0 to pit3, 28 drives each. pit0 to pit2 train; pit3 joins train3 to choose the epoch. Clips are cut as for the Boston parts (`experiments/v2_pittsburgh.py`).
- **Mirroring.** Each time a training sample is drawn, it is reflected across the ego's heading with probability 0.5. In the ego frame, y and the sine of every heading change sign, for the ego history, vehicles, lane points and the target. Flags, sizes and speed stay. A right-hand traffic scene becomes a left-hand one: `tests/test_v2_p2.py` checks that a mirrored batch equals the tokens built from a reflected world. Validation samples are never mirrored.

**P2a: data recipes.** The P1 regression head, route variant, with the P1 configuration unchanged and seeds 17, 37 and 73.

| Recipe | Training parts | Mirrored | Epoch chosen on |
|---|---|---|---|
| A0 | train0 to train2 (the P1 route models) | no | train3 |
| A1 | train0 to train2 | yes | train3 |
| A2 | train0 to train2, pit0 to pit2 | no | train3, pit3 |
| A3 | train0 to train2, pit0 to pit2 | yes | train3, pit3 |

Every recipe is replayed with H2 on both development sets.

*Rule.* The recipe with the lowest replay mean error, averaged over Boston and Singapore, goes to P2b. Each city's error is the mean over clips, then over seeds. A simpler recipe within 0.01 m of the lowest goes instead: the first recipe, in the order A0, A1, A2, A3, within that margin. `experiments/v2_p2_dev.py choose-data` applies the rule and writes `results/v2_p2a_choice.json`. Diffusion training refuses to start without that file.

**P2b: diffusion head** (`src/models/v2_diffusion.py`).
- **Model.** The P1 scene encoder, then a denoiser of two blocks over the six plan points. In each block the points attend to one another and to every scene token, conditioned on the noise level and the ego token through adaptive layer norm. The denoiser predicts the clean plan, normalised per point and axis by the training targets. The model has 1.2 M parameters, against 0.5 M for P1.
- **Training.** A cosine noise schedule over a continuous level, levels drawn uniformly, and the squared error of the predicted clean plan as the loss. 60 epochs with P1's optimiser and cosine learning rate, and patience 10. The epoch is chosen by denoising loss on the validation parts, with noise levels and noise drawn once and reused at every epoch. Both variants, route and route-free, train on the P2a recipe with seeds 17, 37 and 73.
- **Planning.** Sampling is deterministic DDIM in 10 steps. Each clip's starting noise at each tick comes from a generator keyed by (model seed, clip, tick), so a replay repeats exactly. One model plans in two ways:
  - **D1:** one sample.
  - **D16:** sixteen samples, and the plan is their medoid, the sample with the smallest summed distance to the others. It stands in for the most common mode: if most samples wait, the plan waits. D1's sample is the first of D16's sixteen.

That gives four candidates: D1 and D16, each with the route and the route-free model. Every candidate is replayed with H2 on both development sets. The report compares each candidate with R1 (round 8 replays) on the round 8 rows and with the regression model of the P2a recipe. It also compares route against route-free and D16 against D1.

**Selection of G (the P2 gate).** A candidate qualifies if, against R1 with H2 and pooled over seeds, it meets all three margins in both cities:
- box overlap: estimate at most +0.5 pp;
- map departure: estimate at most +0.5 pp;
- 2 m crossings on holds: upper 95% bound at most +1.5 pp.

These are the C2 guardrails proposed in the [round 9 draft](round9_draft.md), without first contact, which is still open there. The P1 report named only the overlap and hold margins. Map departure is added now, before any P2 result exists, because round 9 will judge it.

Among qualifying candidates, the one with the lowest mean error averaged over the two cities is G. `experiments/v2_p2_dev.py choose` applies the rule and writes `results/v2_p2_selection.json`. If no candidate qualifies, P2 selects no G. The next step (guidance during sampling, a token head, or P4's hard samples) then gets its own rule, written before it runs. Near-rest starts are reported for every candidate but do not gate, as in the round 9 draft.

**What P2 cannot show.** The development drives have been reused since round 7, so every P2 number is optimistic and only steers. Pittsburgh supplies training data only.

### Running P2

`experiments/v2_p2_dev.py data` builds the four Pittsburgh parts, their routes and their samples on the local machine. It reads the Pittsburgh archive and takes hours. `experiments/v2_p2_train.py check` trains each head for one short epoch on the training server and writes nothing. The diffusion head draws sixteen samples per clip for D16, which takes about three times the regression head's model time; a Singapore D16 replay should take about 15 minutes, against 8 for P1.

~~~bash
# local: Pittsburgh parts, routes and samples (PIZ and PIT as in docs/reproduce.md)
python -m experiments.v2_p2_dev data "$PIZ" "$PIT" 2
# training server: copy samples_pit{0..3}.npz and segments_pittsburgh.npz next to P1's files
python -m experiments.v2_p2_train check
for m in A1 A2 A3; do for s in 17 37 73; do python -m experiments.v2_p2_train $m $s; done; done
# local: P2a replays, reports and the data choice
python -m experiments.v2_p2_dev dev "$BOS" boston data 4 && python -m experiments.v2_p2_dev dev "$SGP" singapore data 4
python -m experiments.v2_p2_dev report boston data && python -m experiments.v2_p2_dev report singapore data
python -m experiments.v2_p2_dev choose-data
# training server, with results/v2_p2a_choice.json
for m in D_route D_free; do for s in 17 37 73; do python -m experiments.v2_p2_train $m $s; done; done
# local: P2b replays, reports and the choice of G; open loop as a diagnostic
python -m experiments.v2_p2_dev dev "$BOS" boston heads 4 && python -m experiments.v2_p2_dev dev "$SGP" singapore heads 4
python -m experiments.v2_p2_dev report boston heads && python -m experiments.v2_p2_dev report singapore heads
python -m experiments.v2_p2_dev choose
python -m experiments.v2_p2_dev open boston && python -m experiments.v2_p2_dev open singapore
~~~

### Pittsburgh parts

Built by `experiments/v2_p2_dev.py data`, two parts at a time. Records: `results/v2_pittsburgh_pit{0..3}.json`, `results/v2_routes_pit{0..3}.json` and `results/v2_cache_pit{0..3}.json`.

| Part | Databases | Clips | Samples | Vehicles per sample | Final under 0.5 m | Route logged to 200 m |
|---|---:|---:|---:|---:|---:|---:|
| pit0 | 225 | 2,817 | 19,719 | 12.4 | 23.2% | 71.8% |
| pit1 | 222 | 2,821 | 19,747 | 11.6 | 22.9% | 74.3% |
| pit2 | 198 | 2,635 | 18,445 | 12.0 | 24.4% | 73.7% |
| pit3 | 198 | 2,385 | 16,695 | 11.7 | 23.4% | 72.4% |
| Boston train0 to train3 | | 1,820 to 1,920 | 12,740 to 13,440 | 18.8 to 19.2 | 23.6% to 25.8% | 63.5% to 67.0% |

- **Size.** Pittsburgh drives give about 95 clips each, against about 62 for Boston's, so recipes A2 and A3 train on 96,383 samples, 2.5 times P1's 38,472. They choose the epoch on 30,135 samples (train3 and pit3).
- **Scenes.** Pittsburgh scenes have fewer vehicles than Boston's (about 12 against 19), and about as many held samples. Every clip has a route. Most traffic light rows are red (77%).

### P2a results

Development numbers: they steer P2b and decide nothing. Each recipe has three seeds, replayed with H2 on both development sets; intervals are paired drive bootstraps pooled over seeds. Results: `results/v2_p2_train_{A1,A2,A3}_{17,37,73}.json`, `results/v2_p2a_closed_{boston,singapore}.csv` and `results/v2_p2a_choice.json`.

**Training.** Every run trained on an RTX 4090 in 2 to 5 minutes. All ran the full 30 epochs except A3 with seed 37, which stopped at epoch 21 under P1's patience of 5 and kept epoch 16. Its validation ADE is 0.462 m against 0.434 and 0.427 m for the other A3 seeds. The rule stands.

**Closed loop with H2.** Each cell gives the recipe's value and, in brackets, the difference from R1 (upper 95% bound for holds).

| Recipe | Boston mean error | Boston 2 m on holds | Boston near-rest starts | Singapore mean error | Singapore 2 m on holds | Singapore near-rest starts |
|---|---|---|---|---|---|---|
| R1 | 1.789 m | 0.93% | 42.9% | 1.624 m | 1.53% | 11.1% |
| A0 (P1 route) | 1.519 (−0.270) | 0.84% (≤ +1.07 pp) | 4.8% | 1.873 (+0.248) | 2.83% (≤ +2.37 pp) | 9.1% |
| A1 mirrored | 1.508 (−0.281) | 0.65% (≤ +0.52 pp) | 1.6% | 1.796 (+0.172) | 1.78% (≤ +1.42 pp) | 6.6% |
| A2 Pittsburgh | **1.408 (−0.381)** | 2.24% (≤ +2.92 pp) | **25.4%** | 1.758 (+0.134) | 4.11% (≤ +3.65 pp) | **22.9%** |
| A3 both | 1.460 (−0.329) | 1.40% (≤ +1.58 pp) | 21.0% | **1.655 (+0.031)** | 2.00% (≤ +1.31 pp) | 13.5% |

| Recipe | Boston overlap | Boston off map | Singapore overlap | Singapore off map |
|---|---|---|---|---|
| A0 | +0.24 pp | −0.28 pp | +0.29 pp | +2.25 pp |
| A1 | +0.63 pp | −0.65 pp | +0.17 pp | +2.67 pp |
| A2 | −0.32 pp | −1.23 pp | +0.17 pp | −0.11 pp |
| A3 | −0.30 pp | −0.83 pp | +0.07 pp | −0.11 pp |

**Choice.** Two-city mean errors: A0 1.696, A1 1.652, A2 1.583, A3 1.558 m. A3 is lowest, and no simpler recipe is within 0.01 m of it, so **P2b trains on A3**.

**What this says.**
1. **Pittsburgh is the larger lever.** Against A0, A2 lowers mean error by 0.11 m in both cities (Boston −0.111, −0.154 to −0.068; Singapore −0.114, −0.139 to −0.089). It cuts Singapore map departures by 2.4 pp. It also brings back starts from rest: near-rest starts reaching 2 m rise from 4.8% to 25.4% in Boston and from 9.1% to 22.9% in Singapore. The cost is more 2 m crossings on holds: +1.40 pp in Boston and +1.28 pp in Singapore against A0.
2. **Mirroring helps Singapore only.** Alone (A1 against A0) it lowers Singapore error by 0.076 m and Singapore hold crossings by 1.05 pp, leaves Boston error unchanged (−0.011, −0.029 to +0.006), and adds 0.42 pp of Singapore map departures. On top of Pittsburgh (A3 against A2, not paired in the report) Singapore error falls from 1.758 to 1.655 m and Singapore hold crossings from 4.11% to 2.00%, while Boston error rises from 1.408 to 1.460 m.
3. **Part of A3's Boston cost is one seed.** A3 with seed 37, the run that stopped at epoch 21, has a Boston replay error of 1.588 m, against 1.404 and 1.388 m for the other two seeds. The choice does not depend on it: A3 is lowest with it included.
4. **Starts and holds still trade against each other.** Every recipe that starts from rest more often also crosses 2 m on holds more often, A2 most. That is the averaging of "wait" and "go" that the diffusion head is meant to remove.
5. **The regression head on A3 nearly meets the G margins.** In Singapore it meets all three. In Boston the upper bound of hold crossings is +1.58 pp, against the margin of +1.5. It is not a G candidate; in P2b it is the regression model each diffusion candidate is compared with.

### P2b results

Development numbers. Results: `results/v2_p2_train_D_{route,free}_{17,37,73}.json`, `results/v2_p2b_closed_{boston,singapore}.csv` and `results/v2_p2_selection.json`.

**Training.** Six diffusion models (1.18 M parameters) trained on recipe A3 on an RTX 4090, about 15 minutes each. All ran the full 60 epochs and kept epochs 55 to 59. On the validation parts (train3 and pit3, open loop), D1 plans have an ADE of 0.53 to 0.56 m, D16 plans 0.45 to 0.47 m, and the closest of sixteen samples 0.19 to 0.20 m. The regression model on the same data reached 0.43 to 0.46 m.

**Closed loop with H2.** Each cell gives the candidate's value and, in brackets, the difference from R1 (upper 95% bound for holds).

| Candidate | Boston mean error | Boston 2 m on holds | Boston near-rest starts | Singapore mean error | Singapore 2 m on holds | Singapore near-rest starts |
|---|---|---|---|---|---|---|
| R1 | 1.789 m | 0.93% | 42.9% | 1.624 m | 1.53% | 11.1% |
| A3 regression | 1.460 (−0.329) | 1.40% (≤ +1.58 pp) | 21.0% | 1.655 (+0.031) | 2.00% (≤ +1.31 pp) | 13.5% |
| D_route D1 | 1.630 (−0.159) | 8.68% (≤ +10.22 pp) | 58.7% | 1.884 (+0.260) | 15.31% (≤ +15.77 pp) | 52.1% |
| D_route D16 | 1.513 (−0.276) | 2.24% (≤ +3.16 pp) | 34.9% | 1.772 (+0.148) | 4.67% (≤ +4.16 pp) | 30.0% |
| D_free D1 | 1.741 (−0.048) | 8.31% (≤ +9.68 pp) | 52.0% | 2.010 (+0.386) | 14.89% (≤ +15.37 pp) | 52.2% |
| D_free D16 | 1.609 (−0.181) | 2.52% (≤ +2.84 pp) | 31.8% | 1.880 (+0.256) | 5.44% (≤ +5.64 pp) | 29.2% |

| Candidate | Boston overlap | Boston off map | Singapore overlap | Singapore off map |
|---|---|---|---|---|
| D_route D1 | −0.22 pp | −1.84 pp | −0.14 pp | −1.63 pp |
| D_route D16 | +0.08 pp | −1.94 pp | −0.09 pp | −1.58 pp |
| D_free D1 | +0.14 pp | −1.84 pp | −0.01 pp | −0.62 pp |
| D_free D16 | +0.28 pp | −2.04 pp | −0.09 pp | −0.66 pp |

**Selection.** No candidate qualifies. All four meet the overlap and map departure margins in both cities, and all four fail the hold margin in both. Following the plan, P2 selects no G.

**What this says.**
1. **The diffusion head keeps "go" apart from "wait", and goes too often.** Near-rest starts reaching 2 m rise from the regression model's 21.0% to 34.9% in Boston and from 13.5% to 30.0% in Singapore (D16, route). With one sample they reach 58.7% and 52.1%, above R1's 42.9% in Boston. Holds depart in step: 2.24% and 4.67% with D16, 8.68% and 15.31% with D1, against R1's 0.93% and 1.53%.
2. **How the plan is taken from the samples sets that balance.** D16 against D1 (route): hold crossings −6.4 pp in Boston and −10.6 pp in Singapore, near-rest starts −23.8 and −22.0 pp, mean error −0.12 and −0.11 m, jerk −0.50 and −0.55. A single sample drawn afresh every 0.5 s gives a held car many chances to go. The medoid follows the majority of samples, and holds still depart where most samples go.
3. **Diffusion stays on the map.** Every candidate leaves the map less than R1: by 1.6 to 1.9 pp with the route model, by 0.6 to 2.0 pp without. Against the regression model on the same data, D16 with the route leaves the map 1.11 pp less in Boston and 1.47 pp less in Singapore. Overlap stays within 0.3 pp of R1.
4. **It is less accurate and less smooth than regression on the same data.** D16 with the route against A3: mean error +0.053 m in Boston (+0.005 to +0.097) and +0.117 m in Singapore, jerk +0.30 and +0.36, progress −0.60 and −0.48 m.
5. **Navigation helps the diffusion head as it helped regression.** Route against route-free with D16: mean error −0.096 m in Boston and −0.108 m in Singapore, Singapore map departures −0.92 pp, hold crossings within 0.8 pp.

### P2c plan: a go threshold

Written after the P2b results and before any P2c replay. P2b selected no G: every diffusion candidate failed the hold margin in both cities, while all met the overlap and map departure margins. D16 against D1 showed that how a plan is taken from the samples sets the balance between starting and holding. P2c makes that balance an explicit threshold. It trains nothing and reuses the three D_route models.

**Rule.** At every planning tick the planner draws the same sixteen samples as D16, from the same noise keys.
- A sample *goes* if its 3 s end point lies at least 2 m from the ego: the distance that counts as a departure from a hold.
- **Below 2/3 m/s**, where keeping the current speed would not carry the ego 2 m in 3 s, the planner goes only if at least a share τ of the samples go. It then plans with the medoid of the going samples, and otherwise with the medoid of the others.
- **At 2/3 m/s or faster** it plans with the medoid of all sixteen, as D16 does. There the decision is not whether to start, and a few stopping samples should not force a stop.

**Candidates.** τ = 0.5, 0.75 and 0.9 (T50, T75 and T90) with the D_route models of seeds 17, 37 and 73, replayed with H2 on both development sets. The values are fixed here, not tuned: 0.5 is a majority, close to D16, and 0.9 asks for nearly all samples. The report compares each candidate with R1, with D_route D16 and with the regression model on A3, and the thresholds with one another.

**Selection.** The P2 rule, unchanged. A candidate qualifies if, against R1 with H2 and pooled over seeds, in both cities, the overlap estimate is at most +0.5 pp, the map departure estimate at most +0.5 pp, and the upper 95% bound of 2 m crossings on holds at most +1.5 pp. Among qualifying candidates, the lowest mean error averaged over the two cities is G. `experiments/v2_p2_dev.py choose-gate` applies the rule and writes `results/v2_p2c_selection.json`. If none qualifies, P2 again selects no G, and the three thresholds show how far the trade between starts and holds reaches.

**What P2c cannot show.** The three thresholds are fixed in advance, but taking the best of three on the development drives adds a little to the optimism already noted for P2.

~~~bash
python -m experiments.v2_p2_dev dev "$BOS" boston gate 4 && python -m experiments.v2_p2_dev dev "$SGP" singapore gate 4
python -m experiments.v2_p2_dev report boston gate && python -m experiments.v2_p2_dev report singapore gate
python -m experiments.v2_p2_dev choose-gate
~~~

### P2c results

Development numbers. Results: `results/v2_p2c_closed_{boston,singapore}.csv` and `results/v2_p2c_selection.json`.

**Closed loop with H2.** Each cell gives the candidate's value and, in brackets, the difference from R1 (upper 95% bound for holds).

| Candidate | Boston mean error | Boston overlap | Boston 2 m on holds | Boston near-rest starts | Singapore mean error | Singapore 2 m on holds | Singapore near-rest starts |
|---|---|---|---|---|---|---|---|
| R1 | 1.789 m | 3.58% | 0.93% | 42.9% | 1.624 m | 1.53% | 11.1% |
| D_route D16 (P2b) | 1.513 | +0.08 pp | 2.24% (≤ +3.16 pp) | 34.9% | 1.772 | 4.67% (≤ +4.16 pp) | 30.0% |
| D_route T50 | 1.518 | +0.14 pp | 2.15% (≤ +2.89 pp) | 32.9% | 1.775 | 4.11% (≤ +3.49 pp) | 28.1% |
| D_route T75 | 1.514 | +0.28 pp | 1.40% (≤ +1.63 pp) | 23.4% | 1.761 | 2.67% (≤ +1.93 pp) | 19.4% |
| D_route T90 | 1.526 | **+0.57 pp** | 1.12% (≤ +1.36 pp) | 19.0% | 1.757 | 2.11% (≤ +1.39 pp) | 14.5% |

In Singapore the overlap of all three thresholds is within 0.1 pp of R1's. Map departures are 1.9 to 2.0 pp below R1's in Boston and 1.6 to 1.7 pp below in Singapore, as in P2b.

**Selection.** No candidate qualifies. T50 and T75 fail the hold margin in both cities. T90 meets the hold margin in both cities (upper bounds +1.36 and +1.39 pp) and every other margin except Boston overlap: +0.57 pp against +0.5 (−0.16 to +1.28). P2 selects no G.

**What this says.**
1. **The threshold moves the planner along a trade-off without improving it.** Raising τ from 0.5 to 0.9 cuts hold crossings (Boston 2.15% to 1.12%, Singapore 4.11% to 2.11%) and near-rest starts with them (32.9% to 19.0%, 28.1% to 14.5%). At T90 the diffusion planner starts and holds about as often as the regression model on A3: in Boston 19.0% of starts and 1.12% of holds against 21.0% and 1.40%, in Singapore 14.5% and 2.11% against 13.5% and 2.00%. In Boston R1 does better on both at once: 42.9% of starts and 0.93% of holds. The learned planners keep "go" and "wait" apart, but tell which one a moment calls for less well than v1's start switch.
2. **Waiting longer costs overlap.** T90 against D16 in Boston: overlap +0.50 pp (+0.29 to +0.72), hold crossings −1.12 pp, near-rest starts −15.9 pp. In a nonreactive replay, logged traffic behind the ego does not stop when the ego waits longer than the logged driver did. The extra overlaps are probably of that kind, but the replays do not record which vehicle ran into which.
3. **Above 2/3 m/s nothing changed, as designed.** Mean error on moving clips differs from D16 by at most 0.006 m in either city.

### P2d plan: v1's start switch with the diffusion planner

Written after the P2c results and before any P2d replay. P2a to P2c showed two things. The learned planners keep "go" and "wait" apart, but tell which one a moment calls for less well than R0's planner, v1's calibrated start switch: at the hold rates the learned planners reach, they start far less often than R1 in Boston. They also leave the map about 2 pp less often than R1 in both cities. P2d lets each part do what it does better. It trains nothing: it uses the three D_route models and R0's planner of the same seed, the planner that R1 replays with H2.

**Rule.** At every planning tick both plan from the same context. R0's planner gives one plan, and the diffusion model draws the sixteen samples of D16 from the same noise keys.
- **At 2/3 m/s or faster:** the medoid of all sixteen samples, as in D16 and P2c.
- **Below 2/3 m/s**, two candidates:
  - **HG, v1 decides and diffusion drives.** R0's plan *goes* if its 3 s end point lies at least 2 m from the ego. The planner takes the medoid of the samples that agree with it: the going samples if R0's plan goes, the others if not. If no sample agrees, it takes R0's plan.
  - **HS, v1 at low speed.** R0's plan itself.
- R0's planner is called at every tick in both candidates, so its internal state follows the replay as it does in R1.

**Candidates.** D_route HG and D_route HS with seeds 17, 37 and 73, each pairing the diffusion model and R0's planner of the same seed, replayed with H2 on both development sets. The report compares each candidate with R1, with D_route D16 and with the regression model on A3, and the two candidates with each other.

**Selection.** The P2 rule, unchanged. A candidate qualifies if, against R1 with H2 and pooled over seeds, in both cities, the overlap estimate is at most +0.5 pp, the map departure estimate at most +0.5 pp, and the upper 95% bound of 2 m crossings on holds at most +1.5 pp. Among qualifying candidates, the lowest mean error averaged over the two cities is G. `experiments/v2_p2_dev.py choose-hybrid` applies the rule and writes `results/v2_p2d_selection.json`. If no candidate qualifies, P2 selects no G.

**What a G from P2d would be.** Not a learned planner alone: its start decisions would come from v1. Round 9 would then test the diffusion planner with v1's start switch against R1, and every report would name it that way.

**What P2d cannot show.** The development drives have been reused since round 7, and two more candidates are chosen on them.

~~~bash
python -m experiments.v2_p2_dev dev "$BOS" boston hybrid 4 && python -m experiments.v2_p2_dev dev "$SGP" singapore hybrid 4
python -m experiments.v2_p2_dev report boston hybrid && python -m experiments.v2_p2_dev report singapore hybrid
python -m experiments.v2_p2_dev choose-hybrid
~~~

### P2d results

Development numbers. Results: `results/v2_p2d_closed_{boston,singapore}.csv` and `results/v2_p2d_selection.json`.

**Closed loop with H2.** Each cell gives the candidate's value and, in brackets, the difference from R1 (upper 95% bound for holds).

| Candidate | Boston mean error | Boston overlap | Boston off map | Boston 2 m on holds | Boston near-rest starts |
|---|---|---|---|---|---|
| R1 | 1.789 m | 3.58% | 3.37% | 0.93% | 42.9% |
| D_route HG | 1.516 (−0.273) | +0.48 pp | −1.94 pp | 1.21% (≤ +1.00 pp) | 37.3% |
| D_route HS | **1.512 (−0.277)** | +0.06 pp | −2.02 pp | 0.93% (≤ +0.00 pp) | 42.5% |

| Candidate | Singapore mean error | Singapore overlap | Singapore off map | Singapore 2 m on holds | Singapore near-rest starts |
|---|---|---|---|---|---|
| R1 | 1.624 m | 1.64% | 4.56% | 1.53% | 11.1% |
| D_route HG | 1.755 (+0.130) | −0.07 pp | −1.67 pp | 2.67% (≤ +1.80 pp) | 17.5% |
| D_route HS | 1.758 (+0.134) | −0.14 pp | −1.68 pp | 1.50% (≤ +0.00 pp) | 11.4% |

**Selection.** D_route HS meets every margin in both cities. D_route HG fails the hold margin in Singapore. **G is D_route HS**: the diffusion planner on recipe A3 with the route, planning with the medoid of sixteen samples at 2/3 m/s or faster, and R0's planner below that speed, with H2. Its mean error averaged over the two cities is 1.635 m, against 1.707 m for R1.

**What this says.**
1. **Below 2/3 m/s, G behaves as R1.** Hold crossings are identical on every Boston drive and 1.50% against 1.53% in Singapore. Near-rest starts reach 2 m in 42.5% against 42.9%, and 11.4% against 11.1%.
2. **Above it, the diffusion planner drives, with mixed results.** It leaves the map 2.0 pp less than R1 in Boston (−2.74 to −1.35) and 1.7 pp less in Singapore (−2.16 to −1.18). Mean error is 0.277 m lower in Boston (−0.366 to −0.193) but 0.134 m higher in Singapore (+0.095 to +0.172). Jerk is higher in both cities: +0.24 in Boston and +0.36 in Singapore.
3. **Letting the diffusion samples drive when v1 waits costs holds.** HG against HS: Singapore hold crossings +1.17 pp (+0.55 to +1.82) and Boston overlap +0.42 pp (+0.11 to +0.73). A sample counts as waiting if it covers under 2 m in 3 s, so it may still creep. Re-planned every 0.5 s, such creeps can probably add up to a departure; the replays do not record it directly. The same mechanism may explain part of the hold crossings in P2b and P2c.
4. **The cost of planning.** In the Singapore replays with four jobs in parallel, G's diffusion model took 1,152 to 1,895 s per replay against 47 to 82 s for R0's planner in the same replay, 14 to 40 times as much. P5's latency gate is far away.

**What G means for round 9.** C2's primary outcome is the mean error on Las Vegas, which drives on the right as Boston does. On development G is 0.28 m below R1 in Boston and 0.13 m above in Singapore. These numbers are optimistic twice over: the development drives have been reused since round 7, and G was chosen among nine candidates (four in P2b, three in P2c, two in P2d). G is not a learned planner alone: its start decisions come from v1, and round 9 must name it so.

## After P2

### G frozen

`experiments/v2_freeze.py freeze` writes `results/v2_g_freeze.json`. It records:
- G's definition, read from the code that runs it;
- the SHA-256 of its three diffusion models;
- the hash of the round 8 lock, after checking every file that lock hashed, R0's planner among them;
- the hashes of the P2 records that chose G;
- a fingerprint of every repository source G runs on, the route extraction included.

`tests/test_v2_freeze.py` fails if any of those sources or records changes afterwards, so P3, P5 and round 9 go into new modules. `experiments/v2_freeze.py check` recomputes everything, models included.

### P5 plan: the latency budget

Written before any timing. The v2 plan's P5 gate reads: G's planning time per tick must not exceed R1's in the same harness on two CPU threads; measure the budget first, then fix it here. The harness and the statistic are fixed now, before any measurement.
- **Harness.** `experiments/v2_latency.py` replays 100 Boston development clips, a fixed random choice plus three more to warm up, one clip at a time. Each runs closed loop with H2 on two threads, once with R0's planner and once with G (seed 17). Every planning call is timed; the executor is not. G's time is also split into R0's planner, the tokens and the diffusion model.
- **Budget.** R1's median planning time per call in that harness. G meets P5 if its median is at most the budget. The 99th percentiles are reported with it.
- **After the measurement.** The first measurement fixes the budget. Work to meet it, with fewer samples, fewer steps or a distilled model, produces new planners in new modules. Each is timed in the same harness, and it replaces G only through a new selection under the P2 rule. As the plan says, if no planner meets the budget, G goes to round 9 with its measured cost reported.

~~~bash
python -m experiments.v2_freeze freeze
python -m experiments.v2_latency "$BOS" boston
~~~

### G frozen: done

`results/v2_g_freeze.json` holds 94 source fingerprints, the three model hashes and the seven records that chose G. Every round 8 file matched its lock.

### P5 results: the budget

Measured once with `experiments/v2_latency.py` on 100 Boston development clips: 1,200 planning calls per system, two threads, on an Intel Core Ultra 7 255H (16 logical CPUs) with PyTorch 2.15.0 (CPU). Result: `results/v2_latency_boston.json`.

| Planning time per call | Median | 90th percentile | 99th percentile |
|---|---:|---:|---:|
| R1 (R0's planner) | **51.07 ms** | 56.25 ms | 61.60 ms |
| G | 72.13 ms | 75.95 ms | 80.99 ms |
| G: R0's planner inside it | 53.88 ms | 57.11 ms | 60.72 ms |
| G: tokens | 0.94 ms | 1.31 ms | 1.76 ms |
| G: diffusion model | 16.54 ms | 18.71 ms | 20.50 ms |

**The budget is 51.07 ms**, R1's median. G's median is 1.41 times the budget, so G as frozen does not meet P5.

Most of G's time is R0's planner, which G calls at every tick for every clip. One clip at a time, the diffusion model costs about a third of R0's planner. This corrects the remark in the P2d results that P5's gate was far away: that ratio came from replays that plan every clip of a set in one batch, which favours R0's planner.

### P5b plan: G computed lazily

Written after the P5 results and before any P5b timing or replay. G keeps R0's plan only below 2/3 m/s and the medoid of the diffusion samples only above, yet computes both for every clip. R0's planner keeps no state between calls that changes its plans: its start gate is chosen from the current observation alone (`experiments/history55.py`, Dynamic), and its lists only record. The samples depend only on the scene and their key. So computing, for each clip, only the plan G keeps gives G's plans, up to floating-point effects of batching different clips together. `src/simulation/v2_lazy.py` does this in a new module; G's frozen code is untouched.

**Measurements.**
- **Timing.** The P5 harness on the same 100 clips, timing R1, G and lazy G in one run (`experiments/v2_p5.py time`).
- **Replays.** Lazy G with H2 and seeds 17, 37 and 73 on both development sets, compared with R1 and with G's P2d replays. The report also counts the clips whose every metric equals G's.

**Rule.** Lazy G becomes G's implementation, with G's definition and models unchanged, if all three hold:
- its median planning time is at most the P5 budget, 51.07 ms;
- it meets the P2 margins against R1 in both cities;
- its mean error averaged over the two cities is within 0.005 m of G's 1.635 m.

`experiments/v2_p5.py decide` applies the rule and writes `results/v2_p5_decision.json`. Otherwise G keeps its frozen implementation and goes to round 9 with its measured cost reported, as the plan says.

~~~bash
python -m experiments.v2_p5 time "$BOS"
python -m experiments.v2_p5 dev "$BOS" boston 3 && python -m experiments.v2_p5 dev "$SGP" singapore 3
python -m experiments.v2_p5 report boston && python -m experiments.v2_p5 report singapore
python -m experiments.v2_p5 decide
~~~

### P5b results

Results: `results/v2_p5_latency_boston.json`, `results/v2_p5_closed_{boston,singapore}.csv`, `results/v2_p5_agreement_{boston,singapore}.json` and `results/v2_p5_decision.json`.

**Timing.** In one run of the P5 harness, on the same 100 Boston clips:

| Planning time per call | Median | 90th percentile | 99th percentile |
|---|---:|---:|---:|
| R1 | 53.84 ms | 64.76 ms | 88.82 ms |
| G | 71.09 ms | 74.97 ms | 79.97 ms |
| Lazy G | **19.95 ms** | 55.79 ms | 60.34 ms |

Lazy G runs R0's planner only on slow ticks: its median call uses the diffusion model alone (15.89 ms) and its 90th percentile is R0's planner. R1 ran a little slower than in the P5 measurement (53.84 ms against 51.07 ms); the budget stays at 51.07 ms.

**Replays.** Lazy G gives G's numbers. Pooled over seeds, every round 8 row against G differs by less than 0.00005 in both cities, and every interval is zero to four decimals. Clip by clip, 20 to 25% of clips give exactly G's values and 99.7 to 99.9% are within 1e-4 on every metric. The rest diverge after a floating-point difference grows in closed loop. Mean error averaged over the two cities: 1.6349985 m, against G's 1.6350015 m.

**Decision.** All three conditions hold: a median of 19.95 ms within the 51.07 ms budget, the P2 margins against R1 in both cities, and a two-city mean error 0.000003 m from G's. **Lazy G is G's implementation.** G's definition and models are unchanged, and round 9 replays G through `src/simulation/v2_lazy.py`.


### P3 plan: the rule baseline PDM-Closed

Written before any P3 replay on a development set. P3 answers the v2 plan's third question: how does PDM-Closed, a rule baseline from the literature, compare with R1 and G? It is replayed and reported. Nothing is selected, and nothing here changes G, its freeze or its implementation.

**The planner.** `src/models/pdm_closed.py`, written for these replays from the paper and its technical report (Dauner et al., 2023), with the report's parameters. Every 0.5 s, for every clip:
- **Centerline.** The ego's lane and its successors up to 120 m ahead.
- **Proposals.** 15 IDM rollouts of 4 s at 0.1 s: lateral offsets of −1, 0 and +1 m, times target speeds of 20, 40, 60, 80 and 100% of the speed limit. The limit comes from the map, or is 15 m/s where the map has none. The IDM uses a minimum gap of 1 m, a 1.5 s headway, 1.5 m/s² acceleration, 3 m/s² comfortable deceleration and an exponent of 10. The leader is the nearest vehicle overlapping the shifted lane ahead. A red light is a standing object at the start of its lane connector.
- **Forecasts.** Every vehicle within 80 m at constant velocity.
- **Score.** An at-fault collision or leaving the drivable area sets a proposal's score to zero. Otherwise the score is the weighted mean of progress (5), time to collision (5) and comfort (2). These are nuPlan's weights; following the report, speed limit compliance and nuPlan's making-progress multiplier are left out.
- **Plan.** The best proposal, unless it collides within 2 s; then an emergency brake. The plan is its positions at 0.5 to 3 s, which the executor tracks like any other system's plan.

**Simplifications and our own choices.**
- **Centerline.** At each fork, the successor in a route roadblock, else the straightest. There is no Dijkstra search over the route. Without a lane within 10 m, the planner brakes straight ahead at 3 m/s².
- **Rollouts.** Proposals follow the shifted centerline exactly; there is no LQR tracker or bicycle propagation. The offset blends linearly from the ego's own offset over 2 s. The IDM's braking is clipped at 6 m/s².
- **Forecasts.** The replays carry vehicle boxes only, so there are no pedestrians, cyclists or static objects. Velocities come from the last two observed frames, 0.5 s apart.
- **At fault.** A new overlap counts while the ego moves faster than 0.05 m/s, unless the other vehicle's centre is behind the ego's rear bumper. Overlaps already present at the start are ignored.
- **Drivable area.** A box corner that was inside at the start goes outside. The area is the lane, connector and intersection polygons, the same area the off-map metric uses.
- **Scoring left out.** There is no driving-direction multiplier.
- **Comfort.** Longitudinal acceleration within −4.05 to 2.4 m/s² and longitudinal jerk at most 4.13 m/s³, nuPlan's thresholds. There are no lateral or yaw terms.
- **Progress.** Progress is normalised by the best valid proposal's progress only when that exceeds 5 m; below that, every proposal gets 1.
- **Red lights.** A red light counts while the ego's rear bumper has not passed the connector's start, so a car stopped with its front over the line stays. The original ignores a red connector the ego is wholly within.
- **Ties.** Ties go to the first proposal: no offset, full target speed. When every proposal scores zero, that proposal is driven unless the emergency brake applies.
- **Emergency brake.** Any new overlap within 2 s while moving brakes the ego at 4.05 m/s² along the centerline.
- **Speed limits.** Boston has speed limits on 88 of 1,230 lanes and 139 of 1,789 connectors, and Singapore has none. So the 15 m/s default applies to most of both development cities.

**Checked on training data only.** Before this plan was written, the planner was run on Pittsburgh training part `pit0`: open loop on 60 clips, closed loop on 40, to find bugs. That led to four changes:
- the IDM exponent, from 4 to the report's 10;
- the score, which dropped speed limit compliance and a making-progress multiplier, following the report;
- the fallback, where braking whenever every proposal scored zero gave way to the report's emergency brake;
- the red-light rule, which had released a car stopped with its front over the line.

No development clip has been replayed with PDM-Closed.

**Las Vegas, for the record.** While writing the planner, a check of the speed-limit columns ran over all four maps, the Las Vegas map included: it counted how many of its lanes and connectors have a limit (all of them). No Las Vegas log was opened.

**Replays.** PDM-Closed with the pursuit tracker, as the round 9 draft names for P, and with H2, as R1 and G use, on both development sets (`experiments/v2_p3.py dev`). The planner is deterministic, so there is one replay per executor and set, and it stands for each seed in the pooled tables.

**Report.** `experiments/v2_p3.py report` prints the round 8 rows with the paired drive bootstrap for five pairs:
- P with pursuit against R0 and against R1;
- P with H2 against R1 and against G (lazy G's P5b replays);
- P with H2 against P with pursuit.

It writes `results/v2_p3_closed_{boston,singapore}.csv` and `results/v2_p3_fallbacks_{boston,singapore}.json`, which hold the shares of plans without a lane, with every proposal at zero and with the emergency brake. P's numbers are reported whatever they are. The planner is not tuned on them; a bug fix, if one is needed, is recorded here with the rerun. The round 9 plan settles, after these results, which executor P uses and whether C3 is confirmatory.

~~~bash
python -m experiments.v2_p3 dev "$BOS" boston 2 && python -m experiments.v2_p3 dev "$SGP" singapore 2
python -m experiments.v2_p3 report boston && python -m experiments.v2_p3 report singapore
~~~

### P3 results

Results: `results/v2_p3_closed_{boston,singapore}.csv` and `results/v2_p3_fallbacks_{boston,singapore}.json`. Values are pooled over seeds; P's single replay stands for each seed.

| Boston | Overlap | Off map | Mean error | Hold departure | Progress | Jerk RMS |
|---|---:|---:|---:|---:|---:|---:|
| R0 | 7.84% | 4.02% | 1.770 m | 1.68% | 26.13 m | 0.85 |
| R1 | 3.58% | 3.37% | 1.789 m | 0.93% | 25.96 m | 0.84 |
| G | 3.64% | 1.35% | 1.512 m | 0.93% | 26.49 m | 1.08 |
| P, pursuit | 7.72% | 4.52% | 5.335 m | 50.70% | 26.64 m | 2.16 |
| P, H2 | 6.48% | 7.72% | 4.868 m | 30.25% | 26.44 m | 2.51 |

| Singapore | Overlap | Off map | Mean error | Hold departure | Progress | Jerk RMS |
|---|---:|---:|---:|---:|---:|---:|
| R0 | 3.32% | 7.53% | 1.615 m | 1.81% | 23.62 m | 0.83 |
| R1 | 1.64% | 4.56% | 1.624 m | 1.53% | 23.52 m | 0.76 |
| G | 1.50% | 2.87% | 1.758 m | 1.50% | 24.09 m | 1.12 |
| P, pursuit | 2.67% | 6.43% | 6.599 m | 66.00% | 25.38 m | 2.02 |
| P, H2 | 2.46% | 14.19% | 6.110 m | 50.50% | 25.39 m | 2.47 |

Hold departure is the share of hold clips in which the ego moves 2 m or more.

**Replay error.** PDM-Closed is 3 to 5 m further from the logged drives than R0, R1 and G, in both cities and with both executors. Against R0, P with pursuit adds 3.57 m in Boston (3.24 to 3.89) and 4.98 m in Singapore (4.86 to 5.11). Against G, P with H2 adds 3.36 m and 4.35 m.

**Why.** PDM-Closed drives faster and farther than the logged drivers. Over the six seconds, P with pursuit travels 38.6 m in Boston against R0's 27.5 m (seed 17), and 42.7 m in Singapore against 23.6 m. Clips where P drives more than 20% farther than R0 carry 76% of its extra error in Boston and 93% in Singapore. Its IDM aims for the speed limit, or 15 m/s where the map has none, which is most of Boston and all of Singapore. It also departs from holds: the logged driver stays put, but nothing P sees tells it to wait in 51% (Boston) and 66% (Singapore) of those clips with pursuit. Progress is capped at the logged path's length, so driving faster hardly shows there (+0.5 to +1.9 m).

**Safety proxies.**
- **P with pursuit against R0**, its executor twin:
  - Boston: overlap −0.12 pp (−1.83 to +1.63) and off map +0.50 pp (−0.81 to +1.69), so no clear difference.
  - Singapore: lower on both, overlap −0.65 pp (−1.16 to −0.14) and off map −1.11 pp (−1.87 to −0.35).
- **P with pursuit against R1**: higher overlap in both cities, +4.14 pp (+2.53 to +5.71) in Boston and +1.04 pp (+0.61 to +1.45) in Singapore. Its off map is higher in Singapore, +1.87 pp (+1.16 to +2.57), and +1.15 pp (−0.04 to +2.23) in Boston.
- **P with H2 against R1 and G**: worse on overlap and off map in both cities. The largest gap is off map in Singapore: +9.63 pp against R1 and +11.32 pp against G.
- **H2 with P's plans.** H2 lowers P's error by 0.47 to 0.49 m, its hold departures by 15 to 20 pp, and its overlap by 1.25 pp in Boston. But it raises P's off map by 3.2 pp in Boston and 7.8 pp in Singapore. For R0's plans, H2 lowered off map. Why H2 drives P's faster plans off the map more often was not investigated.

**Fallbacks.**
- No lane: 0.2 to 0.35% of plans.
- Every proposal at zero: 2.4 to 3.3%.
- Emergency brake: 0.6 to 1.5%.

So the planner almost always plans from its own scored proposals.

**Reading.** On these replays, PDM-Closed is no rival on replay error. Its design, progress toward the speed limit and no notion of why a logged driver waits, is far from the logged behaviour that replay error measures. With pursuit, its overlap and map departure are close to R0's or lower, but its overlap is above R1's. This says nothing against PDM-Closed's closed-loop driving in nuPlan's own simulator, which scores progress and rules, not closeness to the log. As planned, P was not tuned on these results. A lower default speed or a hold rule might well narrow the error gap, but that would be tuning a baseline on development data.

**For the round 9 plan** (settled there, not here):
- **Executor.** Keep pursuit for P, as the draft says. H2 lowers P's error but more than doubles its map departure in Singapore.
- **C3.** Make it descriptive only. P is 3 to 5 m behind R1 on replay error in both development cities, so a confirmatory test of P against R1 on error would only confirm a known gap.

### P4 plan: hard samples

Written before any P4 replay or training run. The P3 results ended with a proposal to skip P4. P4 runs anyway, because G's Singapore error is 0.134 m above R1's (+0.095 to +0.172). It follows the v2 plan: replay G on the training pool, collect contacts, false departures and large errors, then reweight and retrain. G stays frozen (`results/v2_g_freeze.json`) unless the rule below picks a retrained model.

1. **Mine.**
   - **Replays.** G is replayed as lazy G (R0's planner below 2/3 m/s, the medoid of sixteen diffusion samples above, H2), for each seed. The sets are the six parts its models trained on: Boston `train0` to `train2` and Pittsburgh `pit0` to `pit2`. The parts `train3` and `pit3` choose the epoch and are not mined. Command: `experiments/v2_p4.py mine`.
   - **In-sample.** Both the diffusion models and R0's planner have trained on these drives, so the failures found here understate those on new drives. That is the price of mining only in the training pool.
   - **No gate check.** R0's check that its gate's drives differ from the set's is skipped in these replays. The check guards development results; it has no role here.
2. **Hard clips.** Each seed's hard clips come from that seed's replays only. A clip is hard if any of these holds, and it may hold several:
   - **contact:** an overlap with another vehicle;
   - **false departure:** a hold clip (logged ego slower than 0.5 m/s at the start and moving at most 0.5 m) in which the replayed ego moves 2 m or more;
   - **large error:** a mean error at or above the 90th percentile of that seed's six parts.
   
   `experiments/v2_p4.py hard` writes `artifacts/v2/p4_hard_{seed}.npz` and `results/v2_p4_hard.json`. The JSON holds the threshold and the counts by seed, part and kind. Below 2/3 m/s G plans with R0's planner, so false departures start in R0's plans, and retraining the diffusion model can change them only once the ego is moving. They are mined as the v2 plan says.
3. **Retrain.** D_route is retrained on recipe A3 from scratch. Seed, configuration, epochs, early stopping and validation parts are those of G's models, so only the training draws change: every training sample of a hard clip, at all seven ticks, appears k times. There are two candidates:
   - **W2:** k = 2;
   - **W4:** k = 4.
   
   Training runs on the GPU server with `experiments/v2_p4.py train W2|W4 SEED`. It writes `artifacts/v2/p4_{W2,W4}_{seed}.pt` and `results/v2_p4_train_{W2,W4}_{seed}.json`.
4. **Development replays.** Each candidate is planned exactly as G is, as lazy G with H2, with the new diffusion weights. It runs on both development sets for the three seeds, with `experiments/v2_p4.py dev`.
5. **Report.** `experiments/v2_p4.py report` gives the round 8 rows of each candidate against R1 and against G, using lazy G's P5b replays. It writes `results/v2_p4_closed_{boston,singapore}.csv`.
6. **Rule.** This is P2's rule, with G kept unless beaten by a margin:
   - **Qualify.** A candidate qualifies if, in both cities, against R1 and pooled over seeds:
     - the overlap estimate is at most +0.5 pp;
     - the map departure estimate is at most +0.5 pp;
     - the upper bound of hold departures is at most +1.5 pp.
   - **Replace.** The qualifying candidate with the lowest two-city mean error replaces G only if that mean is more than 0.005 m below G's (lazy G: 1.6350 m). Otherwise G stays.
   - **Record.** `experiments/v2_p4.py choose` writes `results/v2_p4_selection.json`. The record also holds each candidate's mean-error difference from G in each city, with its interval. So whether hard samples help in Singapore, where G is weakest, is visible whatever the decision.
7. **If a candidate replaces G.**
   - **Freeze.** It is frozen in a new file, `results/v2_g4_freeze.json`, before the round 9 plan is registered. G's freeze stays as P2's record.
   - **Latency.** It is not re-measured: the network, the sampler and the code are G's, and only the weights differ.

**A caveat stated in advance.** The training pool has no Singapore drives. Singapore development never trains anything, so every hard clip comes from Boston or Pittsburgh. Whether such samples close the Singapore gap is the open question P4 answers.

Local CMD (the maps as in earlier phases; `PIT` is the Pittsburgh map):

~~~bash
python -m experiments.v2_p4 mine "$BOS" "$PIT" 4 && python -m experiments.v2_p4 hard
~~~

GPU server, after copying `artifacts/v2/p4_hard_{17,37,73}.npz` there:

~~~bash
for s in 17 37 73; do python -m experiments.v2_p4 train W2 $s && python -m experiments.v2_p4 train W4 $s; done
~~~

Local CMD, after bringing the six models and their JSON files back:

~~~bash
python -m experiments.v2_p4 dev "$BOS" boston 3 && python -m experiments.v2_p4 dev "$SGP" singapore 3
python -m experiments.v2_p4 report boston && python -m experiments.v2_p4 report singapore && python -m experiments.v2_p4 choose
~~~

### P4 mining: done

`results/v2_p4_hard.json`. Each seed's G was replayed on the 13,769 clips of the six training parts.

| Seed | Hard clips | Contacts | False departures | Large errors (threshold) |
|---|---:|---:|---:|---:|
| 17 | 1,536 (11.2%) | 355 | 38 | 1,377 (≥ 3.44 m) |
| 37 | 1,558 (11.3%) | 369 | 37 | 1,377 (≥ 3.41 m) |
| 73 | 1,563 (11.4%) | 379 | 36 | 1,377 (≥ 3.62 m) |

Large errors make up most of the hard clips. Contacts touch 2.6 to 2.8% of the clips, and part of them are also large errors. False departures are rare, as expected with R0's planner below 2/3 m/s. The share of hard clips is similar in every part, Boston and Pittsburgh alike: 10.2 to 12.4%. The six training runs are recorded in `results/v2_p4_train_W{2,4}_{17,37,73}.json`.

### P4 decision: retain frozen G

Both candidates passed the three R1 checks in both cities. W2 reduced the equal-city mean by 0.002665 m, below the required improvement of more than 0.005 m. W4 increased it by 0.038622 m. The P2 freeze remains in effect for round 9.

| Planner | Boston (m) | Singapore (m) | Equal-city mean (m) |
|---|---:|---:|---:|
| G | 1.512100 | 1.757897 | 1.634999 |
| W2 | 1.539258 | 1.725409 | 1.632334 |
| W4 | 1.521758 | 1.825482 | 1.673620 |

Six-second non-reactive development replays used H2 and seeds 17, 37 and 73. Boston contributed 1,683 clips from 30 drives and Singapore 8,075 from 100. Each city counts equally. Differences below use the paired report before display rounding. Negative values favor the candidate.

| Candidate minus G | Boston difference [interval], m | Singapore difference [interval], m |
|---|---:|---:|
| W2 | +0.027158 [+0.003736, +0.051326] | -0.032489 [-0.047953, -0.016882] |
| W4 | +0.009658 [-0.027108, +0.046955] | +0.067585 [+0.048922, +0.087172] |

W2's Singapore gain was partly offset by its Boston loss. W4 had lower open-loop D16 ADE than W2 on train3/pit3 (0.4377 vs 0.4531 m), yet higher closed-loop error in Singapore. Both the evaluation mode and data changed, so this comparison cannot isolate the cause. The replay overlap metric measures simulated box overlap only.

See [Boston](../results/v2_p4_closed_boston.csv), [Singapore](../results/v2_p4_closed_singapore.csv) and the [selection record](../results/v2_p4_selection.json). Las Vegas was excluded from selection.
