# Ego trajectory prediction, planning and closed-loop replay

[![CI](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)](requirements.txt)
[![PyTorch 2.15 CPU](https://img.shields.io/badge/PyTorch-2.15%20CPU-EE4C2C)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-2EA44F)](LICENSE)

[中文介绍](docs/README.zh-CN.md) · [Overview](#overview) · [Planning results](#planning-results) · [Reacting traffic](#when-the-other-vehicles-react) · [Current system](#current-system) · [Perception](#perception-tracking-and-odometry) · [Deployment](#deployment) · [How a confirmation works](#how-a-confirmation-works) · [Reproduce](#reproduce) · [Experiment guide](docs/experiments.md) · [Changelog](CHANGELOG.md)

Predict **3 seconds of ego motion from 2 seconds of history** on nuScenes and nuPlan, then let a simulated car drive on those predictions for six seconds, replanning every 0.5 s. The project started as a forecasting study. It now covers planning, control, camera and LiDAR perception, tracking, LiDAR odometry and deployment in C++.

Its main results are **pre-registered tests**: the decision rule and the code are committed before the test data are scored. Results that did not hold up are reported next to those that did.

![Two replays of one clip: the pursuit tracker drives into a stopped queue, the MPC slows down behind it](figures/mpc.gif)

*One Las Vegas test clip, driven twice by the same planner.* The pursuit tracker (orange) runs into the queue after 4.8 s. The MPC (blue) slows down behind it. The clip was picked to show the difference; over all 19,941 test clips and three seeds, the MPC removed 2,107 overlaps and added 274. [About the clip](docs/replay_demo.md)

## Overview

| Area | What was built | Main result | Evidence |
|---|---|---|---|
| **Prediction** | Residual MLP on ego motion and the lead vehicle, trained on nuScenes | Displacement error **26.8%** below constant velocity on 9,258 nuPlan Mini windows | [External test](docs/experiment_report.md), weights frozen |
| **Planning** | Start experts behind a speed switch, per-seed calibration | Slow starts that drive off **+18.45 pp** in Singapore without retraining; replay error **−0.248 m** | Confirmed ([6b](docs/round6b.md), [6.5](docs/round65.md)) |
| **Control** | MPC that cannot leave a planned stop | Box overlap **3.79% → 1.97%** in Singapore, **7.00% → 3.94%** in Las Vegas | Confirmed twice ([8](docs/round8.md), [9](docs/round9.md)) |
| **Reacting traffic** | Other vehicles that brake for the ego car, by a car-following model, instead of replaying their logs | The MPC keeps its lead, overlap **3.50% → 0.62%**; 84% of its overlaps in recorded traffic came from vehicles that cannot react | Confirmed ([V7](v7/report.md)) |
| **Generative planning** | Route-conditioned diffusion planner on a scene Transformer | Replay error **0.151 m higher** than the confirmed planner's | Not confirmed ([9](docs/round9.md)) |
| **Perception** | Distance to each vehicle from camera masks and LiDAR points; lead vehicle for the predictor | Severe distance errors **11.4% → 7.3%**; the perceived lead vehicle moves the plan **0.036 m** towards the one made from annotations | Confirmed ([V4.4](v4/v44c2.md), [V4.5](v4/v45.md)) |
| **Detector fine-tuning** | YOLO26n-seg trained on 66,736 nuImages images with a third of each epoch at night, three seeds | Vehicles found at night **50.4% → 57.1%** on 81 unseen scenes, with fewer false ones | Not confirmed: the lower bound of the gain is +4.6 pp, and more than +5 was asked ([V6](v6/report.md)) |
| **Tracking and odometry** | Kalman tracker with ego-motion compensation, LiDAR odometry | Moving and parked vehicles told apart **2.4 pp** better; gross registration failures **16 → 5** | Confirmed ([V5.8](v5/v58.md), [V5.14](v5/v514.md)), offline only |
| **Deployment** | The diffusion planner as an ONNX graph in a C++17 program, and a Docker image without Python | Same plans to within **0.1 mm** and the same closed loop; one plan in **8.8 ms instead of 18.0 ms** | Equivalence rules held, the speed rule narrowly missed ([report](deploy/report.md), Chinese) |

*Replay error* is the mean distance to the recorded car over six seconds. *Box overlap* is the share of clips in which the simulated car's box touches another vehicle. *pp* means percentage points.

## Planning results

![Forest plot of the eight pre-registered planning comparisons with 95% intervals](figures/confirmations.png)

<details>
<summary>Table: question, test drives, primary outcome and guardrails of each round</summary>

| Round | Question | Sealed drives | Primary outcome (95% interval) | Verdict |
|---|---|---|---|---|
| [6a](docs/round6a.md) | Does the fixed switch recover slow-roll starts against the hard-negative expert? | 50 Boston | +6.35 pp reaching 2 m (+1.52 to +12.50); false departures +0.36 pp | **Confirmed** |
| [6b](docs/round6b.md) | Does the same rule transfer to Singapore without retraining? | 50 Singapore | +18.45 pp (+10.91 to +27.01); false departures +0.73 pp | **Confirmed** |
| [6.5](docs/round65.md) | Does per-seed calibration of the base model lower replay error? | 50 Singapore | −0.248 m (−0.264 to −0.232); all 50 drives lower | **Confirmed** |
| [7](docs/round7.md) | Does a PPO residual on the plan lower replay error? | 70 Singapore | −0.002 m (−0.012 to +0.007) | Not confirmed |
| [8 C1](docs/round8.md) | Does a hold-rule MPC executor reduce box overlap? | last 70 Singapore | −1.82 pp (−2.10 to −1.54); every guardrail held | **Confirmed** |
| [8 C3](docs/round8.md) | Does the calibrated switch beat the distilled student on replay error? | last 70 Singapore | −0.145 m (−0.190 to −0.100), but overlap +0.58 pp, past its 0.5 pp guardrail | Rejected |
| [9 C1](docs/round9.md) | Does the hold-rule MPC reduce box overlap in Las Vegas too? | 100 Las Vegas | −3.06 pp (−3.34 to −2.78); every guardrail held | **Confirmed** |
| [9 C2](docs/round9.md) | Does a diffusion planner lower replay error against the confirmed system? | 100 Las Vegas | +0.151 m (+0.128 to +0.176); guardrails held | Not confirmed |

</details>

Each interval is a paired bootstrap over drives (5,000 draws) of the difference averaged over seeds 17, 37 and 73. A verdict needs the primary interval to clear its threshold **and** every guardrail (false departures, map departure, overlap, error) to hold. The numbers come straight from [results/](results/). For rounds 6.5 to 9, an independent recomputation from the raw replay outputs matched every reported digit. Round 7 also stopped an MPC executor in development because it pulled held vehicles away from their stops; round 8 fixed that with the hold rule.

## When the other vehicles react

Up to round 9 the other vehicles replay their recordings. When the simulated car is slower than the recorded one, the vehicle behind drives into it, and that counts as an overlap. [V7](v7/report.md) (in Chinese) repeats the comparison with vehicles that brake, by the IDM car-following model, when the ego car or a held-up vehicle blocks their recorded path. The rules, the code and the 50 Las Vegas drives were fixed before any of these drives was opened.

![One clip twice: a recorded vehicle drives through the ego car from behind, a reacting one slows down](figures/reacting.gif)

*One test clip, driven twice by the same system, R1.* Above, the vehicle behind follows its recording and drives through the ego car after 4.4 s. Below, both vehicles behind slow down. The clip was picked to show the difference; over all 10,763 clips and three seeds, reactions removed 1,078 of R1's 1,274 overlaps and added 4. [About the clip](docs/replay_demo.md#traffic-that-reacts)

![Share of clips with an overlap for four systems in recorded and in reacting traffic, and the differences between systems with 95% intervals](figures/v7_reacting.png)

| Question | Result (95% interval) | Verdict |
|---|---|---|
| Does the MPC still overlap less than the pursuit tracker? | −2.88 pp (−3.30 to −2.50), 3.50% to 0.62%; every guardrail held | **Confirmed** |
| Does recorded traffic put PDM-Closed, a rule-based planner, and R1 in the wrong order? | PDM-Closed minus R1: −1.13 pp (−1.57 to −0.69) in recorded traffic, +0.88 pp (+0.58 to +1.19) in reacting traffic | **Confirmed** |
| Do more than half of R1's overlaps in recorded traffic come from vehicles that cannot react? | 3.95% falls to 0.62%, by 84% | **Confirmed** |

- **What goes away is contact from beside and behind,** 3.29% to 0.03% for R1. Contact with a vehicle ahead stays, 0.65% to 0.59%, and that is the planner's own doing.
- **PDM-Closed gained from driving fast.** It covers 27.3 m in six seconds, the recorded car 23.7 m and R1 22.2 m, so little catches up with it. This is a simplified reimplementation from the paper.
- **Some of the avoided contacts cost hard braking.** In 2.36% of R1's clips another vehicle brakes harder than 4 m/s². With those counted as well, a sum added after the verdicts, R1 still has the fewest bad clips: 2.87%, against 3.45% for PDM-Closed and 5.73% for the pursuit tracker.

## Current system

```mermaid
flowchart TB
    obs["Observed 2 s: 5 ego poses, nearby vehicles, HD map"] --> base["Base forecaster, calibrated per seed (6.5)"]
    base --> gate{"Start gate open?"}
    gate -- "no" --> plan
    gate -- "yes, below 0.1 m/s" --> hard["Hard-negative start expert"]
    gate -- "yes, 0.1 m/s or more" --> weighted["Probability-weighted start expert"]
    hard --> plan["3 s plan, 6 positions"]
    weighted --> plan
    plan --> exec["Executor: hold-rule MPC (R1) or pure pursuit (R0)"]
    exec --> sim["10 Hz kinematic bicycle, replan every 0.5 s"]
    sim -. "next observation" .-> obs
```

Three systems were compared on the last 70 Singapore drives (5,377 clips, three seeds). The table is descriptive: only R1 against R0 and R0 against S were registered comparisons.

| System | Replay mean error | Box overlap | Off map | First contact with a vehicle ahead | Replay time |
|---|---:|---:|---:|---:|---:|
| **S** · distilled student, one policy learned from a [three-policy teacher](docs/distill.md) | 1.806 m | 3.21% | 10.28% | 1.78% | 0.9× |
| **R0** · calibrated fixed switch, pure pursuit tracker | **1.661 m** | 3.79% | 7.30% | 2.10% | 1.0× |
| **R1** · R0 planner with the [hold-rule MPC](src/models/mpc_hold.py) (candidate H2) | 1.677 m | **1.97%** | **4.51%** | **0.55%** | 7.1× |

R1 is the confirmed choice for contacts, in Singapore, in [Las Vegas](docs/round9.md) and among [vehicles that react](#when-the-other-vehicles-react). R0 has less replay error than the student, but the registered comparison failed on overlap, so the **distilled student stays the reference policy**. The hold-rule MPC keeps the car stopped while the plan holds, and leaves vehicles ahead that are faster than the ego out of its contact cost. [Scores](results/round8_confirm_scores.csv) · [Contacts](results/round8_confirm_contacts.csv)

## Perception, tracking and odometry

The planning rounds use annotated vehicles. These tests ask how much of that sensors can supply. They run offline on nuScenes keyframes, with YOLO26n-seg masks from the cameras and points from the LiDAR. Rules and code were again committed before the test scenes were scored. The linked reports are in Chinese.

| Round | Question | Test scenes | Primary outcome (95% interval) | Verdict |
|---|---|---|---|---|
| [V4.4](v4/v44c2.md) | Does skipping see-through occluders, such as wire fences, reduce severe distance errors? | 60 | −4.1 pp (−6.7 to −2.1), 11.4% to 7.3%; coverage +3.0 pp | **Confirmed** |
| [V4.5](v4/v45.md) | Does a perceived lead vehicle bring the plan closer to the one made from the annotated vehicle? | 60 | −0.036 m (−0.060 to −0.016) | **Confirmed** |
| [V5.8](v5/v58.md) | Does tracking over several frames tell moving from parked vehicles better than two frames? | 75 | +2.4 pp balanced accuracy (+0.9 to +4.4) | **Confirmed** |
| [V5.8](v5/v58.md) | Can LiDAR odometry replace the reference poses for that? | 75 | −1.0 pp (−2.4 to +0.1), within the 3 pp margin | **Confirmed** |
| [V5.9](v5/v59.md) | Does a failure check with a heading retry prevent gross registration failures? | 85 | −0.45 pp (−0.92 to −0.09), 35 to 20 | **Confirmed** |
| [V5.10, V5.11](v5/v59.md) | Does removing vehicle points make registration more accurate? | 85 | all vehicles −0.2 mm (−1.9 to +1.6), moving ones −0.7 mm (−2.3 to +0.1) | Not confirmed |
| [V5.13](v5/v513.md) | Does tracking on 20 Hz sweeps prevent gross failures? | 159 | −0.37 pp (−0.95 to +0.02), 29 to 6 | Not confirmed |
| [V5.14](v5/v514.md) | Does starting from the last motion, with a check on elevated points, prevent them? | 191 | −0.15 pp (−0.26 to −0.05), 16 to 5 | **Confirmed** |
| [V6](v6/report.md) | Does fine-tuning the detector on nuImages find at least 5 pp more of the vehicles at night? | 81 night, 85 day | +6.7 pp (+4.6 to +9.0), 50.4% to 57.1%; all three guardrails held | Not confirmed |

Intervals resample whole scenes (10,000 draws). A severe distance error exceeds both 1.5 m and 15% of the distance. A gross registration failure is off by more than 0.5 m or 1° between two keyframes, half a second apart.

- **Where it helps.** On windows with a lead vehicle, the perceived one recovers 85% of the accuracy that the annotated one adds (descriptive). The effect on plans repeated on the 75 scenes of V5.8.
- **Night is harder.** On the test scenes of V6 the detector in use finds 50% of the vehicles at night, against 59% by day. The fine-tuned one finds more at night and reports fewer false vehicles day and night, but its gain missed the limit set beforehand, so it does not replace the present one. A larger input image without training made the night worse.
- **Where it does not help.** The odometry can fail for several frames at the start of a scene and gives no warning, so it is not connected to localization.
- **A vision-language model added little.** Qwen3-VL-2B answered 219 of 251 image questions correctly, against 217 for always giving each question's most common answer ([V4.3](v4/v43d_v44a.md)). Asked for boxes, it gave a usable answer for 30 of 72 images ([V5.7](v5/v57.md)).

## Deployment

In PyTorch, the diffusion planner of round 9 spends 17.5 of the 18.5 ms of a planning call in its network. [deploy/](deploy/README.md) exports that network to ONNX, rewrites the graph for one scene at a time and runs it from a C++17 library. The measurements and pass rules were [committed first](deploy/plan.md).

![Median planning time of PyTorch, the exported graph, the rewritten graph and the C++ program with 1, 2 and 4 threads](figures/deploy_latency.png)

| Question | Data | Result | Verdict |
|---|---|---|---|
| Are the plans the same? | 6,000 scenes | All 16 sampled plans within 0.061 mm, always the same choice | **Holds** |
| Is the closed loop the same? | 9,758 development clips, three seeds | Mean error 0.007 mm apart; no clip changes its overlap or map departure | **Holds** |
| Does C++ take at most half the time in each of five rounds? | 500 scenes, two threads | 18.0 to 8.8 ms, ratios 0.486 to 0.525 | Missed in one round |
| Does it run without Python? | Docker image of 110 MB, 200 random scenes | Within 0.004 mm of PyTorch, always the same choice | **Holds** |

- **The graph brought the speed, not the language.** Exported as it stands, the model runs 1.3 times as fast as in PyTorch. Rewritten without masks and repeated work, it runs twice as fast. Calling it from C++ saves another 4%.
- **One scene at a time.** The times are from one laptop CPU. Offline replays, which plan hundreds of scenes in a batch, did not get shorter.

## How a confirmation works

```mermaid
flowchart TB
    subgraph before["Fixed before the sealed drives are scored"]
        direction LR
        plan["Plan<br/>docs/roundN_plan.md"] --> dev["Development<br/>development drives only"] --> sel["Selection<br/>results/roundN_selection.json"] --> lock["Lock<br/>hashes of plan, code,<br/>models, map, environment"]
    end
    subgraph after["Run once on the sealed drives"]
        direction LR
        ingest["Ingest<br/>refuses without the public lock"] --> replay["Replay 3 seeds<br/>refuses on any mismatch"] --> report["Report<br/>criteria applied once"] --> check["Independent<br/>recomputation"]
    end
    before --> after
```

Every step leaves a committed record, so the order can be checked from git history alone:

~~~bash
python -m experiments.verify_locks    # rounds 6a to 8
python -m round9.verify               # round 9
~~~

For each round this confirms that the plan, selection, lock, ingestion and decision were committed in that order (round 6b ingested its drives before the lock, as its protocol specified, and scored them after), and that every hashed code file and protocol text, 78 to 282 per round, matches the file committed with the lock. No data is needed. The test suite also fails if code that a confirmed round depends on is edited later. [Details](docs/reproduce.md#1-data-free-audit)

## Background

Four questions that shaped the system. Each opens to the numbers behind it.

### How does a forecast become a drive?

A forecast is turned into candidate paths, one is selected, and a simulated car follows it and replans every 0.5 s. Generating a useful path and choosing it proved to be separate problems.

<details>
<summary>The stages, and a clip where the best path lost</summary>

| Stage | Implementation | Evidence |
|---|---|---|
| Forecast | Five observed poses, the actual time gaps and a candidate lead vehicle form 21 features. A NumPy MLP predicts corrections to six constant-velocity positions. | [Model and splits](docs/experiment_report.md) |
| Generate and rank | PyTorch decoders produce several paths. Lane proposals, supervised ranking, behavior cloning and PPO selection are compared. | [Ranking](docs/ranking.md) · [Map proposals](docs/route_bank.md) · [PPO](docs/ppo.md) |
| Execute | Replan every 0.5 s. A 10 Hz kinematic bicycle follows the plan with a speed controller and pure pursuit steering, or with an MPC. Other vehicles follow their recorded tracks. | [Replay protocol](docs/closed_loop.md) |
| Diagnose | Compare candidate coverage, the selected path, controller commands and the simulated motion, across seeds 17, 37 and 73. | [Bottlenecks](docs/bottleneck.md) · [Prediction vs control](docs/history56.md) |

![The highest-scored path stays still while the recorded ego moves about 3.5 m](figures/multimodal.png)

*Pittsburgh development example, seed 17.* The model gave 63.8% of its score to staying almost still, while its third choice followed the real start. [Inspect the four candidates](docs/multimodal.md)

</details>

### What transfers across datasets?

The MLP trained on nuScenes keeps its lead over constant velocity on nuPlan with frozen weights. Fine-tuning on the new data costs accuracy on the old.

<details>
<summary>Errors on both datasets</summary>

The source model uses 20,468 training windows from 680 nuScenes Trainval scenes; a custom split reserves 170 complete scenes. The external nuPlan Mini evaluation covers 11 inferred drive groups. Windows can overlap.

| Evaluation | Windows | Constant velocity ADE / FDE | Frozen MLP ADE / FDE |
|---|---:|---:|---:|
| nuScenes validation | 5,088 | 1.218 / 2.656 m | **0.808 / 1.850 m** |
| nuPlan Mini external | 9,258 | 0.753 / 1.660 m | **0.552 / 1.283 m** |

ADE averages the six position errors and FDE takes the last one, averaged over three seeds. Compare within a row, because traffic mix and vehicle categories differ between datasets. [Per-seed results](results/metrics.csv)

Later [supervised adaptation](docs/joint.md) used Pittsburgh labels. Sequential fine-tuning cut Pittsburgh test ADE by 20.19% but raised nuScenes validation ADE by 31.44%; mixed batches gave −16.77% and +2.13%. The [multi-city study](docs/multicity.md) holds out Boston drives, but Boston was also seen during upstream training.

</details>

### Why does a stopped car stay stopped?

On Boston development logs the start gate often opened but the car barely moved: in 132 early-triggered failures the median forecast after one second was only **2.3 cm forward** ([diagnosis](docs/history56.md)). A [start expert](docs/history57.md) now predicts when the car will move off and how hard it will accelerate, and integrates that into a path.

![Boston start replay comparing a weighted expert and the base gate](figures/boston.gif)

*Selected Boston development clip, seed 17.* The weighted start expert (mint) moves off while the base gate (pink) stays near the origin. Mean position error over six seconds is **0.56 m vs 3.08 m** in this clip. [Download MP4](figures/boston.mp4) · [Reading the replay](docs/replay_demo.md)

<details>
<summary>How the speed switch between two experts was chosen</summary>

The [fixed switch](docs/history59.md) uses the hard-negative expert below 0.1 m/s and the probability-weighted expert at or above it while the gate is open.

| Boston development policy | Near rest | Slow roll | False departure | 6 s mean error |
|---|---:|---:|---:|---:|
| [Hard negatives](docs/history58.md) | 44.84% | 61.90% | **1.12%** | **1.9881 m** |
| [Probability weighting](docs/history57.md) | **45.24%** | **79.37%** | 2.24% | 1.9900 m |
| [Fixed switch](docs/history59.md) | 44.44% | **79.37%** | 1.68% | 1.9902 m |

Start rates count clips that reach 2 m among 84 near-rest and 21 slow-roll recorded starts. False departure counts the same event among 357 recorded holds. Mean error covers all 1,683 clips from 30 drives. This table chose the switch; rounds 6a and 6b then tested it on sealed drives.

</details>

### Does the diffusion planner need a better scene encoder?

Temporal attention over the vehicle histories lowered replay error on development drives by about 6 cm, but map departures rose in Boston. Choosing among the sampled plans with a finer map cost then brought departures below where they started, in both cities. Attention from vehicles to lanes added nothing. No sealed drives were used, so this is exploratory, and the locked planner was not replaced.

<details>
<summary>Five variants on 9,758 development clips</summary>

| Vehicle histories | Boston error | Boston off map | Singapore error | Singapore off map |
|---|---:|---:|---:|---:|
| Five frames flattened | 1.552 m | 1.29% | 1.772 m | 3.10% |
| Average over frames | 1.510 m | 1.37% | 1.727 m | 2.70% |
| [Temporal attention](docs/v34_off_map.md) | 1.495 m | 1.60% | 1.710 m | 2.53% |
| [Temporal and vehicle-to-lane attention](docs/v39e.md) | 1.520 m | 1.49% | 1.709 m | 2.44% |
| [Temporal attention, plans reranked](docs/v38i.md) | **1.487 m** | **1.15%** | **1.699 m** | **1.54%** |

Against flattened frames, temporal attention lowered the error by 5.7 cm in Boston and 6.2 cm in Singapore. A plain average over frames gave most of that. Reranking scores the 16 sampled plans by map and overlap costs. It gains another centimetre and cuts map departures by 28% in Boston and 39% in Singapore.

</details>

## Reproduce

### Data-free checks

From the repository root with Python 3.13. On CPU-only Linux, install PyTorch first as noted in [requirements.txt](requirements.txt).

~~~bash
python -m venv .venv && source .venv/bin/activate    # Windows CMD: .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m unittest discover -s tests     # data-free tests, as in CI
python -m unittest discover -s v4        # the same for perception
python -m unittest discover -s v5        # and for tracking and odometry
python -m unittest discover -s v6 -t .   # and for the night detector
python -m unittest discover -s v7 -t .   # and for the reacting traffic
python -m experiments.figures            # transfer and failure-case figures from bundled tables
python -m round9.confirmations           # figures/confirmations.png from the confirmation tables
python -m experiments.verify_locks       # order and fingerprints of rounds 6a to 8
python -m round9.verify                  # the same for round 9
~~~

[CI](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml) runs the tests on Ubuntu with Python 3.13 and CPU PyTorch for every push and pull request. No logs, maps, weights or GPU are needed. A [second workflow](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/deploy.yml) builds the C++ planner on Linux, on Windows and in Docker and compares it with PyTorch; its commands are in [deploy/README.md](deploy/README.md).

### Reproduce the frozen transfer result

Get [nuScenes v1.0-trainval metadata](https://www.nuscenes.org/nuscenes) and [nuPlan v1.1 Mini](https://www.nuscenes.org/nuplan) under their terms. Pass the folder that contains `sample.json` and the folder with the 64 Mini `.db` files. No camera, lidar or maps are needed.

~~~bash
python -m experiments.train /path/to/v1.0-trainval
python -m src.datasets.nuplan /path/to/data/cache/mini
python -m experiments.evaluate
~~~

Compare `artifacts/metrics.csv` with [results/metrics.csv](results/metrics.csv). The scripts check release-specific counts and source metrics.

### Replay chain and confirmations

The replay studies need the nuPlan v1.1 Train archives for Pittsburgh (30.6 GB), Boston (38.2 GB) and Singapore (35.0 GB) and three maps. The scripts read the zip archives directly. **[docs/reproduce.md](docs/reproduce.md)** gives the pinned environment, the expected folder layout, path variables for CMD and Bash, the order of the stages, and the commands of every round. Round 9 also reads 100 Las Vegas drives (153.7 GB packed), and V7 another 50 (82.9 GB). With the Boston caches prepared, the start expert can also be trained and replayed [from YAML](docs/start_cli.md):

~~~bash
python train.py --config configs/start_expert.yaml
python evaluate.py --config configs/boston.yaml --map /path/to/us-ma-boston/9.12.1817/map.gpkg
~~~

The perception and odometry tests need nuScenes v1.0-trainval keyframes and LiDAR archives. Their commands are in [v4/README.md](v4/README.md) and [v5/README.md](v5/README.md). The night detector also needs nuImages and a GPU for the training ([v6/report.md](v6/report.md)).

## Limitations

- **Simple traffic.** In rounds 6a to 9 the other vehicles follow their logs and cannot react to the ego. In V7 they brake for what blocks their path, but they do not change lanes or give way early. There are no pedestrians or cyclists. Box overlap and first contact are simulation proxies with no fault assignment, not collisions.
- **Annotated inputs.** Vehicles and maps are ground truth in every closed-loop round. Perceived lead vehicles were tested in open loop only.
- **Seeds share clips.** The three seeds replay the same clips, so the intervals resample drives, not seeds.
- **Data used up.** All 340 Singapore drives have served as development or sealed test data, and so have 160 Las Vegas drives. A new confirmation needs drives that no earlier step has touched. The other 409 reserve drives of the Las Vegas split are still unopened. The nuScenes scenes of the V4 to V6 tests are used up as well, and none of the annotated night scenes is left for a new test.
- **Las Vegas is not an unseen city.** Two early studies had used 25 of its drives, from nuPlan Mini. Round 9 and V7 excluded them, and none of their systems was trained on Las Vegas logs. V7's drives were new, but round 9 had already tested in this city.
- **Cost.** The hold-rule MPC takes about seven times the replay time of the pursuit tracker.
- **Custom splits.** All splits are custom splits within nuPlan Train and Mini. The numbers are not comparable with the official nuPlan planning benchmark.

## Status and next steps

**December 2026.** Rounds 6a to 9 are reported and both lock audits pass. The LiDAR odometry line is closed with V5.14, the diffusion planner runs from C++, V6 has tested a detector fine-tuned for the night, and V7 has repeated the main planning comparison among vehicles that react. See the [changelog](CHANGELOG.md). Open directions, each of which would need a new plan and lock:

- **Contacts ahead and missed starts.** Among vehicles that react, 95% of R1's remaining overlaps are with a vehicle ahead, and in only 40% of the near-rest starts does it cover 2 m within six seconds.
- **Faster MPC.** Bring the hold-rule MPC's replay cost closer to the pursuit tracker's, then confirm that its gains hold.
- **A better generative planner.** The diffusion planner lost most where the logged car [kept its speed](docs/round9.md#where-gs-extra-error-arises). V3's [best variant](docs/v38i.md) has less error and fewer map departures on development drives. The Las Vegas split keeps 409 drives for a new test.

New work goes into new modules. Files fingerprinted by a lock stay as they are, and the tests fail if their code changes.

## Repository

| Path | Contents |
|---|---|
| [src/](src/) | `datasets` log readers · `features` motion, map, traffic and start features · `models` forecasters, start experts, PPO, MPC, diffusion planner · `simulation` executors and replay · `evaluation` metrics · `training` and `visualization` for the YAML CLI |
| [experiments/](experiments/) | 194 scripts, one or more per study: preparation, training, replay, locks and reports |
| [configs/](configs/) | YAML for the defaults, the start expert, Boston replay and the Singapore protocol |
| [round9/](round9/) · [tools/](tools/) | Round 9: scoring, independent recomputation, history audit and figures · split, lock and ingestion |
| [v3/](v3/) · [v39/](v39/) · [v3_reports/](v3_reports/) | Encoders for the diffusion planner and their development studies |
| [v7/](v7/) | Traffic that reacts: car-following vehicles, replay, scoring, independent recheck, report and figures |
| [v4/](v4/) · [v5/](v5/) · [v6/](v6/) | Camera and LiDAR perception · tracking and LiDAR odometry · fine-tuning the detector for the night, each with its reports and tests |
| [deploy/](deploy/) | The diffusion planner outside Python: ONNX export, C++ library and program, Dockerfile, plan and report |
| [tests/](tests/) | 122 data-free test modules; `v4` to `v7`, `storage` and `deploy` hold 33 more. CI runs them all |
| [docs/](docs/experiments.md) | About 100 reports, plans and protocols, indexed in the [experiment guide](docs/experiments.md) |
| [results/](results/) · [figures/](figures/) | Reference tables, lock records and figures |

## Acknowledgements and license

The experiments use [nuScenes](https://www.nuscenes.org/nuscenes) and [nuImages](https://www.nuscenes.org/nuimages) (Caesar et al., CVPR 2020) and [nuPlan](https://www.nuscenes.org/nuplan) (Caesar et al., arXiv:2106.11810). The datasets are not included and are distributed under their own terms, which may also apply to the derived tables and figures here. V4 to V6 use Ultralytics YOLO26n-seg, and V4 and V5 also Qwen3-VL-2B. Their weights are not included either, nor are those that V6 fine-tuned on nuImages. The code is released under the [MIT License](LICENSE).
