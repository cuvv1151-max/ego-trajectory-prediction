# Ego trajectory prediction and closed-loop replay

[![CI](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)](requirements.txt)
[![PyTorch 2.15 CPU](https://img.shields.io/badge/PyTorch-2.15%20CPU-EE4C2C)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-2EA44F)](LICENSE)

[中文介绍](docs/README.zh-CN.md) · [Results](#results-at-a-glance) · [Current system](#current-system) · [How a confirmation works](#how-a-confirmation-works) · [Reproduce](#reproduce) · [Experiment guide](docs/experiments.md) · [Changelog](CHANGELOG.md)

Predict **3 seconds of ego motion from 2 seconds of history** on nuScenes and nuPlan, then let a simulated car drive on those predictions for six seconds, replanning every 0.5 s. The project started as a forecasting study. It became a series of **pre-registered experiments**: each question is decided on drives that stay sealed until the decision rule, code and models are locked.

- **Transfer.** A residual MLP trained only on nuScenes cut displacement error by **26.8%** against constant velocity on 9,258 nuPlan Mini windows, with weights frozen.
- **Starting from rest.** A fixed speed switch between two start experts was confirmed on 50 Boston test drives and again on 50 Singapore drives without retraining.
- **Calibration.** Recalibrating each seed's base model lowered replay error by **0.248 m** on 50 sealed Singapore drives. Every drive improved.
- **Contacts.** An MPC executor that cannot leave a planned stop cut box overlap from **3.79% to 1.97%** on the last 70 untouched Singapore drives, and again from **7.00% to 3.94%** on 100 sealed Las Vegas drives.
- **A generative planner.** A diffusion planner on the same MPC did not beat the confirmed planner in Las Vegas: replay error rose by **0.151 m**.

![Boston start replay comparing a weighted expert and the base gate](figures/boston.gif)

*Selected Boston development clip, seed 17.* The weighted start expert (mint) moves off while the base gate (pink) stays near the origin. Mean position error over six seconds is **0.56 m vs 3.08 m** in this clip. [Download MP4](figures/boston.mp4) · [Reading the replay](docs/replay_demo.md)

## Results at a glance

![Forest plot of the six pre-registered confirmations with 95% intervals](figures/rounds.png)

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

Each interval is a paired bootstrap over drives (5,000 draws) of the difference averaged over seeds 17, 37 and 73. A verdict needs the primary interval to clear its threshold **and** every guardrail (false departures, map departure, overlap, error) to hold. The numbers come straight from [results/](results/). The plot covers rounds 6a to 8. For rounds 6.5 to 9, an independent recomputation from the raw replay outputs matched every reported digit. Round 7 also stopped an MPC executor in development because it pulled held vehicles away from their stops; round 8 fixed that with the hold rule.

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

R1 is the confirmed choice for contacts, in Singapore and again in [Las Vegas](docs/round9.md). R0 has less replay error than the student, but the registered comparison failed on overlap, so the **distilled student stays the reference policy**. The hold-rule MPC keeps the car stopped while the plan holds, and leaves vehicles ahead that are faster than the ego out of its contact cost. [Scores](results/round8_confirm_scores.csv) · [Contacts](results/round8_confirm_contacts.csv)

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
python -m experiments.verify_locks
~~~

For each round this confirms that the plan, selection, lock, ingestion and decision were committed in that order (round 6b ingested its drives before the lock, as its protocol specified, and scored them after), and that all 78 to 99 hashed code files and protocol texts match the files committed with the lock. No data is needed. The test suite also fails if code that a confirmed round depends on is edited later. [Details](docs/reproduce.md#1-data-free-audit)

## Background

### From prediction to replay

| Stage | Implementation | Evidence |
|---|---|---|
| Forecast | Five observed poses, the actual time gaps and a candidate lead vehicle form 21 features. A NumPy MLP predicts corrections to six constant-velocity positions. | [Model and splits](docs/experiment_report.md) |
| Generate and rank | PyTorch decoders produce several paths. Lane proposals, supervised ranking, behavior cloning and PPO selection are compared. | [Ranking](docs/ranking.md) · [Map proposals](docs/route_bank.md) · [PPO](docs/ppo.md) |
| Execute | Replan every 0.5 s. A 10 Hz kinematic bicycle follows the plan with a speed controller and pure pursuit steering, or with an MPC. Other vehicles follow their recorded tracks. | [Replay protocol](docs/closed_loop.md) |
| Diagnose | Compare candidate coverage, the selected path, controller commands and the simulated motion, across seeds 17, 37 and 73. | [Bottlenecks](docs/bottleneck.md) · [Prediction vs control](docs/history56.md) |

![The highest-scored path stays still while the recorded ego moves about 3.5 m](figures/multimodal.png)

*Pittsburgh development example, seed 17.* The model gave 63.8% of its score to staying almost still, while its third choice followed the real start. Generating a useful path and choosing it are separate problems. [Inspect the four candidates](docs/multimodal.md)

### What transfers across datasets?

The source model uses 20,468 training windows from 680 nuScenes Trainval scenes; a custom split reserves 170 complete scenes. The external nuPlan Mini evaluation covers 11 inferred drive groups. Windows can overlap.

| Evaluation | Windows | Constant velocity ADE / FDE | Frozen MLP ADE / FDE |
|---|---:|---:|---:|
| nuScenes validation | 5,088 | 1.218 / 2.656 m | **0.808 / 1.850 m** |
| nuPlan Mini external | 9,258 | 0.753 / 1.660 m | **0.552 / 1.283 m** |

ADE averages the six position errors and FDE takes the last one, averaged over three seeds. Compare within a row, because traffic mix and vehicle categories differ between datasets. [Per-seed results](results/metrics.csv)

Later [supervised adaptation](docs/joint.md) used Pittsburgh labels. Sequential fine-tuning cut Pittsburgh test ADE by 20.19% but raised nuScenes validation ADE by 31.44%; mixed batches gave −16.77% and +2.13%. The [multi-city study](docs/multicity.md) holds out Boston drives, but Boston was also seen during upstream training.

### Why does a stopped car stay stopped?

On Boston development logs the start gate often opened but the car barely moved. In 132 early-triggered failures the median forecast after one second was only **2.3 cm forward**. [Diagnosis](docs/history56.md)

A [start expert](docs/history57.md) predicts when the car will move off and how hard it will accelerate, then integrates that into a forward path. The [fixed switch](docs/history59.md) uses the hard-negative expert below 0.1 m/s and the probability-weighted expert at or above it while the gate is open.

| Boston development policy | Near rest | Slow roll | False departure | 6 s mean error |
|---|---:|---:|---:|---:|
| [Hard negatives](docs/history58.md) | 44.84% | 61.90% | **1.12%** | **1.9881 m** |
| [Probability weighting](docs/history57.md) | **45.24%** | **79.37%** | 2.24% | 1.9900 m |
| [Fixed switch](docs/history59.md) | 44.44% | **79.37%** | 1.68% | 1.9902 m |

Start rates count clips that reach 2 m among 84 near-rest and 21 slow-roll recorded starts. False departure counts the same event among 357 recorded holds. Mean error covers all 1,683 clips from 30 drives. This table chose the switch; rounds 6a and 6b then tested it on sealed drives.

## Reproduce

### Data-free checks

From the repository root with Python 3.13. On CPU-only Linux, install PyTorch first as noted in [requirements.txt](requirements.txt).

~~~bash
python -m venv .venv && source .venv/bin/activate    # Windows CMD: .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m unittest discover -s tests     # data-free tests, as in CI
python -m experiments.figures            # transfer and failure-case figures from bundled tables
python -m experiments.plot_rounds        # figures/rounds.png from the confirmation tables
python -m experiments.verify_locks       # order and fingerprints of every confirmation
~~~

[CI](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml) runs the tests on Ubuntu with Python 3.13 and CPU PyTorch for every push and pull request. No logs, maps, weights or GPU are needed.

### Reproduce the frozen transfer result

Get [nuScenes v1.0-trainval metadata](https://www.nuscenes.org/nuscenes) and [nuPlan v1.1 Mini](https://www.nuscenes.org/nuplan) under their terms. Pass the folder that contains `sample.json` and the folder with the 64 Mini `.db` files. No camera, lidar or maps are needed.

~~~bash
python -m experiments.train /path/to/v1.0-trainval
python -m src.datasets.nuplan /path/to/data/cache/mini
python -m experiments.evaluate
~~~

Compare `artifacts/metrics.csv` with [results/metrics.csv](results/metrics.csv). The scripts check release-specific counts and source metrics.

### Replay chain and confirmations

The replay studies need the nuPlan v1.1 Train archives for Pittsburgh (30.6 GB), Boston (38.2 GB) and Singapore (35.0 GB) and three maps. The scripts read the zip archives directly. **[docs/reproduce.md](docs/reproduce.md)** gives the pinned environment, the expected folder layout, path variables for CMD and Bash, the order of the stages, and the full command sequence for rounds 6a to 8. With the Boston caches prepared, the start expert can also be trained and replayed [from YAML](docs/start_cli.md):

~~~bash
python train.py --config configs/start_expert.yaml
python evaluate.py --config configs/boston.yaml --map /path/to/us-ma-boston/9.12.1817/map.gpkg
~~~

## Limitations

- **Nonreactive replay.** Other vehicles follow their logs and do not react to the ego. Box overlap and first contact are simulation proxies with no fault assignment, not collisions.
- **Annotated inputs.** Tracks and maps are ground truth; perception error is not modelled.
- **Seeds share clips.** The three seeds replay the same clips, so the intervals resample drives, not seeds.
- **Data used up.** All 340 Singapore drives have served as development or sealed test data, and so have 110 Las Vegas drives. A new confirmation needs drives that no earlier step has touched. The 459 reserve drives of the Las Vegas split are still unopened.
- **Cost.** The hold-rule MPC takes about seven times the replay time of the pursuit tracker.
- **Custom splits.** All splits are custom splits within nuPlan Train and Mini. The numbers are not comparable with the official nuPlan planning benchmark.

## Status and next steps

**v1.0 (December 2026) is complete.** Every Singapore drive has been used, all five confirmation rounds are reported, and the lock audit passes. See the [changelog](CHANGELOG.md). Open directions, each of which would need a new plan and lock:

- **Reactive traffic.** Let other vehicles respond to the ego, for example with a car-following model, and add an at-fault contact measure, so that fewer overlaps can be read as safer driving.
- **Faster MPC.** Bring the hold-rule MPC's replay cost closer to the pursuit tracker's, then confirm that its gains hold.
- **New sealed data.** A further confirmation needs drives that no step has touched. The Las Vegas split keeps 459 in reserve.

New work goes into new modules. Files fingerprinted by a lock stay as they are, and the tests fail if their code changes.

The [v2 plan](docs/v2_plan.md) led to [round 9](docs/round9.md), which tested a generative planner on 100 sealed Las Vegas drives. The hold-rule MPC was confirmed again. The diffusion planner was not: it lost most where the logged car kept its speed.

## Repository

| Path | Contents |
|---|---|
| [src/](src/) | `datasets` log readers · `features` motion, map, traffic and start features · `models` forecasters, start experts, PPO, MPC · `simulation` executors and replay · `evaluation` metrics · `training` and `visualization` for the YAML CLI |
| [experiments/](experiments/) | 177 scripts, one or more per study: preparation, training, replay, locks and reports |
| [configs/](configs/) | YAML for the defaults, the start expert, Boston replay and the Singapore protocol |
| [tests/](tests/) | 65 data-free test modules, run by CI |
| [docs/](docs/experiments.md) | 60+ reports, plans and protocols, indexed in the [experiment guide](docs/experiments.md) |
| [results/](results/) · [figures/](figures/) | Reference tables, lock records and figures |

## Acknowledgements and license

The experiments use [nuScenes](https://www.nuscenes.org/nuscenes) (Caesar et al., CVPR 2020) and [nuPlan](https://www.nuscenes.org/nuplan) (Caesar et al., arXiv:2106.11810). The datasets are not included and are distributed under their own terms, which may also apply to the derived tables and figures here. The code is released under the [MIT License](LICENSE).
