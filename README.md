# Ego trajectory prediction and closed-loop replay

[![CI](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml)

[中文介绍](docs/README.zh-CN.md) · [Experiment guide](docs/experiments.md) · [Run the tests](#quick-start) · [Results](results/)

Predict **3 seconds of ego motion from 2 seconds of history** using annotated vehicle tracks. Then put the predictions into a six-second driving simulation to see what happens when the ego vehicle follows them.

Two results motivate the project.

- **Cross-dataset transfer.** A residual MLP trained on nuScenes reduced average displacement error by **26.8%** against constant velocity on 9,258 external nuPlan Mini windows, with weights and normalization frozen.
- **Starting from rest.** A dedicated longitudinal predictor raised near-rest start success from **0.79% to 48.41%** on Boston development replay. False departures also rose from **0.47% to 3.92%**. [Hard-negative training and expert routing](#when-should-the-ego-vehicle-move) explore that trade-off.

![Boston start replay comparing a weighted expert and the base gate](figures/boston.gif)

*Selected Boston development clip, seed 17.* The weighted expert (mint) starts while the base gate (pink) stays near the origin. Mean position error over six seconds is **0.56 m vs 3.08 m** in this example. [Download MP4](figures/boston.mp4) · [Reading the replay and reproducing it](docs/replay_demo.md)

![The highest-scored path stays still while the recorded ego moves about 3.5 m](figures/multimodal.png)

*Pittsburgh development example, seed 17.* The model gave 63.8% of the score to staying almost still. Its third choice tracked the start more closely. This case led to two separate questions. Did the model generate a useful path? Could it choose that path using only the observed history? [Inspect the four candidates](docs/multimodal.md)

## From prediction to replay

| Stage | Implementation | Evidence |
|---|---|---|
| Forecast | Five observed poses, actual time intervals and a candidate lead form 21 features. A NumPy MLP predicts corrections to six constant-velocity positions. | [Model and splits](docs/experiment_report.md) |
| Generate and rank | PyTorch decoders produce multiple paths. Experiments compare lane proposals, supervised ranking, behavior cloning and PPO selection. | [Ranking](docs/ranking.md) · [Map proposals](docs/route_bank.md) · [PPO](docs/ppo.md) |
| Execute | Replan every 0.5 s. A 10 Hz kinematic bicycle follows the plan with a speed controller and pure pursuit steering. Other vehicles follow recorded tracks. | [Replay protocol](docs/closed_loop.md) |
| Diagnose | Compare candidate coverage, selected trajectories, controller commands and simulated motion. Repeat across seeds 17, 37 and 73. | [Bottlenecks](docs/bottleneck.md) · [Prediction vs control](docs/history56.md) |

The **distilled student** is the single-policy replay reference. It learns from a [three-policy teacher](docs/distill.md). The temporal start experts below form a separate experimental branch. These studies use annotated tracks and custom splits. Box overlap and map departure are simulation proxies. The setup does not evaluate perception errors, reactive traffic or real-world driving safety.

## What transfers across datasets?

The source model uses 20,468 training windows from 680 nuScenes Trainval scenes. A custom split reserves 170 complete scenes. The external nuPlan Mini evaluation covers 11 inferred drive groups. Windows can overlap.

| Evaluation | Windows | Constant velocity ADE / FDE | Frozen MLP ADE / FDE |
|---|---:|---:|---:|
| nuScenes validation | 5,088 | 1.218 / 2.656 m | **0.808 / 1.850 m** |
| nuPlan Mini external | 9,258 | 0.753 / 1.660 m | **0.552 / 1.283 m** |

ADE averages the six position errors. FDE measures the last one. The table averages metrics over three seeds. Compare models within each row because traffic mix and vehicle categories differ. [Per-seed results](results/metrics.csv) · [Split details](docs/experiment_report.md)

Later [supervised adaptation](docs/joint.md) used Pittsburgh labels. Sequential fine-tuning reduced Pittsburgh test ADE by 20.19% but increased nuScenes validation ADE by 31.44%. Mixed batches reduced Pittsburgh ADE by 16.77% with a 2.13% increase on nuScenes. The [Boston drive holdout](docs/multicity.md) also includes a city seen during upstream training. These are custom studies within nuPlan Train.

## When should the ego vehicle move?

On Boston development logs, the start gate often opened but the car barely moved. In 132 early-triggered failures, the median forecast at one second was only **2.3 cm forward**. Extending the gate duration or changing the controller's speed target left near-rest success at 2 of 252 runs. [Inspect the diagnosis](docs/history56.md)

A [start expert](docs/history57.md) predicts onset and acceleration, then integrates them into a forward trajectory. The [fixed switch](docs/history59.md) uses the hard-negative expert below 0.1 m/s and the probability-weighted expert at or above that speed while the gate is active.

| Boston development policy | Near rest | Slow roll | False departure | 6 s mean error |
|---|---:|---:|---:|---:|
| [Hard negatives](docs/history58.md) | 44.84% | 61.90% | **1.12%** | **1.9881 m** |
| [Probability weighting](docs/history57.md) | **45.24%** | **79.37%** | 2.24% | 1.9900 m |
| [Fixed switch](docs/history59.md) | 44.44% | **79.37%** | 1.68% | 1.9902 m |

The first two rates measure reaching 2 m during recorded starts, split into 84 near-rest and 21 slow-roll clips. False departure measures the same event on 357 recorded holds. Mean error covers all 1,683 clips from 30 drives.

**Decision.** The switch recovered 11 net slow-roll crossings compared with hard negatives, at a cost of six additional false departures across three seeds. The [round 6a protocol](docs/round6_protocol.md) fixed the test rule before any replay. On 50 Boston test drives the [result](docs/round6a.md) was confirmed: slow-roll crossing +6.35 points (+1.52 to +12.50) and false departures +0.36 points (+0.05 to +0.76) against hard negatives, about a third of the development gain. On 50 [Singapore drives](docs/round6b.md) it was confirmed again, at +18.45 points (+10.91 to +27.01) with false departures +0.73 points (+0.30 to +1.21). The distilled student remains the primary system. Against it, the round 5 family has more replay error and overlap: 28 to 29 cm and 4.3 points on the Boston test, 10.5 cm and 0.85 points in Singapore. In exchange it has far fewer false departures. Round 6.5 [confirmed](docs/round65.md) a per-seed calibration of the round 5 base model on 50 sealed Singapore drives: replay mean error fell 0.248 m (−0.264 to −0.232), with every drive improving, low-speed routing unchanged and all guardrails held. The spread across seeds fell from 0.85 m to 0.26 m. In [round 7](docs/round7.md) neither an MPC executor nor a PPO residual was adopted. The MPC cut box overlap by about two thirds on development data, but it pulled held vehicles away from stops. The residual was not confirmed on 70 sealed Singapore drives (−0.002 m, −0.012 to +0.007). On those drives the calibrated system led the distilled student by 17.7 cm in replay error, with far fewer false departures and fewer near-rest starts. That comparison was descriptive. In [round 8](docs/round8.md), an MPC executor that cannot leave a planned stop was confirmed on the last 70 untouched Singapore drives. Box overlap fell from 3.79% to 1.97% (−2.10 to −1.54 pp), map departure fell by 2.8 pp, and every guardrail held. A pre-registered comparison of the calibrated switch with the student was rejected: replay error was 14.5 cm lower, but overlap was 0.58 pp higher, past its 0.5 pp guardrail. [Paired comparisons](results/history59_pairs.csv) · [Full-replay audit](docs/history59.md#verification)

## Quick start

From the repository root, use Python 3.13 in a fresh virtual environment. Activate it with `.venv\Scripts\activate.bat` in Windows CMD or `source .venv/bin/activate` in Bash after creating it with `python -m venv .venv`. For CPU-only Linux, see the PyTorch installation note in [requirements.txt](requirements.txt).

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m experiments.figures
~~~

No dataset download is needed for these checks. The figure script regenerates the [transfer comparison](figures/model_comparison.png), [failure analysis](figures/failure_cases.png) and [synthetic trajectory](figures/trajectory_prediction.png) using bundled tables and a synthetic example.

### Continuous integration

[CI](https://github.com/cuvv1151-max/ego-trajectory-prediction/actions/workflows/ci.yml) checks pushes and pull requests on Ubuntu with Python 3.13 and CPU PyTorch.
It checks dependencies, compiles the Python files, loads both CLI help screens and
runs the test suite above, including the compatibility of the two Boston configs.
No logs, maps, trained weights or GPU are required. Real-data replay is separate.
To rerun a branch manually, select **Actions > CI > Run workflow**.

## Reproduce the frozen transfer result

Obtain [nuScenes v1.0-trainval metadata](https://www.nuscenes.org/nuscenes) and [nuPlan v1.1 Mini logs](https://www.nuscenes.org/nuplan) under their dataset terms. Supply the directories directly containing `sample.json` and the 64 Mini `.db` files. This experiment needs no camera images, point clouds or maps.

~~~bash
python -m experiments.train /path/to/v1.0-trainval
python -m src.datasets.nuplan /path/to/data/cache/mini
python -m experiments.evaluate
~~~

Compare `artifacts/metrics.csv` with [results/metrics.csv](results/metrics.csv). The scripts check release-specific counts and source metrics. Use a separate working copy for modified protocols to preserve local caches. Later replay studies need additional logs, maps and intermediate checkpoints. Follow the [experiment guide](docs/experiments.md) for their dependencies and commands.

## Boston start expert

With the prepared Boston caches, run [training and development replay](docs/start_cli.md)
from YAML. The new commands write to a separate run directory and preserve the reference outputs.

~~~bash
python train.py --config configs/start_expert.yaml
python evaluate.py --config configs/boston.yaml --map /path/to/map.gpkg
~~~

## Repository

| Path | Contents |
|---|---|
| [src/](src/) | Dataset readers, features, models and evaluation code |
| [experiments/](experiments/) · [configs/](configs/) | Training, replay, reporting and baseline settings |
| [tests/](tests/) | Data-free unit and regression tests |
| [docs/](docs/experiments.md) · [results/](results/) · [figures/](figures/) | Protocols, reference tables and plots |

## License

Code is released under the [MIT License](LICENSE). The datasets are distributed separately. Their terms may also apply to derived tables and figures.
