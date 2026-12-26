# Changelog

## Traffic that reacts · 2026-12-26

Up to round 9 the other vehicles replayed their recordings. V7 lets them brake for the ego car with the IDM car-following model and repeats the main comparison on 50 Las Vegas drives that had never been opened, 10,763 clips. The rules were [committed](v7/plan.md) before the first of them was downloaded. [Report](v7/report.md), in Chinese.

| Claim | Result | Verdict |
|---|---|---|
| C1: the hold-rule MPC still overlaps less than the pursuit tracker, with four guardrails | −2.88 pp (−3.30 to −2.50), 3.50% to 0.62% | Confirmed |
| C2: recorded traffic puts PDM-Closed and the MPC system in the wrong order | PDM-Closed minus R1: −1.13 pp (−1.57 to −0.69) in recorded, +0.88 pp (+0.58 to +1.19) in reacting traffic | Confirmed |
| C3: at least half of R1's overlaps in recorded traffic come from vehicles that cannot react | 3.95% to 0.62%, 84% fewer | Confirmed |

- Contact from beside and behind all but disappears. Contact with a vehicle ahead stays.
- C1 and C2 also hold with careless drivers and with drivers who brake a second later.
- Round 9's remark that PDM-Closed had the fewest overlaps belongs to recorded traffic.
- `v7/` holds the traffic model, the replay, the scoring, an independent recheck, the figures and their tests, which CI runs.
- The recheck, written from the plan alone, moved the other vehicles again in all 365,942 replays. In the two kinds of traffic that decide the claims, it finds the same first contact in every clip.
- The locked files under `src`, `experiments`, `tools` and `configs` are unchanged.

## A detector fine-tuned for the night · 2026-12-24

YOLO26n-seg, used since V4.4 with its COCO weights, fine-tuned on nuImages with three seeds. The rules were [committed](v6/plan.md) before the training data were downloaded. [Report](v6/report.md), in Chinese.

| Rule: lower end of the 95% interval, fine-tuned minus present model | Result | Verdict |
|---|---|---|
| Night recall above +5 pp, 81 unseen scenes | +6.7 pp (+4.6 to +9.0), 50.4% to 57.1% | Missed |
| Night precision above −3 pp | +2.7 pp (+1.1 to +4.1) | Holds |
| Day recall above −2 pp, 85 scenes | −0.7 pp (−1.3 to −0.2) | Holds |
| Day precision above −3 pp | +4.3 pp (+3.5 to +5.2) | Holds |

- The present model stays in use. A 1280-pixel input without training loses 8.8 pp of recall at night.
- Both homepages said that the detector finds a third of the vehicles at night. That came from 14 scenes of one log. On 81 other night scenes it finds half.
- `v6/` holds the preparation of nuImages, the training, the detection and scoring on the PC, and their tests, which CI runs.
- The locked files under `src`, `experiments`, `tools` and `configs` are unchanged.

## The diffusion planner in C++ · 2026-12-23

The diffusion planner of round 9, exported to ONNX and run from a C++17 library. Measurements and pass rules were [committed](deploy/plan.md) before the run. [Report](deploy/report.md), in Chinese.

| Rule | Result | Verdict |
|---|---|---|
| Plans within 1 mm of PyTorch's, same choice in 99.9% of scenes | 6,000 scenes: at most 0.061 mm apart, same choice in all | Holds |
| Same closed loop | 9,758 clips, three seeds: mean error 0.007 mm apart, no overlap or map departure changes | Holds |
| At most half of PyTorch's time in each of five rounds | 18.0 to 8.8 ms, ratios 0.486 to 0.525 | Missed in one round |
| A Docker image without Python plans the same | 110 MB; 200 random scenes, at most 0.004 mm apart | Holds |

- `deploy/` holds the export, the C++ library and program, the Dockerfile, the measurements and their tests.
- A new workflow builds the C++ planner on Linux (g++), on Windows (zig and MSVC) and in Docker, and compares it with PyTorch.
- The locked files under `src`, `experiments`, `tools` and `configs` are unchanged.

## V3 to V5 on main · 2026-12-23

Three lines of work that lived on branches, with their code, tests, reports and result tables. The locked files under `src`, `experiments`, `tools` and `configs` are unchanged.

| Line | Data | Main result | Verdict |
|---|---|---|---|
| V3: [encoders and selection for the diffusion planner](docs/experiments.md#7-v3-encoders-and-selection-for-the-diffusion-planner) | 9,758 development clips | Temporal attention: replay error −5.7 cm in Boston, −6.2 cm in Singapore; a finer map cost cuts map departures by 0.34 and 0.62 pp; vehicle-to-lane attention adds nothing | Exploratory |
| V4: [camera and LiDAR perception](docs/experiments.md#8-v4-camera-and-lidar-perception) | 60 nuScenes scenes | Severe distance errors 11.4% to 7.3%; plans 0.036 m closer to those made from annotations | Confirmed |
| V5: [tracking and LiDAR odometry](docs/experiments.md#9-v5-tracking-and-lidar-odometry) | 75 to 191 nuScenes scenes | Moving or parked +2.4 pp; gross registration failures 16 to 5; removing vehicle points and 20 Hz tracking show no evidence | Confirmed, except the last two |

- **Homepage.** Both READMEs open with an overview of all lines and an [animation](docs/replay_demo.md) of the hold-rule MPC against the pursuit tracker. `round9/animate.py` draws it from the saved replays and stops if the drawing and the score disagree.
- **Plots.** `round9/confirmations.py` adds round 9 to the forest plot of the planning confirmations.
- **Audit.** `python -m round9.verify` checks the order and the 282 fingerprints of round 9 from git history.
- **V3.8i.** The [full replay](docs/v38i.md) of the finer map cost, finished on 20 December, now has its table and results in the repository.
- **Las Vegas.** The [round 9 report](docs/round9.md#limits) now says which Las Vegas drives earlier studies had used.
- **CI** also runs the tests of `v4`, `v5` and `storage`.

## Round 9 · 2026-12-23

The v2 plan's confirmation on 100 sealed Las Vegas drives, 19,941 clips. [Report](docs/round9.md).

| Comparison | Result | Verdict |
|---|---|---|
| C1: hold-rule MPC against the pursuit tracker | Box overlap −3.06 pp (−3.34 to −2.78), 7.00% to 3.94% | Confirmed |
| C2: diffusion planner against the confirmed system | Replay error +0.151 m (+0.128 to +0.176) | Not confirmed |
| C3: PDM-Closed against the confirmed system | Overlap −1.03 pp, replay error +1.542 m | Descriptive |

- `round9/score.py` replays and scores the locked systems. `round9/recheck.py` recomputes every published number from the saved traces without the repository's metrics. `round9/describe.py` makes the per-drive tables and the figure.
- The locked files under `src`, `experiments`, `tools` and `configs` are unchanged.
- CI runs on Python 3.13.5, the version the round 9 lock registers. A locked test had failed there since CI moved to 3.13.18.

## v1.0.0 · 2026-12-16

First complete release. It closes the work that the available data allows: all five confirmation rounds are reported, and `python -m experiments.verify_locks` passes for every one of them.

### Results

| Study | Data | Result | Verdict |
|---|---|---|---|
| [Frozen transfer](docs/experiment_report.md) | 9,258 nuPlan Mini windows | ADE 0.552 m against 0.753 m for constant velocity (−26.8%) | Descriptive |
| [Round 6a](docs/round6a.md) | 50 sealed Boston drives | Fixed switch +6.35 pp slow-roll starts (+1.52 to +12.50) | Confirmed |
| [Round 6b](docs/round6b.md) | 50 sealed Singapore drives | Same rule, no retraining: +18.45 pp (+10.91 to +27.01) | Confirmed |
| [Round 6.5](docs/round65.md) | 50 sealed Singapore drives | Per-seed calibration −0.248 m replay error (−0.264 to −0.232) | Confirmed |
| [Round 7](docs/round7.md) | 70 sealed Singapore drives | PPO plan residual −0.002 m (−0.012 to +0.007) | Not confirmed |
| [Round 8 C1](docs/round8.md) | last 70 Singapore drives | Hold-rule MPC box overlap −1.82 pp (−2.10 to −1.54) | Confirmed |
| [Round 8 C3](docs/round8.md) | last 70 Singapore drives | Calibrated switch vs student −0.145 m, overlap guardrail failed | Rejected |

### Included

- **Data.** Readers for nuScenes metadata and nuPlan v1.1 Mini and Train (Pittsburgh, Boston, Singapore), read straight from the zip archives, with drive-level splits and split locks.
- **Models.** Residual MLP, temporal Transformer, multimodal decoders with ranking, start experts, behavior cloning, PPO, a distilled student, per-seed calibration, and MPC executors including the hold-rule MPC.
- **Replay.** Nonreactive closed-loop replay at 10 Hz with replanning every 0.5 s, seeds 17, 37 and 73, and paired drive bootstrap intervals.
- **Pre-registration.** Plans, selection records, locks that fingerprint plans, code, models, maps and environment, ingestion that refuses without the public lock, and replays that refuse on any mismatch.
- **Audit.** `experiments/verify_locks.py` checks the order and fingerprints of every round from git history alone. `experiments/plot_rounds.py` draws the forest plot from the result tables.
- **Tests.** 65 data-free test modules, run by CI on every push.
- **Docs.** 60+ reports and plans, the [experiment guide](docs/experiments.md) and the [reproduction guide](docs/reproduce.md).

### Not included

Datasets, caches, model weights and the local split lists. They live in `artifacts/`, which git ignores. The locks store the SHA-256 hash of every model and split list, so a restored backup or a rebuild can be checked with each round's `status` command.

### Known limitations

See [Limitations](README.md#limitations) and [Status and next steps](README.md#status-and-next-steps) in the README.
