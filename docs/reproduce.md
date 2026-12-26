# Reproducing the experiments

[Project overview](../README.md) · [中文主页](README.zh-CN.md) · [Experiment guide](experiments.md) · [Reference tables](../results/)

There are three levels, each needing more data than the one before.

| Level | Needs | What you can check |
|---|---|---|
| [1. Data-free audit](#1-data-free-audit) | This repository and Python | Tests, figures from the bundled tables, and the order and fingerprints of every pre-registered confirmation |
| [2. Frozen transfer](#2-frozen-transfer) | nuScenes metadata and nuPlan Mini | The cross-dataset ADE/FDE table |
| [3. Replay chain](#3-replay-chain) | nuPlan Train archives and maps | Every model, replay and confirmation, round by round |

Everything runs on a CPU. No GPU is needed.

## Environment

The confirmations ran with exactly these versions, and each lock records them:

| Package | Version |
|---|---|
| Python | 3.13.5 |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.4 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |
| PyYAML | 6.0.3 |

[requirements.txt](../requirements.txt) pins them. Replays use two threads. A confirmation script refuses to replay if the environment, a model file, the map, the plan or any file of its code differs from its lock, and it prints what differs.

**Windows CMD**

~~~cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
~~~

**Linux or macOS**

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only Linux
python -m pip install -r requirements.txt
~~~

## 1. Data-free audit

~~~bash
python -m unittest discover -s tests     # data-free unit and regression tests, as in CI
python -m unittest discover -s v4        # the same for perception
python -m unittest discover -s v5        # and for tracking and odometry
python -m unittest discover -s v6 -t .   # and for the night detector
python -m unittest discover -s v7 -t .   # and for the reacting traffic
python -m experiments.figures            # transfer, failure-case and synthetic trajectory figures
python -m experiments.plot_rounds        # figures/rounds.png, rounds 6a to 8
python -m round9.confirmations           # figures/confirmations.png, with round 9
python -m experiments.verify_locks       # order and fingerprints of rounds 6a to 8
python -m round9.verify                  # the same for round 9
~~~

The C++ planner has its own packages and tests, listed in [deploy/README.md](../deploy/README.md).

The last two commands above read only git history and the files in `results/`. For each round they check three things:

1. **Order.** The plan, selection record, ingestion summary, lock and decision were each committed after the record before them. Round 6b ingested its drives before its lock, as [its protocol](singapore.md) specifies. From round 6.5 on, ingestion refuses to run until the lock is public.
2. **Fingerprints.** Every code file and protocol text hashed by the lock matches the file committed with the lock. The lock has not been edited since.
3. **Drift.** Files that differ in the working tree today are reported but not failed. The lock commit is what was tested. Today the only drift is the status line at the top of [docs/singapore.md](singapore.md), updated after the round 6b report.

They need the full history. A shallow clone (as in CI) runs only the drift check; `git fetch --unshallow` restores the rest. The test suite also fails if any code file in a confirmed round's closure changes, so a later edit cannot silently alter what was tested.

## Data

Download under each dataset's terms from [nuscenes.org/nuscenes](https://www.nuscenes.org/nuscenes) and [nuscenes.org/nuplan](https://www.nuscenes.org/nuplan). The scripts read nuPlan logs straight from the zip archives, so there is no need to extract them.

| Data | Used for | Size |
|---|---|---:|
| nuScenes v1.0-trainval metadata (the JSON tables, no camera or lidar) | Source training for the transfer study | small |
| nuPlan v1.1 Mini, 64 `.db` logs | External transfer evaluation; the Boston and Singapore split scripts also read it | 14.4 GB extracted |
| nuPlan v1.1 Train Pittsburgh `nuplan-v1.1_train_pittsburgh.zip` | Temporal, adaptation, map, ranking, replay, PPO and distillation studies | 30.6 GB |
| nuPlan v1.1 Train Boston `nuplan-v1.1_train_boston.zip` | Multi-city training, Boston development and the round 6a test | 38.2 GB |
| nuPlan v1.1 Train Singapore `nuplan-v1.1_train_singapore.zip` | Rounds 6b, 6.5, 7 and 8 | 35.0 GB |
| nuPlan maps v1.1: `us-pa-pittsburgh-hazelwood/9.17.1937`, `us-ma-boston/9.12.1817`, `sg-one-north/9.17.1964` | Lane geometry, drivable area and off-map checks | 0.2 to 0.3 GB each |

Any folder works because every path is passed on the command line. The examples use this layout:

~~~text
E:\nuplan\
├── nuplan-v1.1_train_boston.zip
├── nuplan-v1.1_train_pittsburgh.zip
├── nuplan-v1.1_train_singapore.zip
├── data\cache\mini\          64 Mini .db logs
└── maps\
    ├── us-ma-boston\9.12.1817\map.gpkg
    ├── us-pa-pittsburgh-hazelwood\9.17.1937\map.gpkg
    └── sg-one-north\9.17.1964\map.gpkg
~~~

Set these once per terminal. The command blocks below use Bash syntax. In CMD write `%BOS%` for `"$BOS"`, and replace a seed loop with `for %s in (17 37 73) do python -m ... %s`.

~~~cmd
set ZIP=E:\nuplan\nuplan-v1.1_train_boston.zip
set PIZ=E:\nuplan\nuplan-v1.1_train_pittsburgh.zip
set SGZ=E:\nuplan\nuplan-v1.1_train_singapore.zip
set MINI=E:\nuplan\data\cache\mini
set BOS=E:\nuplan\maps\us-ma-boston\9.12.1817\map.gpkg
set PIT=E:\nuplan\maps\us-pa-pittsburgh-hazelwood\9.17.1937\map.gpkg
set SGP=E:\nuplan\maps\sg-one-north\9.17.1964\map.gpkg
~~~

~~~bash
export ZIP=/data/nuplan/nuplan-v1.1_train_boston.zip
export PIZ=/data/nuplan/nuplan-v1.1_train_pittsburgh.zip
export SGZ=/data/nuplan/nuplan-v1.1_train_singapore.zip
export MINI=/data/nuplan/data/cache/mini
export BOS=/data/nuplan/maps/us-ma-boston/9.12.1817/map.gpkg
export PIT=/data/nuplan/maps/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg
export SGP=/data/nuplan/maps/sg-one-north/9.17.1964/map.gpkg
~~~

Caches, models and the local split lists are written to `artifacts/`, which git ignores. Keep that folder: the split lists under `artifacts/joint/singapore/` exist only there, and every lock fingerprints the model files. The zip archives are needed only to build caches again or to ingest new drives.

## 2. Frozen transfer

Supply the folder that directly contains `sample.json` and the folder with the 64 Mini logs.

~~~bash
python -m experiments.train /path/to/v1.0-trainval
python -m src.datasets.nuplan "$MINI"
python -m experiments.evaluate
~~~

Compare `artifacts/metrics.csv` with [results/metrics.csv](../results/metrics.csv). The scripts check the release-specific window counts and source metrics. The [early failure analysis](experiments.md#reproduce-the-early-failure-analysis) continues from here.

## 3. Replay chain

Each report in the [experiment guide](experiments.md) has a command block that names its inputs. Run them in the guide's order. The confirmation rounds load models from these stages:

| Stage | Reports |
|---|---|
| Pittsburgh foundations | [temporal encoder](temporal.md) · [domain adaptation](joint.md) · [HD maps](hdmap.md) · [four hypotheses](multimodal.md) · [reranking](ranking.md) · [replay](closed_loop.md) · [PPO](ppo.md) · [behavior cloning](bc.md) · [distillation](distill.md) |
| Cities and traffic | [Boston transfer](boston.md) · [multi-city training](multicity.md) · [traffic pooling](neighbors.md) |
| Low-speed experts on Boston development | [5](history5.md) · [5.4](history54.md) · [5.5](history55.md) · [5.6](history56.md) · [5.7](history57.md) · [5.8](history58.md) · [5.9](history59.md) |

If an input is missing, the lock and status commands of each round print its path.

### Round 6a: Boston test

Plan: [round6_protocol.md](round6_protocol.md) · Report: [round6a.md](round6a.md)

~~~bash
python -m experiments.round6 lock
git add results/round6_lock.json && git commit -m "Lock round 6a"
python -m experiments.round6 eval-all "$BOS"
python -m experiments.round6_report
cp artifacts/joint/round6_{scores,pairs,decision}.csv results/
~~~

### Round 6b: Singapore

Plan: [singapore.md](singapore.md) · Report: [round6b.md](round6b.md). `--original` points at the outputs folder of the earlier runs that the freeze audits for overlap with Singapore.

~~~bash
python -m experiments.singapore_freeze --original ../outputs --mini "$MINI" --map "$SGP" --archive "$SGZ"
python -m experiments.singapore_prepare "$SGZ" "$SGP"
git add results/singapore_ingest.json && git commit -m "Ingest Singapore test drives"
python -m experiments.singapore_eval lock "$SGP"
git add results/singapore_lock.json && git commit -m "Lock round 6b evaluation"
python -m experiments.singapore_eval eval-all "$SGP"
python -m experiments.singapore_report
cp artifacts/joint/singapore_{scores,pairs,decision}.csv results/
~~~

### Round 6.5: calibration and a start cue

Plan: [round65_plan.md](round65_plan.md) · Development: [round65_dev.md](round65_dev.md) · Report: [round65.md](round65.md)

~~~bash
python -m experiments.round65_split
# Fix A: per-seed calibration, Boston development
python -m experiments.round65_calibrate fit
for seed in 17 37 73; do python -m experiments.round65_calibrate dev "$BOS" $seed; done
python -m experiments.round65_calibrate report boston
# Fix B1: is there a start cue without a lead vehicle? (Boston training drives)
python -m experiments.round65_cue "$BOS"
# Singapore development drives
python -m experiments.round65_prepare development "$SGZ" "$SGP"
for seed in 17 37 73; do python -m experiments.round65_calibrate sgdev "$SGP" $seed; done
python -m experiments.round65_calibrate report singapore
# Fix B2: a second start gate
python -m experiments.round65_signal fit "$BOS"
for seed in 17 37 73; do python -m experiments.round65_signal dev "$BOS" $seed; python -m experiments.round65_signal sgdev "$SGP" $seed; done
python -m experiments.round65_signal report boston
python -m experiments.round65_signal report singapore
# Confirmation on the sealed holdout
python -m experiments.round65_confirm select
git add results/round65_selection.json && git commit -m "Select round 6.5"
python -m experiments.round65_confirm lock "$SGP"
git add results/round65_lock.json && git commit -m "Lock round 6.5"
python -m experiments.round65_prepare holdout "$SGZ" "$SGP"
python -m experiments.round65_confirm eval-all "$SGP"
python -m experiments.round65_confirm report
~~~

### Round 7: MPC executor and PPO residual

Plan: [round7_plan.md](round7_plan.md) · Development: [round7_dev.md](round7_dev.md) · Report: [round7.md](round7.md)

~~~bash
python -m experiments.round7_split
# 7a: MPC grid against the pursuit tracker
for seed in 17 37 73; do python -m experiments.round7_mpc dev "$BOS" boston $seed; python -m experiments.round7_mpc dev "$SGP" singapore $seed; done
python -m experiments.round7_mpc report boston
python -m experiments.round7_mpc report singapore
python -m experiments.round7_mpc choose
# 7b: PPO residual, trained on Boston training parts, stop rule on part 3
for seed in 17 37 73; do python -m experiments.round7_ppo train "$BOS" $seed; done
python -m experiments.round7_ppo stop "$BOS"
for seed in 17 37 73; do python -m experiments.round7_ppo dev "$BOS" boston $seed; python -m experiments.round7_ppo dev "$SGP" singapore $seed; done
python -m experiments.round7_ppo report boston
python -m experiments.round7_ppo report singapore
# Confirmation
python -m experiments.round7_confirm select
git add results/round7_selection.json && git commit -m "Select round 7"
python -m experiments.round7_confirm lock "$SGP"
git add results/round7_lock.json && git commit -m "Lock round 7"
python -m experiments.round7_prepare "$SGZ" "$SGP"
python -m experiments.round7_confirm eval-all "$SGP"
python -m experiments.round7_confirm report
~~~

### Round 8: hold-rule MPC

Plan: [round8_plan.md](round8_plan.md) · Pilot: [round8_pilot.md](round8_pilot.md) · Development: [round8_dev.md](round8_dev.md) · Report: [round8.md](round8.md). The R0 reference replays come from round 7a.

~~~bash
for seed in 17 37 73; do python -m experiments.round8_mpc dev "$BOS" boston $seed; python -m experiments.round8_mpc dev "$SGP" singapore $seed; done
python -m experiments.round8_mpc report boston
python -m experiments.round8_mpc report singapore
python -m experiments.round8_mpc select
git add results/round8_selection.json && git commit -m "Select round 8"
python -m experiments.round8_confirm lock "$SGP"
git add results/round8_lock.json && git commit -m "Lock round 8"
python -m experiments.round8_prepare "$SGZ" "$SGP"
python -m experiments.round8_confirm eval-all "$SGP"
python -m experiments.round8_confirm report
~~~

### Round 9: Las Vegas

Plan: [round9_plan.md](round9_plan.md) · Lock: [round9_lock.md](round9_lock.md) · Report: [round9.md](round9.md). The lock and the scoring harness run only in the environment that the lock records, with `src`, `experiments`, `tools` and `configs` as locked; the round was scored at commit 5233654. The commands are in the lock page (ingest) and in [amendment 03](round9_amendment03.md) (scoring). The independent check needs shapely and pyproj, outside that environment:

~~~bash
python -m pip install numpy shapely pyproj
python round9/recheck.py artifacts/v2/vegas_test artifacts/v2/vegas_scores /path/to/us-nv-las-vegas-strip/9.15.1915/map.gpkg results/round9_test_ingest.json results
~~~

### V7: traffic that reacts

Plan: [plan.md](../v7/plan.md) · Report: [report.md](../v7/report.md), both in Chinese. V7 needs the models and caches of round 9, the Las Vegas map and 82.9 GB of downloads, which are converted drive by drive. It checks first that its replay repeats two used drives of round 9 exactly, and refuses to run when a fingerprinted file has changed. The last two commands need shapely, and the animation also pyproj.

~~~bash
LV=/path/to/us-nv-las-vegas-strip/9.15.1915/map.gpkg
python -m v7.score check "$LV"
python -m v7.drives "$LV"
python -m v7.score run "$LV"
python -m v7.score report
python -m v7.describe tables && python -m v7.describe plot
python -m v7.recheck artifacts/v7/vegas artifacts/v7/runs recheck.csv
python -m v7.animate artifacts/v7/vegas artifacts/v7/runs "$LV"
~~~

### Checking a finished round

On a machine that holds the artifacts, `status` compares every fingerprint with the lock and counts the saved replays. Replays never overwrite. `report` can be rerun: it recomputes the same tables from the saved replays with a fixed bootstrap seed.

~~~bash
python -m experiments.round6 status
python -m experiments.singapore_eval status "$SGP"
python -m experiments.round65_confirm status "$SGP"
python -m experiments.round7_confirm status "$SGP"
python -m experiments.round8_confirm status "$SGP"
~~~

Model files are not distributed. Each lock stores their SHA-256 hashes, so a rebuilt model can be compared with the one that was tested. A rebuild that differs in a single byte is reported, and the confirmation scripts will not replay it under the old lock. To test a change, write a new plan and lock it, as each round did.
