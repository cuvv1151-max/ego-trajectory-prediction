# Changelog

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
