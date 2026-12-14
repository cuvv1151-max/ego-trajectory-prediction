# Boston start expert CLI

[Architecture](code_structure.md) | [Round 5.7 protocol](history57.md) | [Experiment guide](experiments.md)

These entry points train the round 5.7 longitudinal expert and evaluate it on Boston
development logs. They do not train the upstream frozen predictors or use test logs.
The older experiment commands and the nuScenes [default config](../configs/default.yaml)
remain available.

## Inputs

Run from the repository root after installing requirements. The public CSVs alone
cannot reproduce the replay. Prepare the [Boston partition](multicity.md) and follow
the [experiment guide](experiments.md) through rounds 5.5 and 5.6. Run
`python -m experiments.history57 prepare` once if the training cache is missing.

Under `artifacts/joint/multicity/`, training expects `split.json` and the
`neighbors/h55_gate.npz` and `neighbors/h57_train.npz` caches. Evaluation uses
the split, gate, `dev/replay.npz`, Boston map and each seed's frozen
`h5_fusion_*.pt`, `h54_linear_*.pt` and `h56_base_*.npz` in `neighbors/`.
The new expert checkpoint comes from the selected run.

## One-seed example

Use a fresh run name. Substitute the path to your Boston map. The example uses
PowerShell. On other shells use the same Python commands with an appropriate path.

~~~powershell
python train.py --config configs/start_expert.yaml --run trial01 --seed 17 --check
python train.py --config configs/start_expert.yaml --run trial01 --seed 17
python evaluate.py --config configs/boston.yaml --run trial01 --seed 17 --map "E:\nuplan\maps\us-ma-boston\9.12.1817\map.gpkg" --check
python evaluate.py --config configs/boston.yaml --run trial01 --seed 17 --map "E:\nuplan\maps\us-ma-boston\9.12.1817\map.gpkg"
~~~

Omit `--seed` in both stages to use all three configured seeds. Set `BOSTON_MAP`
instead of passing `--map` if preferred. The check validates configuration,
required file presence, gate identity, split membership and output availability.
Model loading and map parsing happen during replay.

- [Training settings](../configs/start_expert.yaml) control epochs, batch size,
  AdamW learning rate, seeds and CPU threads. Keep two threads for comparison.
- [Replay settings](../configs/boston.yaml) select variants. The default
  `weighted` multiplies longitudinal displacement by the predicted start
  probability. Choose `expert` for the conditional predictor in the primary
  table, or `mean` for the fixed mean start path. Multiple variants are allowed.
- Both stages share `run`. A CLI override takes precedence. Training creates
  `artifacts/runs/<run>/` and evaluation creates its `dev/` subdirectory.
  Existing outputs are protected. Use a fresh `--eval-name dev2` for another
  evaluation of the same weights. This only renames the folder, not the split.

## Reading results

Each stage saves a manifest. Training saves one checkpoint per seed. Evaluation
saves per-clip NPZ files and a metrics.csv row per seed and variant. Only treat a
run as complete after the command exits successfully.

- `ade_3s` measures the first forecast over six positions. `mean_error` and
  `final_error` measure six-second nonreactive replay. All three use metres.
- `start_rate` and `false_departure_rate` count reaching two metres among
  logged starts and holds respectively. `reaches_2m` uses all clips.
- Overlap and off-map rates are replay proxies. All rates are fractions.

