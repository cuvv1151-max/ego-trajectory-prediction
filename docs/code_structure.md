# Start prediction and replay

[Experiment guide](experiments.md) | [Round 5.9 results and audit](history59.md)

Experiments own split selection, map loading, cache paths, policy variants and CLI arguments.
Import reusable functions directly from `src` in new experiments. Older entry points
still export the helpers used by previous rounds.

| Stage | Implementation | Contract |
| --- | --- | --- |
| Initial inputs | [observations](../src/features/observations.py), [start](../src/features/start.py) | Five historical frames become 21 raw values and then 14 gate inputs. Preserve feature order. |
| Targets and subsets | [datasets](../src/datasets/replay.py) | Interpolate six local targets for supervision. Rebuild actor offsets when selecting clips. |
| Gating and routing | [start gate](../src/models/start_gate.py), [experts](../src/models/start.py) | The gate selects clips. The router blends longitudinal predictions and preserves lateral coordinates. |
| Fitting | [training](../src/training/start.py) | Caller supplies the training fold, seed and optional example weights. |
| Restoration | [checkpoints](../src/models/checkpoints.py) | Validate seed and split before loading. Fusion models also check mode and scaling. Missing scaling means quadratic for legacy weights. |
| Replay | [simulation](../src/simulation/replay.py) | Replan every 0.5 s and integrate every 0.1 s. Other actors follow logs. |
| Evaluation | [metrics](../src/evaluation/replay.py) | Align the simulated trace to log timestamps. Future-dependent start and hold groups are for labels and evaluation only. |

## Regression checks

Run from the repository root with dependencies installed. The tests use synthetic inputs.

```sh
python -m unittest discover -s tests
```

The following optional PowerShell check requires the Boston map, development cache,
trained models, reference rollouts and original round 5.9 NPZ files. Set
`BOSTON_MAP` to the local map.gpkg path. Use a fresh tag to keep previous runs.

```powershell
foreach ($seed in 17, 37, 73) {
    python -m experiments.history59 "$env:BOSTON_MAP" $seed --tag=refactor1
    if ($LASTEXITCODE -ne 0) { throw "Replay failed for seed $seed" }
}
python -m experiments.check_history59_refactor refactor1
```

The check compares every field and dtype, then rebuilds three CSVs under
`artifacts/joint/` and compares their bytes with the tracked tables. Exact equality
assumes the same runtime and line endings. The optimized replay recomputes only clips
where the gate ever opened and copies the other rows from the reference.
This tests same-batch reproducibility. Full-batch versus subset differences are
covered separately by the [audit](history59.md).
