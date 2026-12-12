# Multi-vehicle ablation on nuScenes

Use the same source metadata and scene split as the residual MLP. After experiments.train creates artifacts/source.npz, run these commands in a PyTorch environment.

~~~bash
python -m experiments.prepare_topk /path/to/v1.0-trainval
python -m experiments.train_topk --device cuda --batch 256 --out artifacts/run256
python -m experiments.train_topk --device cuda --batch 512 --out artifacts/run512
python -m unittest discover -s tests -p test_topk.py
~~~

For CPU runs replace cuda with cpu. The cache and checkpoints are private. Each run writes per-seed scores and the final state with the training normalizers. Do not upload artifacts to GitHub.

The single model uses the 21 motion inputs. The multi-agent variants retain those inputs and add up to three or five currently closest cars within a 40 m radius. Each track uses five positions in the present ego frame, offsets relative to the historical ego position and observation masks. Missing vehicles are excluded from pooling. The attention variant uses four heads and zeroes the context for empty neighborhoods. The original forward candidate may also appear in the nearest set. The single and multi-agent decoders differ in size, so this comparison alone cannot isolate the effect of adding vehicles.

## CPU reference

30 epochs per seed (17, 37, 73), 680 training scenes and 170 validation scenes, batch 256. Each cell averages the indicated error over seeds in metres. This is a reused validation set.

| Model | ADE | FDE | Start ADE | Deceleration ADE |
|---|---:|---:|---:|---:|
| Single | 0.8166 | 1.8683 | 1.5210 | 0.8451 |
| Mean 3 | 0.7929 | 1.8190 | 1.5004 | 0.9142 |
| Mean 5 | 0.7916 | 1.8157 | 1.5044 | 0.9153 |
| Attention 5 | 0.7919 | 1.8161 | 1.4710 | 0.8906 |

The mean and attention variants are close overall. Attention gives the lowest start error, but all multi-agent variants increase error on the 208 deceleration cases versus Single. Keep the original Motion model for downstream comparisons. Smaller batches also increase the update count at fixed epochs.

[Batch 256](../results/topk_cpu256.csv) · [Batch 512](../results/topk_cpu512.csv)

## RTX 6000D replication

PyTorch 2.8.0+cu128 and NumPy 1.26.4, batch 256, 30 epochs, seeds 17, 37 and 73. The same 65 model, seed and subset rows matched the CPU run, including window counts. The largest absolute difference across ADE and FDE was 7.15e-07 m. This checks reproducibility on the existing split. [GPU scores](../results/topk_gpu256.csv)

| Model | ADE | FDE | Start ADE | Deceleration ADE |
|---|---:|---:|---:|---:|
| single | 0.8166 | 1.8683 | 1.5210 | 0.8451 |
| mean3 | 0.7929 | 1.8190 | 1.5004 | 0.9142 |
| mean5 | 0.7916 | 1.8157 | 1.5044 | 0.9153 |
| attention5 | 0.7919 | 1.8161 | 1.4710 | 0.8906 |

## Matched architecture control

Use python -m experiments.train_topk --control --device cpu --batch 256 to retrain the same decoders with the extra neighbor tensor set to zero. The original 21 inputs including the forward candidate are retained.

| Variant | Overall ADE | Start ADE | Deceleration ADE |
|---|---:|---:|---:|
| Mean 5 masked | 0.79181 | 1.5104 | 0.9297 |
| Mean 5 observed | 0.79158 | 1.5044 | 0.9153 |
| Attention 5 masked | 0.79186 | 1.4866 | 0.9345 |
| Attention 5 observed | 0.79190 | 1.4710 | 0.8906 |

The aggregate advantage over the shallow single model persists with neighbors removed. These runs do not establish a material overall gain attributable to neighbor tracks. Results on starts and deceleration warrant a separate holdout. [Masked runs](../results/topk_control.csv).

## Frozen transfer on the original nuPlan Mini external logs

After running src.datasets.nuplan, build the external cache and evaluate the same checkpoints.

~~~bash
python -m experiments.transfer_topk build artifacts /path/to/data/cache/mini
python -m experiments.transfer_topk evaluate artifacts/run256 artifacts/no_neighbors
~~~

The reference results use the name cpu256 for run256. The directory name no_neighbors selects the masked control. The 9,258 windows have been examined previously. They are not a fresh blind test.

| Model | ADE | FDE | Deceleration ADE | Start ADE |
|---|---:|---:|---:|---:|
| Single | 0.5690 | 1.3130 | 0.7376 | 1.1867 |
| Mean 3 | 0.5447 | 1.2689 | 0.7792 | 1.1610 |
| Mean 5 | 0.5451 | 1.2679 | 0.7840 | 1.1506 |
| Attention 5 | 0.5406 | 1.2618 | 0.7757 | 1.1324 |
| Mean 5 masked | 0.5398 | 1.2595 | 0.7843 | 1.1436 |
| Attention 5 masked | 0.5507 | 1.2813 | 0.7924 | 1.1034 |

The masked pooling control has a slightly lower aggregate ADE than Attention 5. A follow-up study should include a deeper single-candidate baseline. [Transfer metrics](../results/transfer_topk.csv).
