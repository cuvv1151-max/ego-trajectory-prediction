# V3.2 | A3 training runbook

This development experiment compares flat, mean and attention at seeds 17, 37 and 73.
See [architecture](v3_temporal.md) and [input fingerprints](../results/v3_training_inputs.json).
The original P2 fitting loop runs with a private model constructor for each arm.
All arms use route flags, 50% mirror probability, AdamW, a cosine schedule,
batch size 256, at most 60 epochs and patience 10. Epoch selection uses fixed-noise
validation loss. Seeds control the training order and mirroring. Dropout and
diffusion draws may differ between architectures. Attention adds parameters.

| Input | Drives | Clips | Rows |
| --- | ---: | ---: | ---: |
| Boston train0-2 and Pittsburgh pit0-2 | 174 | 13,769 | 96,383 |
| Boston train3 and Pittsburgh pit3 | 58 | 4,305 | 30,135 |

Run python -m v3.prepare from the repository root with the V2 caches available.
It checks drive and anchor IDs against both development sets, verifies the seven
rows per clip and creates a private ZIP under artifacts/v3. Keep it out of Git.
No development samples, Las Vegas logs or model checkpoints are in the ZIP.
The archive includes eight sample caches, two segment tables, source and metadata.

## GPU host

Use a clean folder, Python 3.12 or 3.13, CUDA-enabled PyTorch, NumPy, SciPy and
Matplotlib. Record the environment with python -m pip freeze. Extract with
python -m zipfile -e ARCHIVE.zip . then run bash v3/run.sh from the extracted root.
The script checks CUDA, runs a smoke test, trains nine jobs sequentially and creates
v32_results.zip. For one run use python -m v3.train train attention 17.

Completed directories under artifacts/v3 contain model.pt and metrics.json.
Rerunning skips completed jobs with matching seed, mode, input and weight hashes.
An interrupted job starts from epoch zero. Use v3.train.restore to load a model.
Keep hardware and software fixed across jobs. Retain the training log and package
versions with the returned ZIP. Report all seeds and evaluate closed-loop performance
separately on development drives before drawing conclusions.

## Local checks

python -m v3.train check uses 32 training and 8 validation rows, one epoch,
batch size 8, seed 17 and full model widths. All three models trained, saved,
reloaded and sampled 16 plans on CPU in the repo and a separate extracted folder.
The small run tests execution only. No full CUDA training or model selection yet.
