#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -c 'import torch; print(torch.__version__,torch.cuda.get_device_name(0))'
python -u -m v39.train check
python -u -m v39.train all
