#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__,torch.cuda.get_device_name())'
python -u -m v3.train check
python -u -m v3.train all
python -m zipfile -c v32_results.zip artifacts/v3/{flat,mean,attention}_{17,37,73}
