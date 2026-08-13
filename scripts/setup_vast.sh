#!/usr/bin/env bash
# One-shot setup for a vast.ai instance running pytorch/pytorch:2.x-cuda12.x.
# Run after rsyncing this repo to the box (e.g. /workspace/nexus-16).
#
# Verify the host driver/CUDA version first:
#   nvidia-smi
# If `CUDA Version` is < 12.1, edit requirements-gpu.txt to a matching wheel.

set -euo pipefail
cd "$(dirname "$0")/.."

python -m pip install --upgrade pip
python -m pip install -r requirements-gpu.txt
python -m pip install -e .

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY

mkdir -p runs

echo "ready. example sweep:"
echo "  for arm in a b; do for seed in 0 1 2; do"
echo "    python scripts/train_remote.py --arm \$arm --seed \$seed --cycles 10"
echo "  done; done"
echo "  python scripts/aggregate_runs.py --runs-dir runs"
