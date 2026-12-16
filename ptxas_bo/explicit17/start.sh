#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
cd "$root"
export CUDA_HOME=/usr/local/cuda-13.0
export LD_PRELOAD="$(g++ -print-file-name=libstdc++.so.6)"
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES="$(nvidia-smi --id="${1:?Specify an idle RTX 4090 index}" --query-gpu=uuid --format=csv,noheader)"
export TILELANG_DISABLE_CACHE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root:$root/examples/gemm:$root/ptxas_bo/scripts:${PYTHONPATH:-}" PATH="$CUDA_HOME/bin:$PATH"
export PTXAS_BO_RUN_DIR
PTXAS_BO_RUN_DIR="${2:-$(mktemp -d "$here/run.XXXXXXXX")}"
echo "$PTXAS_BO_RUN_DIR"
python -u "$root/ptxas_bo/scripts/emit.py"
python -u "$here/candidates.py"
