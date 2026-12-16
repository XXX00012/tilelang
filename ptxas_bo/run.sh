#!/usr/bin/env bash
# Run in a new directory so that original timings and generated PTX remain intact.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"
cd "$root"
gpu="${1:?Pass one free GPU index, e.g. bash ptxas_bo/run.sh 5}"
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES="$(nvidia-smi --id="$gpu" --query-gpu=uuid --format=csv,noheader)"
export CUDA_HOME=/usr/local/cuda-13.0
export PYTHONPATH="$root:$root/examples/gemm:${PYTHONPATH:-}" PATH="$CUDA_HOME/bin:$PATH"
export LD_PRELOAD="$(g++ -print-file-name=libstdc++.so.6)${LD_PRELOAD:+:$LD_PRELOAD}"
export TILELANG_DISABLE_CACHE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PTXAS_BO_RUN_DIR
PTXAS_BO_RUN_DIR="$(mktemp -d "$here/run.XXXXXXXX")"
echo "Writing results to $PTXAS_BO_RUN_DIR"
scripts="$here/scripts"
python -u "$scripts/emit.py"
python -u "$scripts/assemble.py"
python -u "$scripts/search.py"
python -u "$scripts/expand.py"
python -u "$scripts/search.py" --source combined.jsonl --history search.jsonl --dest refine.jsonl --batches 12
cat "$PTXAS_BO_RUN_DIR/search.jsonl" "$PTXAS_BO_RUN_DIR/refine.jsonl" > "$PTXAS_BO_RUN_DIR/history.jsonl"
python -u "$scripts/search.py" --source combined.jsonl --history history.jsonl --dest coverage.jsonl --batches 128
for stage in shortlist verify equivalent aliases compare report; do
    python -u "$scripts/$stage.py"
done
