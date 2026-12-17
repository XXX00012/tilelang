#!/usr/bin/env bash
set -euo pipefail
cd /das/ts02/home/xianyijiang/large/GPUcompiler/tilelang
export G=/tmp/gemm22.m8jIGCXh
export CUDA_VISIBLE_DEVICES=GPU-4798e442-92f7-27cc-0c68-25910a5a4327
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$(pwd -P)"
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TILELANG_DISABLE_CACHE=0 TILELANG_CACHE_DIR="$G/cache" TILELANG_PRINT_ON_COMPILATION=0
ulimit -c 0
while kill -0 218486 2>/dev/null; do sleep 15; done
python - <<'PY'
import json
from pathlib import Path
p=Path('/tmp/gemm22.m8jIGCXh/round2')
rows=[json.loads(s) for s in (p/'trials.jsonl').read_text().splitlines()]
assert len(rows)==2048,len(rows)
assert 'EXPANSION_COMPLETE' in (p/'search.log').read_text()
PY
python "$G/round2_groups.py" > "$G/round2/group_summary.log"
python -u "$G/round2_confirm.py" > "$G/round2/confirm.log" 2>&1
export TILELANG_DISABLE_CACHE=1
python -u "$G/round2_final_command.py" > "$G/round2/final_command.log" 2>&1
python "$G/round2_record.py" > "$G/round2/record.log" 2>&1
cat "$G/round2/record.log"
