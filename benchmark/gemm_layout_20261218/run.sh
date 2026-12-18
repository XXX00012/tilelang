#!/usr/bin/env bash
# Run from any directory. Pass the GPU by UUID or by CUDA ordinal.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to a single free GPU}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
export TILELANG_DISABLE_CACHE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TILELANG_LAYOUT_COST_MODEL
sandbox="$(mktemp -d)"
trap 'rm -rf -- "$sandbox"' EXIT
cp -R tilelang "$sandbox/"
for name in build 3rdparty VERSION src version_provider.py .git_commit.txt; do
    if [[ -e "$name" ]]; then ln -s "$PWD/$name" "$sandbox/$name"; fi
done
opts=tilelang/cuda/compile_options
if [[ ! -e "$sandbox/$opts/ptxas.py" ]]; then
    git show 45c74fbc:"$opts/ptxas.py" > "$sandbox/$opts/ptxas.py"
fi
# None delegates all non-layout decisions to TileLang and the toolchain.
for name in ptxas tir kernel schedule; do
    printf '\n%s_VALUES = dict.fromkeys(%s_VALUES)\n' "${name^^}" "${name^^}" >> "$sandbox/$opts/$name.py"
done
cat >> "$sandbox/$opts/layout.py" <<'PY'

LAYOUT_VALUES.update(selection="auto", default_candidate=0, choices={}, dump_dir=None)
if os.environ.get("GEMM_LAYOUT_CONFIG"):
    LAYOUT_VALUES.update(json.loads(Path(os.environ["GEMM_LAYOUT_CONFIG"]).read_text()))
PY
# A local editable installation can intercept imports ahead of PYTHONPATH.
cat > "$sandbox/sitecustomize.py" <<'PY'
import sys
sys.meta_path[:] = [x for x in sys.meta_path if type(x).__module__ != "_editable_skbc_tilelang"]
PY
export PYTHONPATH="$sandbox:$PWD"
unset GEMM_LAYOUT_CONFIG
case "${1:-search}" in
    example)
        if [[ -n "${2:-}" ]]; then export GEMM_LAYOUT_CONFIG="$2"; fi
        python examples/gemm/example_gemm.py
        ;;
    search) python -u "$here/search.py" "${@:2}" ;;
    *) echo 'Usage: run.sh [example [config.json] | search [output_directory]]' >&2; exit 2 ;;
esac
