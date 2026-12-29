#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
BASE=${V10_HOME:-"$HOME/rua5080"}
export RUABENCH_ROOT="$BASE/RUABench"
CODE="$BASE/code-policy"
export RUABENCH_USD_ASSETS=${RUABENCH_USD_ASSETS:-"$BASE/assets"}
RESULTS="$BASE/results"
PKG=franka_rsi.rsi.v10_ruabench
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$RUABENCH_ROOT:$CODE"
export CUDA_VISIBLE_DEVICES=0 RSI_V10_ENDPOINT=http://127.0.0.1:8780
mkdir -p "$RESULTS"
cleanup() {
    if [[ -n ${pid:-} ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; fi
    if [[ -n ${monitor:-} ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" || true; fi
}
start_runtime() {
    cd "$RUABENCH_ROOT"
    [[ $(git rev-parse HEAD) == 6a2f0845b0ec2532c1851e2f3bf6b33c5f51b0eb ]]
    [[ -f "$RUABENCH_USD_ASSETS/ASSET_VERSION.json" ]]
    source .venv-isaac/bin/activate
    exec 9>"$BASE/gpu0.lock"
    flock -n 9 || { echo "GPU 0 suite already running" >&2; exit 1; }
    trap cleanup EXIT
    nvidia-smi --query-gpu=timestamp,name,driver_version,memory.used,memory.total,utilization.gpu --format=csv -l 2 > "$RESULTS/$1-gpu-$(date +%s).csv" &
    monitor=$!
}
start_policy() {
    python -m "$PKG" serve --port 8780 --brain deterministic >"$RESULTS/server.log" 2>&1 &
    pid=$!
    for ((i=0; i<60; i++)); do
        sleep 1
        kill -0 "$pid" || { cat "$RESULTS/server.log" >&2; exit 1; }
        if curl --noproxy '*' -fsS --max-time 2 "$RSI_V10_ENDPOINT/metadata" >/dev/null; then return 0; fi
    done
    echo 'V10 policy startup timeout' >&2
    exit 1
}
