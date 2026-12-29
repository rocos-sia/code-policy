#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
mirror=()
if [[ ${1:-} == --use-mirror ]]; then mirror=(--use-mirror); shift; fi
[[ $# == 0 ]] || { echo 'Usage: 01_setup_5080.sh [--use-mirror]' >&2; exit 2; }
if [[ ! -d "$RUABENCH_ROOT/.git" ]]; then
    git clone https://github.com/RLinf/RUABench.git "$RUABENCH_ROOT"
    git -C "$RUABENCH_ROOT" checkout --detach 6a2f0845b0ec2532c1851e2f3bf6b33c5f51b0eb
fi
if [[ ! -d "$CODE/.git" ]]; then
    git clone https://github.com/rocos-sia/code-policy.git "$CODE"
    git -C "$CODE" checkout --detach d70c640b09974dbfbd29a284cfc8d660168b43e6
fi
[[ $(git -C "$CODE" rev-parse HEAD) == d70c640b09974dbfbd29a284cfc8d660168b43e6 ]]
# The V10 overlay is deliberately uncommitted. Copy it from the supplied bundle.
src=$(cd "$HERE/../.." && pwd -P)
if [[ "$src" != "$CODE" ]]; then
    for dir in franka_rsi/rsi/v10_ruabench skill_library/v10 scripts/ruabench_5080; do
        mkdir -p "$CODE/$dir"
        cp -R "$src/$dir/." "$CODE/$dir/"
    done
fi
cd "$RUABENCH_ROOT"
[[ $(git rev-parse HEAD) == 6a2f0845b0ec2532c1851e2f3bf6b33c5f51b0eb ]]
nvidia-smi
bash scripts/install.sh isaac "${mirror[@]}"
if [[ ! -f "$RUABENCH_USD_ASSETS/ASSET_VERSION.json" ]]; then
    bash scripts/download_assets.sh --dir "$RUABENCH_USD_ASSETS" "${mirror[@]}"
fi
start_runtime smoke
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
python -m "$PKG" check-protocol --require-tcp --output "$RESULTS/protocol"
python -m ruabench run --task C-TR-01 --check-config
python -m ruabench run --task C-TR-01 --steps 5 --output "$RESULTS/smoke-$(date +%s)"
