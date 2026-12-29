#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
start_runtime suite
suite=${RUABENCH_SUITE:-"$BASE/layouts"}
python -m "$PKG.leaderboard_report" preflight "$suite"
start_policy
out="$RESULTS/panda42"
digest=$(cd "$CODE" && sha256sum franka_rsi/rsi/v10_ruabench/*.py skill_library/v10/program.json | sha256sum | cut -c1-16)
python -m ruabench eval --spec "$PKG.spec" --suite "$suite" --embodiment panda_gripper \
    --gpu 0 --asset-root "$RUABENCH_USD_ASSETS" --checkpoint "rsi-v10-$digest" \
    --speeds offline,low,medium,realtime --output "$out"
python -m "$PKG.leaderboard_report" suite "$out"
