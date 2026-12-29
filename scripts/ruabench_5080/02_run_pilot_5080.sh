#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
start_runtime pilot
start_policy
out="$RESULTS/pilot-$(date +%s)"
for mode in offline low medium realtime; do
    for task in C-TR-01 W-U07 W-U17 D-LEAK-02 TRACK-PACK-01 W-U12 BALL-REFLECT-01; do
        trial="$out/$mode/$task"
        python -m ruabench eval --spec "$PKG.spec" --task "$task" --seed 42 \
            --checkpoint rsi-v10-deterministic --difficulty "$mode" --output "$trial"
        python -m "$PKG.leaderboard_report" gate "$trial" "$mode"
    done
done
python -m "$PKG.leaderboard_report" pilot "$out"
