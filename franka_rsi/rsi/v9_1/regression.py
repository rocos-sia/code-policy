"""Retest the retained slider, lever and cup dispatch used in V8.1.

Every deployment uses the same frozen pre-V8 entry for these tasks. This
checks retention through dispatch, not transfer of the interlock policy.
"""

import csv
import json
from pathlib import Path

from ..v7_2 import host, protocol
from ..v8.host import KNOWLEDGE

FIRST_SEED = 9370000


def run(root: Path):
    """Run each matched case afresh and keep all support and evaluation traces."""
    root = Path(root)
    (root / "traces").mkdir(exist_ok=True)
    records = []
    baseline = {}
    with (root / "old_episodes.jsonl").open("x") as out:
        for chain in range(6):
            arm = f"chain-{chain}" if chain else "U0"
            for i, case in enumerate(protocol.old_cases()):
                seed = FIRST_SEED + i
                config = dict(case, seed=seed, case=f"{arm}-{seed}")
                spec = dict(mode="learn", policy=KNOWLEDGE)
                episodes, decision = host.job((root, "legacy", config, arm, spec))
                for episode in episodes:
                    print(json.dumps(episode, allow_nan=False), file=out)
                m = decision["metrics"]
                if chain == 0:
                    baseline[seed] = m
                ref = baseline[seed]
                records.append(
                    dict(
                        method="U1" if chain else "U0",
                        chain=chain,
                        task=m["kind"],
                        config=seed,
                        strict=m["strict"],
                        steps=m["total"],
                        unsafe=m["unsafe"],
                        teacher_steps=0,
                        retained=m["strict"] >= ref["strict"]
                        and m["unsafe"] <= ref["unsafe"],
                    )
                )
    with (root / "old_skill_regression.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    if len(records) != 54 or not all(r["retained"] for r in records):
        raise ValueError("Incomplete or regressed legacy dispatch")
    return records
