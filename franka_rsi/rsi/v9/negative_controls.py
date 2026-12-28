"""Challenge the sibling offline recount without modifying the archive.

Run python -I negative_controls.py [run]. All altered data stay in memory.
"""

from copy import deepcopy
import json
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace

import numpy as np


def run(root):
    root = Path(root).resolve()
    rc = SimpleNamespace(**run_path(str(Path(__file__).with_name("recount.py"))))
    tables = rc.produce(root, verify=True)
    rows = list(rc.sealed(root / "decisions.jsonl"))
    groups = rc.groups(root, rows)
    rejected = {}

    def reject(name, message, check, *args):
        try:
            check(*args)
        except ValueError as exc:
            if message not in str(exc):
                raise
            rejected[name] = str(exc)
        else:
            raise AssertionError(f"Undetected mutation {name}")

    reject("missing_arm", "incomplete pairing", rc.paired, rows[1:])
    reject("duplicate_arm", "duplicate arm", rc.paired, [*rows, rows[0]])
    row = rows[0]
    changed = dict(
        row, perturbation="drift" if row["perturbation"] == "nominal" else "nominal"
    )
    reject("moved_seed", "cross-stratum", rc.paired, [*rows, changed])
    reject("unknown_chain", "invalid arm", rc.paired, [dict(row, chain=6), *rows[1:]])

    blind = next(r for r in rows if r["task"] == "stream" and r["method"] == rc.BLIND)
    reject(
        "unmatched_blind",
        "unmatched stream",
        rc.paired,
        [dict(r, steps=r["steps"] + 1) if r is blind else r for r in rows],
    )
    row = next(r for r in rows if r["task"] == "stream")
    group = groups[rc.identity(row)]
    for field in rc.COMMON:
        reject(
            f"wrong_{field}",
            f"recounted {field}",
            rc.check_decision,
            dict(row, **{field: 0 if row[field] else 1}),
            group,
        )
    changed = deepcopy(row)
    changed["matrix"][0][0] ^= 1
    reject("forged_matrix", "recounted matrix", rc.check_decision, changed, group)
    changed = deepcopy(row)
    changed["cold"][1] ^= 1
    reject("forged_cold", "recounted cold", rc.check_decision, changed, group)
    cold = next(ep for ep in group if ep["phase"] == "cold")
    reject(
        "omitted_cold",
        "stream protocol",
        rc.check_decision,
        row,
        [ep for ep in group if ep is not cold],
    )
    reject("duplicate_cold", "stream protocol", rc.check_decision, row, [*group, cold])
    reject(
        "teacher_intervention",
        "teacher billing",
        rc.check_episode,
        dict(cold, teacher_steps=1),
    )
    reject(
        "early_timeout",
        "stream timeout",
        rc.check_episode,
        dict(cold, steps=100, stable_steps=0, peak_n=1.0, reason="timeout"),
    )

    row = next(r for r in rows if r["task"] == "T6" and r["steps"] > 1)
    (ep,) = groups[rc.identity(row)]
    reject(
        "reset_composition", "composition protocol", rc.check_decision, row, [ep, ep]
    )
    reject(
        "invalid_order", "composition outcome", rc.paired, [dict(row, order_correct=2)]
    )
    reject(
        "unbilled_distractor",
        "composition outcome",
        rc.paired,
        [dict(row, distractor_steps=row["steps"] + 1)],
    )
    reject(
        "false_success",
        "stability verdict",
        rc.check_episode,
        dict(ep, reason="success", peak_n=0.0, stable_steps=60),
    )
    reject(
        "hidden_overload",
        "force verdict",
        rc.check_episode,
        dict(ep, reason="success", peak_n=15.0),
    )
    reject(
        "outside_trace",
        "trace path",
        rc.verify_trace,
        root,
        dict(row, trace="../trace.npz"),
        ep,
    )
    reject(
        "trace_digest",
        "trace digest",
        rc.verify_trace,
        root,
        dict(row, trace_sha256=""),
        ep,
    )
    with np.load(root / row["trace"], allow_pickle=False) as archive:
        data = dict(archive)
    reject(
        "stability_count",
        "terminal stability",
        rc.verify_physics,
        dict(ep, stable_steps=ep["stable_steps"] + 1),
        data,
    )
    data["totals"][0] = 15.0
    reject("early_force", "trace force veto", rc.verify_physics, ep, data)
    data["clock"][1] = data["clock"][0]
    reject("time_reset", "trace sampling", rc.verify_physics, ep, data)

    for name, column in (
        ("effects.csv", "low"),
        ("stage3_sealed_results.csv", "strict"),
        ("retention_matrix.csv", "T1"),
        ("composition_discovery_matrix.csv", "distractor_skip"),
    ):
        expected = tables[name]
        expected[0][column] += 1
        reject(
            f"altered_{name}", f"changed {name}", rc.verify_table, root / name, expected
        )
    return dict(verified=True, count=len(rejected), rejected=rejected)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(json.dumps(run(path), indent=2, allow_nan=False))
