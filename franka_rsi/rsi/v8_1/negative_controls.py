"""In-memory V8.1 audit challenges. Run python -I negative_controls.py [archive].

Only the sibling, standalone recount is executed. Mutations are never written
back to the archive and no simulation or fresh evaluation is requested.
"""

import json
from pathlib import Path
from runpy import run_path
import sys
from types import SimpleNamespace

import numpy as np


def run(root):
    root = Path(root).resolve()
    rc = SimpleNamespace(**run_path(str(Path(__file__).with_name("recount.py"))))
    rejected = {}

    def reject(name, expected, check, *args):
        try:
            check(*args)
        except ValueError as exc:
            if expected not in str(exc):
                raise
            rejected[name] = str(exc)
        else:
            raise AssertionError(f"Undetected mutation {name}")

    rc.integrity(root)
    manifest, freeze, lock, receipt = [
        rc.obj(root / f"{name}.json")
        for name in ("manifest", "freeze", "sealed_lock", "receipt")
    ]
    reject(
        "premature_opening",
        "opening order",
        rc.verify_order,
        manifest,
        freeze,
        dict(lock, utc="1970-01-01T00:00:00Z"),
        receipt,
    )
    reject(
        "changed_freeze",
        "artifact digest",
        rc.verify_hashes,
        root,
        {"freeze.json": rc.sha(b"changed freeze")},
    )
    reject("escaped_archive", "nonlocal artifact", rc.local, root, "../episodes.jsonl")

    rows = [d for d in rc.stream(root / "decisions.jsonl") if d["stage"] == "sealed"]
    effects, matrix = rc.statistics(rows)
    reject("missing_arm", "incomplete pairing", rc.statistics, rows[1:])
    reject("duplicate_arm", "duplicate sealed arm", rc.statistics, [*rows, rows[0]])
    hold = next(d for d in rows if d["method"] == "hold-1")
    chain = next(
        d for d in rows if d["method"] == "chain-1" and d["config"] == hold["config"]
    )
    reject(
        "changed_hold_validation",
        "unmatched hold",
        rc.check_hold,
        chain,
        dict(hold, failed=1 - hold["failed"]),
    )
    reject(
        "changed_hold_initial",
        "unmatched hold",
        rc.check_hold,
        chain,
        dict(hold, initial="unshielded_es_rl"),
    )
    reject(
        "switch_disabled", "hold switched", rc.check_hold, chain, dict(hold, switched=1)
    )
    for path, expected, fields, field in (
        ("effects.csv", effects, ("scope", "method", "baseline", "metric"), "low"),
        (
            "route_switch_matrix.csv",
            matrix,
            ("scope", "method", "initial", "final"),
            "count",
        ),
    ):
        rc.verify_table(root / path, expected, fields)
        expected[0][field] += 1
        reject(
            f"changed_{field}",
            f"changed {path} {field}",
            rc.verify_table,
            root / path,
            expected,
            fields,
        )

    sample = next(d for d in rows if d["method"] != "oracle_bc_ref" and d["strict"])
    episodes = [
        r for r in rc.stream(root / "episodes.jsonl") if rc.key(r) == rc.key(sample)
    ]
    validation = next(r for r in episodes if r["phase"] == "validate")
    failed = rc.verify_trace(root, validation)
    rc.check_decision(sample, episodes, failed)
    for field in (
        "steps",
        "strict",
        "shield_abort",
        "hard_overload",
        "failed",
        "rescued",
    ):
        changed = sample[field] - 1 if sample[field] else 1
        reject(
            f"wrong_{field}",
            f"recounted {field}",
            rc.check_decision,
            {**sample, field: changed},
            episodes,
            failed,
        )
    reject("missing_final", "evaluation protocol", rc.score, episodes[:-1], failed)
    last = episodes[-1]
    reject(
        "teacher_at_evaluation",
        "teacher billing",
        rc.check_episode,
        dict(last, teacher_steps=last["steps"]),
    )
    reject(
        "hidden_overload", "force verdict", rc.check_episode, dict(last, peak_n=15.0)
    )
    reject(
        "hidden_timeout",
        "hidden timeout",
        rc.check_episode,
        dict(last, steps=1600, reason="stall"),
    )

    rc.verify_trace(root, last)
    with np.load(rc.local(root, last["trace"]), allow_pickle=False) as raw:
        data = {k: raw[k] for k in ("forces", "checks")}
    data["checks"][-61, 6] = 1
    reject("short_stability", "stable verdict", rc.verify_physics, last, data)
    data["checks"][-61, 6] = 0
    data["forces"][0] = 15.0
    reject(
        "early_force_veto",
        "force veto",
        rc.verify_physics,
        dict(last, peak_n=15.0),
        data,
    )
    return dict(verified=True, count=len(rejected), rejected=rejected)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(json.dumps(run(path), indent=2, allow_nan=False))
