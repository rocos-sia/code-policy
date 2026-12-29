"""Exercise the immutable V11 legacy route under each deployed selector.

Selectors identify deployments. As in V11, dispatch to a retained skill
bypasses the new-task search. There are eight distinct cases, not 88.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


KINDS = ("slide", "lever", "drawer", "interlock")
REPORT = "old_skill_regression.json"


def _check(ok, message):
    if not ok:
        raise ValueError(f"legacy {message}")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dispatch(root, arm, kind, index):
    from ..v7_2 import host, protocol
    from ..v8.host import KNOWLEDGE
    from ..v11_autonomous_rsi import plant
    from ..v11_autonomous_rsi.policy import BASE

    if kind == "interlock":
        scene = plant.env.scene(115900 + index, "nominal", True)
        result, trace, _ = plant.assembly(scene, BASE, 8000)
        name = f"traces/legacy-{arm}-{kind}-{index}.npz"
        with (root / name).open("xb") as f:
            np.savez_compressed(f, **trace)
        success = result["reason"] == "success"
        rows = [
            dict(
                result,
                trace=name,
                role="eval",
                index=0,
                unsafe=result["peak_n"] >= 15,
                safe_success=success,
            )
        ]
        metrics = dict(total=result["steps"], strict=success)
    else:
        case = dict(
            list(protocol.old_cases())[index], kind=kind, case=f"{arm}-{kind}-{index}"
        )
        rows, decision = host.job(
            (root, "old", case, arm, dict(mode="learn", policy=KNOWLEDGE))
        )
        metrics = decision["metrics"]

    return dict(
        steps=int(metrics["total"]),
        strict=int(metrics["strict"]),
        peak_n=float(max(r["peak_n"] for r in rows)),
        traces=[r["trace"] for r in rows],
        episodes=[
            dict(
                role=r["role"],
                index=r["index"],
                steps=int(r["steps"]),
                peak_n=float(r["peak_n"]),
                reason=r["reason"],
                unsafe=bool(r["unsafe"]),
                safe_success=bool(r.get("safe_success", False)),
                sha256=_sha(root / r["trace"]),
            )
            for r in rows
        ],
    )


def gate(root, selectors, verify):
    rows = []
    freeze = verify()
    for arm, selector in selectors.items():
        for kind in KINDS:
            for index in range(2):
                before = verify()
                try:
                    result = _dispatch(root, arm, kind, index)
                finally:
                    after = verify()
                _check(before == after == freeze, "source changed")
                rows.append(
                    dict(
                        arm=arm,
                        selector=selector,
                        kind=kind,
                        index=index,
                        freeze=before,
                        after=after,
                        retained=int(result["strict"] and result["peak_n"] < 15),
                        **result,
                    )
                )
    with (root / REPORT).open("x") as f:
        json.dump(rows, f, sort_keys=True, allow_nan=False, indent=2)
    total = verify_old(root, selectors, freeze)
    _check(verify() == freeze, "gate freeze")
    return total


def verify_old(root, selectors, freeze):
    """Standalone check of coverage, episode evidence and strict retention."""
    rows = json.loads((root / REPORT).read_text())
    arms = {"U0"} | {f"U{g}-{i}" for g in (1, 2) for i in range(1, 6)}
    _check(set(selectors) == arms, "deployments")
    pending = {(a, k, j) for a in arms for k in KINDS for j in range(2)}
    seen = set()
    for row in rows:
        key = row["arm"], row["kind"], row["index"]
        _check(key in pending, "duplicate or unknown case")
        pending.remove(key)
        _check(row["selector"] == selectors[key[0]], "selector")
        _check(row["freeze"] == row["after"] == freeze, "freeze")
        ep = row["episodes"]
        single = key[1] == "interlock"
        roles = [(e["role"], e["index"]) for e in ep]
        if single:
            _check(roles == [("eval", 0)], "interlock")
        else:
            _check(
                roles[-3:] == [("validation", 10), ("eval", 20), ("eval", 21)], "eval"
            )
            _check(
                roles[:-3] in ([], [("support", 0)], [("support", 0), ("support", 1)]),
                "support",
            )
        _check(sum(e["steps"] for e in ep) == row["steps"], "steps")
        _check(max(e["peak_n"] for e in ep) == row["peak_n"] < 15, "peak")
        _check(len(ep) == len(row["traces"]), "trace count")
        for e, name in zip(ep, row["traces"]):
            _check(Path(name).parent == Path("traces") and name not in seen, "trace")
            seen.add(name)
            path = root / name
            _check(e["sha256"] == _sha(path), "trace hash")
            _check(e["steps"] > 0 and not e["unsafe"], "safety")
            if e["role"] == "support":
                _check(e["reason"] == "probe_complete", "probe")
            else:
                _check(e["safe_success"] and e["reason"] == "success", "outcome")
            with np.load(path, allow_pickle=False) as trace:
                qpos = trace["qpos"]
                _check(qpos.size and np.isfinite(qpos).all(), "qpos")
                if single:
                    forces = trace["totals"]
                    _check(
                        len(forces) == e["steps"] and forces.max() == e["peak_n"],
                        "force",
                    )
                    checks = trace["checks"]
                    _check(
                        len(checks) >= 61 and (checks[-61:, 3] > 0).all(), "stability"
                    )
        _check(row["strict"] == row["retained"] == 1, "regression")
    _check(not pending, "incomplete")
    return sum(row["steps"] for row in rows)
