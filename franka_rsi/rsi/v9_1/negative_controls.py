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

    for seed in (99_999_999, 200_000_000):
        reject(
            f"sealed_range_{seed}",
            "sealed range",
            rc.paired,
            [dict(row, config=seed), *rows[1:]],
        )
    diagnostic = list(rc.sealed(root / "decisions.jsonl", "diagnostic"))
    reject(
        "omitted_diagnostic",
        "incomplete diagnostic",
        rc.diagnostic_effects,
        diagnostic[1:],
    )
    reject(
        "duplicate_diagnostic",
        "duplicate diagnostic",
        rc.diagnostic_effects,
        [*diagnostic, diagnostic[0]],
    )
    for key, value in (("chain", 1), ("config", 10_000_000), ("task", "T7")):
        reject(
            f"diagnostic_{key}",
            "invalid diagnostic arm",
            rc.diagnostic_effects,
            [dict(diagnostic[0], **{key: value}), *diagnostic[1:]],
        )
    reject(
        "diagnostic_policy",
        "unmatched diagnostic",
        rc.diagnostic_effects,
        [dict(diagnostic[0], policy_sha256="forged"), *diagnostic[1:]],
    )

    legacy = next(r for r in rows if r["task"] == "T7" and r["method"] == rc.LEGACY)
    for field, message in (
        ("policy_sha256", "unmatched policy"),
        ("knowledge_sha256", "unmatched knowledge"),
        ("scene", "unmatched scene"),
    ):
        reject(
            f"legacy_{field}",
            message,
            rc.paired,
            [dict(r, **{field: "forged"}) if r is legacy else r for r in rows],
        )
    reject(
        "no_T7_legacy",
        "incomplete pairing",
        rc.paired,
        [r for r in rows if r is not legacy],
    )

    blind = next(r for r in rows if r["task"] == "stream" and r["method"] == rc.BLIND)
    reject(
        "unmatched_blind",
        "unmatched stream",
        rc.paired,
        [dict(r, steps=r["steps"] + 1) if r is blind else r for r in rows],
    )
    legacy_stream = next(
        r for r in rows if r["task"] == "stream" and r["method"] == rc.LEGACY
    )
    reject(
        "unmatched_legacy",
        "unmatched stream",
        rc.paired,
        [dict(r, steps=r["steps"] + 1) if r is legacy_stream else r for r in rows],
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
    for name, message in (
        ("order_correct", "release order"),
        ("distractor_skip", "distractor contacts"),
        ("recontact_hard", "recontact verdict"),
    ):
        reject(
            f"forged_{name}",
            message,
            rc.check_composition,
            dict(row, **{name: 1 - row[name]}),
            ep,
            data,
        )
    reject(
        "false_contact_id",
        "contact identity",
        rc.check_composition,
        row,
        ep,
        dict(data, contacts=np.full(ep["steps"], 99)),
    )
    reject(
        "truncated_shield",
        "contact sampling",
        rc.verify_physics,
        ep,
        dict(data, guard=data["guard"][:-1]),
    )
    reject(
        "truncated_tip",
        "contact sampling",
        rc.verify_physics,
        ep,
        dict(data, tip_force=data["tip_force"][:-1]),
    )
    for index, name in ((2, "future_force"), (5, "uncapped_guard")):
        altered = data["guard"].copy()
        altered[0, index] += 1
        reject(name, "guard projection", rc.check_guard, row, dict(data, guard=altered))
    reject(
        "shifted_travel",
        "target travel",
        rc.check_composition,
        row,
        ep,
        dict(data, travel=data["travel"] + 0.001),
    )
    force = data["force"].copy()
    force[-1] += 1
    reject(
        "changed_peak",
        "contact sampling",
        rc.verify_physics,
        ep,
        dict(data, force=force),
    )
    reject(
        "truncated_gates",
        "contact sampling",
        rc.verify_physics,
        ep,
        dict(data, gates=data["gates"][:, :1]),
    )
    success = next((r for r in rows if r["task"] == "T7" and r["strict"]), None)
    if success is not None:
        (episode,) = groups[rc.identity(success)]
        with np.load(root / success["trace"], allow_pickle=False) as archive:
            t7 = dict(archive)
        t7["gates"][-1, 1] = False
        reject("false_T7_success", "T7 gate crossing", rc.verify_physics, episode, t7)
    data["totals"][0] = 15.0
    reject("early_force", "trace force veto", rc.verify_physics, ep, data)
    data["clock"][1] = data["clock"][0]
    reject("time_reset", "trace sampling", rc.verify_physics, ep, data)

    for name, column in (
        ("effects.csv", "low"),
        ("diagnostic_effects.csv", "high"),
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
