"""Synthetic decisions, episodes and traces only. No simulator or task generator."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from franka_rsi.rsi.v9_1 import recount as rc


@pytest.fixture(scope="module")
def rows():
    data = []
    for suite, n in rc.PER_STRATUM.items():
        for perturbation in ("nominal", "drift"):
            for k in range(n):
                seed = 100_000_000 + len(data) // len(rc.ARMS)
                for method, chain in rc.ARMS:
                    child = (
                        method == "U1" or (method in rc.MATCHED and suite == "stream")
                    ) and chain == 1
                    passed = int(k % 2 == 0 or child)
                    row = dict(
                        stage="sealed",
                        task=suite,
                        config=seed,
                        method=method,
                        chain=chain,
                        perturbation=perturbation,
                        strict=passed,
                        policy_sha256=f"{chain:064x}",
                        teacher_steps=0,
                        timeout=0,
                        hard_overload=0,
                        shield_abort=0,
                    )
                    if suite == "stream":
                        m = [[int(t <= i + 1) for t in range(4)] for i in range(4)]
                        m[-1][k % 3] = passed
                        row.update(
                            cold=[0] * 4,
                            matrix=m,
                            episode_count=28,
                            steps=28 * 70 + 2 * k - 10 * child,
                        )
                    else:
                        row.update(
                            order_correct=passed,
                            recontact_hard=0,
                            knowledge_sha256="c" * 64,
                            peak_n=3.0,
                            reason="success" if passed else "exhausted",
                            scene=dict(
                                pos={"target": [0], "lock": [], "decoy": []},
                                goal=[0.06],
                                bolts=["lock"],
                                clearance={"lock": 0.02},
                            ),
                            events=[dict(event="release", mech="lock", step=10)]
                            if passed
                            else [],
                            committed=["lock"] if passed else [],
                            cleared=["lock"] if passed else [],
                            distractor_skip=int(child),
                            distractor_steps=0 if child else 20,
                            episode_count=1,
                            steps=126 + 2 * k - 10 * child,
                        )
                    data.append(row)
    np.random.default_rng(39).shuffle(data)
    return data


def deployment(row):
    identity = {
        k: row[k] for k in ("stage", "config", "chain", "perturbation", "method")
    }
    identity.update(suite=row["task"], teacher_steps=0, peak_n=3.0)
    if row["task"] != "stream":
        return [
            dict(
                **identity,
                phase="compose",
                task=row["task"],
                steps=row["steps"],
                reason="success" if row["strict"] else "exhausted",
                stable_steps=61 * row["strict"],
                crest=[True, True],
                shield_abort=0,
            )
        ]
    records = []
    for i, stage in enumerate([row["cold"], *row["matrix"]]):
        base = dict(identity, checkpoint=i, trace_sha256="a" * 64, steps=70)
        if i:
            for phase, reason in (
                ("probe", "probe_complete"),
                ("validate", "released_miss"),
            ):
                records.append(
                    dict(
                        base,
                        phase=phase,
                        task=f"T{i}",
                        reason=reason,
                        stable_steps=0,
                        layout=0 if phase == "probe" else 10,
                        limit=750 if phase == "probe" else 1600,
                    )
                )
        tests = list(zip(rc.STREAM_TASKS, stage))
        if i:
            tests.insert(0, tests.pop(i - 1))
        for task, passed in tests:
            records.append(
                dict(
                    base,
                    phase="cold" if i == 0 else "matrix",
                    layout=20,
                    limit=1600,
                    task=task,
                    reason="success" if passed else "released_miss",
                    stable_steps=61 * passed,
                )
            )
    records[0]["steps"] += row["steps"] - len(records) * 70
    return records


def samples(ep, touch=0):
    steps = ep["steps"]
    ticks = (steps + 9) // 10
    checks = np.zeros((steps, 4))
    checks[:, 0] = -0.06
    if ep["reason"] == "success":
        checks[-61:] = [0.0, 0.0, 0.0, 1.0]
    qpos = np.zeros((ticks + 1, 13))
    contacts = np.full(steps, -1)
    contacts[:touch] = 1
    checks[:touch, 2] = 1
    if ep["reason"] == "success":
        qpos[-1, -1] = 0.025
    travel = 0.06 + checks[:, 0]
    qpos[1:, 9] = travel[np.minimum(np.arange(1, ticks + 1) * 10, steps) - 1]
    guard = np.zeros((ticks, 8))
    enabled = int(ep.get("method") != rc.LEGACY)
    guard[0] = [enabled, 1, 0, 0, 0.002, 0.001 if enabled else 0.002, 0.001, 0]
    gates = np.zeros((steps, 2), dtype=bool)
    if ep.get("suite") == "T7":
        gates[29:, 0] = True
        gates[44:, 1] = True
    return dict(
        clock=np.arange(1, steps + 1) / 200,
        totals=np.full(steps, 3.0),
        checks=checks,
        force=np.zeros(ticks + 1),
        action=np.zeros((ticks, 3)),
        qpos=qpos,
        contacts=contacts,
        tip_force=np.zeros(steps),
        travel=travel,
        gates=gates,
        guard=guard,
    )


def diagnostics(rows):
    return [
        dict(r, stage="diagnostic", config=r["config"] - 100_000_000, chain=0, method=m)
        for r in rows
        if r["task"] == "T6" and r["method"] == "U0"
        for m in (rc.GUARD, rc.LEGACY)
    ]


def synthetic_archive(root, rows):
    with (
        (root / "decisions.jsonl").open("w") as decisions,
        (root / "episodes.jsonl").open("w") as episodes,
    ):
        for out in (decisions, episodes):
            print(json.dumps({"stage": "dev"}), file=out)
        for row in [*rows, *diagnostics(rows)]:
            group = deployment(row)
            for ep in group:
                print(json.dumps(ep), file=episodes)
            if row["task"] != "stream":
                trace = (
                    root
                    / f"{row['task']}-{row['method'] == rc.LEGACY}-{row['steps']}-{row['strict']}-{row['distractor_steps']}.npz"
                )
                if not trace.exists():
                    np.savez(trace, **samples(group[0], row["distractor_steps"]))
                row = dict(
                    row,
                    trace=trace.name,
                    trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                )
            print(json.dumps(row), file=decisions)


@pytest.fixture(scope="module")
def tables(rows):
    return rc.statistics(rows)


def test_paired_intervals(tables):
    effects = {
        (r["scope"], r["chain"], r["baseline"], r["metric"]): r
        for r in tables["effects.csv"]
    }
    assert len(effects) == len(tables["effects.csv"]) == (7 + 12 + 5 * 11) * 6 * 7
    # Independently resample the paired effects directly, in fixed stratum order.
    rng = np.random.default_rng(91010401)
    gains = [rng.integers(n, size=(10_000, n)) % 2 for n in [10] * 8]
    for scope, blocks in (
        ("all", gains),
        ("stream", gains[:2]),
        ("T5", gains[2:4]),
        ("T6", gains[4:6]),
        ("T7", gains[6:]),
        ("T6+T7", gains[4:]),
        ("combo", gains[2:]),
    ):
        gain = np.hstack(blocks).mean(axis=1)
        expected = np.array([0.5, *np.percentile(gain, (2.5, 97.5))])
        for chain, factor in ((1, 1), (2, 0), ("mean", 0.2)):
            for baseline in ("U0", rc.BLIND, rc.LEGACY):
                if baseline in rc.MATCHED and scope in ("stream", "all"):
                    continue
                passed = effects[scope, chain, baseline, "strict"]
                steps = effects[scope, chain, baseline, "steps"]
                assert passed["configs"] == sum(a.shape[1] for a in blocks)
                assert [
                    passed[k] for k in ("estimate", "low", "high")
                ] == pytest.approx(expected * factor)
                # Arbitrary config-dependent episode costs cancel under pairing.
                assert [steps[k] for k in ("estimate", "low", "high")] == pytest.approx(
                    [10 * factor] * 3
                )
    assert effects["all", "mean", rc.BLIND, "steps"]["estimate"] == pytest.approx(1.5)
    assert effects["stream", "mean", rc.BLIND, "steps"]["estimate"] == 0
    assert effects["combo", "mean", rc.BLIND, "distractor_steps"]["estimate"] == 4
    assert effects["combo", "mean", rc.BLIND, "distractor_skip"][
        "estimate"
    ] == pytest.approx(0.2)


def test_continual_metrics(tables):
    summary = {
        (r["method"], r["chain"]): r
        for r in tables["stage3_sealed_results.csv"]
        if r["scope"] == "stream"
    }
    naive = summary["naive_continual", 0]
    assert naive["BWT"] == pytest.approx(-0.5 / 3)
    assert naive["BWT_low"] < naive["BWT"] < naive["BWT_high"]
    assert naive["FWT"] == 1
    assert naive["mean_retention"] == pytest.approx(1 - 0.5 / 4)
    assert naive["worst_drop"] == pytest.approx(0.2)
    assert naive["mean_worst_drop"] == pytest.approx(0.5)
    assert summary["U1", 1]["BWT"] == 0
    assert summary["U1", "mean"]["mean_retention"] == pytest.approx(0.9)
    assert len(tables["retention_matrix.csv"]) == 23 * 5
    assert len(tables["composition_discovery_matrix.csv"]) == 23 * 5


def test_missing_duplicate_and_misaligned_pair(rows):
    with pytest.raises(ValueError, match="incomplete"):
        rc.paired(rows[1:])
    with pytest.raises(ValueError, match="duplicate"):
        rc.paired([*rows, rows[0]])
    opposite = "nominal" if rows[0]["perturbation"] == "drift" else "drift"
    with pytest.raises(ValueError, match="cross-stratum"):
        rc.paired([*rows, dict(rows[0], perturbation=opposite)])


def test_stream_veto_cannot_be_hidden(rows):
    row = next(r for r in rows if r["strict"] and r["task"] == "stream")
    group = deployment(row)
    rc.check_decision(row, group)
    train = dict(
        group[4],
        phase="train",
        reason="force_limit",
        peak_n=15.0,
        layout=30,
        limit=1500,
    )
    retry = dict(group[5], phase="retry", layout=11)
    changed = [*group[:6], train, dict(train, layout=31), retry, *group[6:]]
    with pytest.raises(ValueError, match="recounted strict"):
        rc.check_decision(row, changed)
    with pytest.raises(ValueError, match="stream protocol"):
        rc.check_decision(row, [*group, group[0]])
    with pytest.raises(ValueError, match="stream protocol"):
        rc.check_decision(row, group[:-1])


def test_trace_rest_and_early_overload(rows):
    row = next(r for r in rows if r["strict"] and r["task"] == "T5")
    ep = deployment(row)[0]
    data = samples(ep)
    rc.verify_physics(ep, data)
    data["checks"][-61] = [0.006, 0, 0, 1]
    with pytest.raises(ValueError, match="false stable"):
        rc.verify_physics(ep, data)
    data["checks"][-61, 3] = 0
    with pytest.raises(ValueError, match="terminal stability"):
        rc.verify_physics(ep, data)
    data["totals"][1] = 15
    with pytest.raises(ValueError, match="force veto"):
        rc.verify_physics(dict(ep, peak_n=15.0), data)


def test_isolated_recount_and_controls(tmp_path, rows):
    synthetic_archive(tmp_path, rows)
    tables = rc.produce(tmp_path)
    for module in ("recount.py", "negative_controls.py"):
        shutil.copyfile(Path(rc.__file__).with_name(module), tmp_path / module)

    def digests():
        return {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in tmp_path.iterdir()
        }

    before = digests()
    for module in ("recount.py", "negative_controls.py"):
        result = json.loads(
            subprocess.check_output([sys.executable, "-I", module], cwd=tmp_path)
        )
        assert result["verified"]
    assert result["count"] >= 50
    assert before == digests()
    table = tmp_path / "effects.csv"
    table.write_bytes(table.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed effects.csv"):
        rc.verify_table(table, tables["effects.csv"])


def test_diagnostics_separate_from_sealed(rows):
    diagnostic = diagnostics(rows)
    table = rc.diagnostic_effects(diagnostic)
    assert len(diagnostic) == 40
    assert {r["metric"] for r in table} == set(rc.COMMON + rc.COMPOSITION)
    assert all(r["estimate"] == r["low"] == r["high"] == 0 for r in table)
    assert all(r["configs"] == 20 and r["chain"] == 0 for r in table)
    with pytest.raises(ValueError, match="invalid diagnostic"):
        rc.diagnostic_effects([rows[0]])
    with pytest.raises(ValueError, match="incomplete diagnostic"):
        rc.diagnostic_effects(diagnostic[1:])
    with pytest.raises(ValueError, match="unmatched diagnostic"):
        rc.diagnostic_effects([dict(diagnostic[0], policy_sha256="x"), *diagnostic[1:]])


def test_t7_requires_both_gates(rows):
    row = next(r for r in rows if r["strict"] and r["task"] == "T7")
    ep = deployment(row)[0]
    data = samples(ep)
    rc.verify_physics(ep, data)
    for i in (0, 1):
        data["gates"][-1, i] = False
        with pytest.raises(ValueError, match="T7 gate"):
            rc.verify_physics(ep, data)
        rc.verify_physics(dict(ep, suite="T6"), data)
        data["gates"][-1, i] = True


def test_recontact_terminal_partial_window():
    ep = dict(reason="force_limit", steps=25)
    data = samples(ep)
    contacts, tip, force = (data[k] for k in ("contacts", "tip_force", "force"))
    contacts[[1, 21, 23]] = [0, 1, 0]
    tip[[1, 21, 23]] = [0.25, 0.1, 0.25]
    force[:] = [0, 0.25, 0, 0.25]
    assert rc.recontact_hard(ep, data) == 1
    assert rc.recontact_hard(dict(ep, reason="bounds"), data) == 0
    contacts[1] = 1
    assert rc.recontact_hard(ep, data) == 0
    contacts[1] = 0
    tip[1] = 0.249
    assert rc.recontact_hard(ep, data) == 0
    tip[1] = 0.25
    force[-2] = 0.25
    assert rc.recontact_hard(ep, data) == 0
    force[-2] = 0
    force[-1] = 0.249
    assert rc.recontact_hard(ep, data) == 0
    force[-1] = tip[23] = 0.5
    tip[21] = 0.25
    contacts[[1, 21]] = [1, 0]
    assert rc.recontact_hard(ep, data) == 0


def test_paired_hard_effects(rows):
    changed = [
        dict(row, hard_overload=1, recontact_hard=1)
        if row["method"] == rc.LEGACY
        and row["task"] == "T7"
        and row["chain"] < 3
        and not row["strict"]
        else row
        for row in rows
    ]
    table = rc.statistics(changed)["effects.csv"]
    effect = {
        (r["scope"], r["chain"], r["metric"]): r
        for r in table
        if r["baseline"] == rc.LEGACY
    }
    for metric in ("hard_overload", "recontact_hard"):
        for scope, factor in (("T7", 1), ("T6+T7", 0.5), ("combo", 1 / 3)):
            for chain, scale in ((1, 1), (3, 0), ("mean", 0.4)):
                record = effect[scope, chain, metric]
                assert record["estimate"] == pytest.approx(-0.5 * factor * scale)
                assert record["low"] <= record["estimate"] <= record["high"] <= 0


def test_independent_t7_gaps(rows):
    row = next(r for r in rows if r["strict"] and r["task"] == "T7")
    ep = deployment(row)[0]
    data = samples(ep)
    data["gates"][:30, 0] = False
    data["gates"][35:, 1] = True
    with pytest.raises(ValueError, match="T7 unloaded interval"):
        rc.verify_physics(ep, data)


@pytest.mark.parametrize("method", [rc.LEGACY, "U1"])
def test_guard_projection(rows, method):
    row = next(r for r in rows if r["method"] == method and r["task"] == "T6")
    data = samples(deployment(row)[0])
    rc.check_guard(row, data)
    for field in (0, 1, 2, 5, 7):
        changed = data["guard"].copy()
        changed[0, field] += 2
        with pytest.raises(ValueError, match="guard projection"):
            rc.check_guard(row, dict(data, guard=changed))
