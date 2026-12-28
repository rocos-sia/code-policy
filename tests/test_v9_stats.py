"""Synthetic decisions, episodes and traces only. No simulator or task generator."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from franka_rsi.rsi.v9 import chart, recount as rc


@pytest.fixture(scope="module")
def rows():
    data = []
    for suite, n in rc.PER_STRATUM.items():
        for perturbation in ("nominal", "drift"):
            for k in range(n):
                seed = len(data) // len(rc.ARMS)
                for method, chain in rc.ARMS:
                    child = (
                        method == "U1" or (method == rc.BLIND and suite == "stream")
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
                            distractor_skip=int(child),
                            distractor_steps=0 if child else 20,
                            episode_count=1,
                            steps=90 + 2 * k - 10 * child,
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


def samples(ep):
    steps = ep["steps"]
    ticks = (steps + 9) // 10
    checks = np.zeros((steps, 4))
    checks[:, 0] = 0.06
    if ep["reason"] == "success":
        checks[-61:] = [0.0, 0.0, 0.0, 1.0]
    return dict(
        clock=np.arange(1, steps + 1) / 200,
        totals=np.full(steps, 3.0),
        checks=checks,
        force=np.zeros(ticks + 1),
        action=np.zeros((ticks, 3)),
        qpos=np.zeros((ticks + 1, 13)),
        contacts=np.full(steps, -1),
    )


def synthetic_archive(root, rows):
    with (
        (root / "decisions.jsonl").open("w") as decisions,
        (root / "episodes.jsonl").open("w") as episodes,
    ):
        for out in (decisions, episodes):
            print(json.dumps({"stage": "dev"}), file=out)
        for row in rows:
            group = deployment(row)
            for ep in group:
                print(json.dumps(ep), file=episodes)
            if row["task"] != "stream":
                trace = root / f"{row['steps']}-{row['strict']}.npz"
                if not trace.exists():
                    np.savez(trace, **samples(group[0]))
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
    assert len(effects) == len(tables["effects.csv"]) == (7 + 12 + 3 * 10) * 6 * 6
    # Independently resample the paired effects directly, in fixed stratum order.
    rng = np.random.default_rng(910401)
    gains = [rng.integers(n, size=(10_000, n)) % 2 for n in (20, 20, 10, 10, 10, 10)]
    for scope, blocks in (
        ("all", gains),
        ("stream", gains[:2]),
        ("T5", gains[2:4]),
        ("T6", gains[4:]),
        ("combo", gains[2:]),
    ):
        gain = np.hstack(blocks).mean(axis=1)
        expected = np.array([0.5, *np.percentile(gain, (2.5, 97.5))])
        for chain, factor in ((1, 1), (2, 0), ("mean", 0.2)):
            for baseline in ("U0", rc.BLIND):
                if baseline == rc.BLIND and scope in ("stream", "all"):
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
    assert effects["all", "mean", rc.BLIND, "steps"]["estimate"] == pytest.approx(1)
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
    assert len(tables["retention_matrix.csv"]) == 17 * 5
    assert len(tables["composition_discovery_matrix.csv"]) == 17 * 3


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
    chart.draw(tmp_path)
    assert (tmp_path / "effects.png").read_bytes().startswith(b"\x89PNG")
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
    assert result["count"] >= 20
    assert before == digests()
    table = tmp_path / "effects.csv"
    table.write_bytes(table.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed effects.csv"):
        rc.verify_table(table, tables["effects.csv"])
