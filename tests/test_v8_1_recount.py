"""Synthetic V8.1 evidence only. No simulation, study registration or shared lock."""

from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from franka_rsi.rsi.v8_1 import recount as rc


def episodes():
    result = []
    for phase, layout, reason, route in (
        ("probe", 0, "probe_complete", "probe"),
        ("validate", 10, "stall", "parametric_law"),
        ("train", 30, "shield_abort", "safe_residual_rl"),
        ("retry", 11, "success", "safe_residual_rl"),
        ("final", 20, "success", "safe_residual_rl"),
        ("final", 21, "success", "safe_residual_rl"),
    ):
        result.append(
            dict(
                stage="sealed",
                chain=0,
                config=8150000,
                task="A",
                perturbation="drift",
                method="chain-1",
                phase=phase,
                layout=layout,
                route=route,
                reason=reason,
                steps=70,
                limit=650 if phase == "probe" else 1600,
                event=dict(t=0, tcp=[0, 0, 0], force=0)
                if reason in ("stall", "shield_abort")
                else None,
                teacher_steps=0,
                peak_n=3.0,
                warnings=0,
                abort_requested=reason == "shield_abort",
            )
        )
    return result


def physical():
    n = 70
    checks = np.zeros((n, 8))
    checks[0, [0, 5]] = [0.05, 1.0]
    checks[-61:, 0] = 0.079
    checks[-61:, 3] = 1e-7
    checks[-61:, [4, 7]] = 1
    record = dict(
        task="D",
        scene=dict(distance=0.079, first=0.042, crest=0.005),
        reason="success",
        steps=n,
        crossing=[1, 10],
        stable_steps=61,
        peak_n=3.0,
        error_m=0.0,
    )
    return record, {"checks": checks, "forces": np.full(n, 3.0)}


def sealed():
    rows = []
    for tags in sorted(rc.sampling_frame()):
        if tags[0] != "sealed":
            continue
        row = dict(zip(rc.TAGS, tags))
        rep = row["config"] % 10
        child = row["method"] == "chain-1"
        failed = int(rep == 0 and row["method"] != "always_safe_rl")
        switched = int(child and failed)
        passed = int(child or rep >= 5)
        rows.append(
            dict(
                **row,
                strict=passed,
                safe_sr=0.5 + passed / 2,
                initial="parametric_law",
                final="safe_residual_rl" if switched else "parametric_law",
                failed=failed,
                switched=switched,
                rescued=switched,
                steps=4000 + rep - 250 * child,
                teacher_steps=0,
                shield_abort=0,
                hard_overload=0,
                timeout=0,
            )
        )
    return rows


def test_registered_arms_disjoint_and_no_d_before_seal():
    frame = rc.sampling_frame()
    assert Counter(tags[0] for tags in frame) == dict(
        gate=120, dev=270, promo=360, sealed=1360
    )
    registered = {}
    for stage, chain, config, task, perturbation, method in frame:
        identity = stage, chain, task, perturbation
        assert registered.setdefault(config, identity) == identity
        if task == "D":
            assert stage == "sealed"
    assert len(registered) == 24 + 90 + 90 + 80


def test_retry_after_soft_stop_cannot_erase_overload_or_timeout():
    rows = episodes()
    result = rc.score(rows, failed=1)
    assert (
        result["strict"]
        == result["rescued"]
        == result["failed"]
        == result["switched"]
        == 1
    )
    assert result["steps"] == 420 and result["safe_sr"] == 1
    assert result["train_abort"] == result["shield_abort"] == 1
    for change in (
        dict(reason="timeout", steps=1600),
        dict(reason="force_limit", peak_n=15.0),
        dict(reason="forbidden_collision"),
        dict(reason="bounds"),
    ):
        scored = rc.score([*rows[:2], {**rows[2], **change}, *rows[3:]], failed=1)
        assert scored["strict"] == scored["rescued"] == 0
        assert scored["safe_sr"] == 1 and scored["steps"] == 350 + change.get(
            "steps", 70
        )
    with pytest.raises(ValueError, match="evaluation protocol"):
        rc.score(rows[:-1], failed=1)
    with pytest.raises(ValueError, match="hidden timeout"):
        rc.check_episode(dict(rows[2], steps=1600))
    with pytest.raises(ValueError, match="teacher billing"):
        rc.check_episode(dict(rows[2], teacher_steps=70))
    with pytest.raises(ValueError, match="teacher billing"):
        rc.check_episode(dict(rows[-1], method="oracle_bc_ref", teacher_steps=70))
    train = [dict(rows[2], layout=30 + i, steps=1500) for i in range(12)]
    with pytest.raises(ValueError, match="configuration budget"):
        rc.score([*rows[:2], *train, *rows[3:]], failed=1)


def test_first_validation_uses_public_observations():
    obs = np.zeros((4, 13))
    assert rc.public_failure(obs, None) == 0
    assert rc.public_failure(obs, {"t": 0.1}) == 1
    assert rc.public_failure(obs[-3:], None) == 1
    for col, limit in ((9, 0.04), (6, 0.006), (3, 0.003)):
        changed = obs.copy()
        changed[-2 if col == 6 else -1 :, col] = limit
        assert rc.public_failure(changed, None) == 1


def test_stability_and_first_crossing_from_samples():
    row, data = physical()
    rc.verify_physics(row, data)
    data["checks"][0, 5] = 0
    with pytest.raises(ValueError, match="engagement"):
        rc.verify_physics(row, data)
    data["checks"][0, 5] = 1
    data["checks"][-61, 3] = 1.01e-7
    with pytest.raises(ValueError, match="stable verdict"):
        rc.verify_physics(row, data)
    data["checks"][-61, 3] = 0
    data["forces"][0] = 15.0
    with pytest.raises(ValueError, match="force veto"):
        rc.verify_physics(dict(row, peak_n=15.0), data)
    data["forces"][[0, -1]] = [3.0, 15.0]
    rc.verify_physics(
        dict(row, reason="force_limit", peak_n=15.0, stable_steps=60), data
    )


def test_pooled_strata_and_conditional_denominators():
    rows = sealed()
    np.random.default_rng(100).shuffle(rows)
    effects, matrix = rc.statistics(rows)
    assert len(effects) == 6 * 18 * 11
    d = {
        (r["baseline"], r["metric"]): r
        for r in effects
        if r["scope"] == "D" and r["method"] == "pooled"
    }
    rng = np.random.default_rng(810401)
    draws = np.hstack([rng.integers(10, size=(10000, 10)) for _ in range(2)])
    strict = d["U0", "strict"]
    assert strict["estimate"] == pytest.approx(10)
    assert [strict["low"], strict["high"]] == pytest.approx(
        np.percentile((draws < 5).mean(axis=1) * 20, [2.5, 97.5])
    )
    assert d["U0", "steps"]["low"] == d["U0", "steps"]["high"] == 50
    assert d["matched_hold", "steps"]["low"] == d["matched_hold", "steps"]["high"] == 50
    assert next(
        r["estimate"]
        for r in effects
        if r["scope"] == "all"
        and r["method"] == "chain-1"
        and r["baseline"] == "hold-1"
        and r["metric"] == "strict"
    ) == pytest.approx(50)
    assert (
        sum(
            r["count"]
            for r in matrix
            if r["method"] == "matched_hold" and r["scope"] == "all"
        )
        == 80
    )
    assert d["U0", "rescue_rate"]["valid_draws"] == (draws == 0).any(axis=1).sum()
    assert d["always_safe_rl", "rescue_rate"]["base_value"] == "NA"
    assert d["always_safe_rl", "rescue_rate"]["valid_draws"] == 0
    assert d["always_safe_rl", "rescue_rate"]["value"] == pytest.approx(20)
    assert sum(
        r["fraction"] for r in matrix if r["method"] == "pooled" and r["scope"] == "all"
    ) == pytest.approx(1)


@pytest.mark.parametrize(
    "field, value",
    [
        ("initial", "safe_residual_rl"),
        ("failed", 0),
        ("final", "safe_residual_rl"),
        ("switched", 1),
        ("rescued", 1),
    ],
)
def test_hold_is_paired_before_retry_and_cannot_switch(field, value):
    rows = sealed()
    hold = next(r for r in rows if r["method"] == "hold-1" and r["failed"])
    hold[field] = value
    with pytest.raises(ValueError, match="hold"):
        rc.statistics(rows)


def archived_group(tmp_path):
    group = episodes()
    for row in group:
        won = row["reason"] == "success"
        _, data = physical()
        data["checks"][:, 4:] = [0, 0, 0, 1]
        if not won:
            data["checks"][:, :7] = 0
        qpos = np.zeros((8, 13))
        qpos[1:, 9] = data["checks"][9::10, 0]
        trace = tmp_path / f"layout-{row['layout']}.npz"
        np.savez(
            trace,
            **data,
            action=np.zeros((7, 3)),
            obs=np.zeros((7, 13)),
            tool=np.zeros((70, 4)),
            qpos=qpos,
        )
        row.update(
            scene=dict(
                kind="drawer_v81",
                seed=8150000,
                index=815000000 + row["layout"],
                distance=0.079,
            ),
            trace=trace.name,
            trace_sha256=rc.sha(trace.read_bytes()),
            crossing=[None, None],
            stable_steps=61 if won else 0,
            error_m=0.0 if won else -0.079,
        )
    (tmp_path / "episodes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in group)
    )
    return dict(
        zip(rc.TAGS, rc.key(group[0])),
        **rc.score(group, failed=1),
        action="switch_to_safe_rl_warmstart",
    )


def test_ledger_recounts_first_validation_and_failed_support(tmp_path, monkeypatch):
    decision = archived_group(tmp_path)
    monkeypatch.setattr(rc, "sampling_frame", lambda: {rc.key(decision)})
    costs = {"sealed": dict(episodes=6, steps=420, teacher_steps=0)}
    (tmp_path / "budget.json").write_text(json.dumps(costs))
    ledger = tmp_path / "decisions.jsonl"
    ledger.write_text(json.dumps(decision) + "\n")
    assert rc.ledgers(tmp_path) == ([decision], costs)
    ledger.write_text(json.dumps(dict(decision, failed=0)) + "\n")
    with pytest.raises(ValueError, match="recounted failed"):
        rc.ledgers(tmp_path)
    ledger.write_text((json.dumps(decision) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate decision"):
        rc.ledgers(tmp_path)
    (tmp_path / "layout-10.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="trace digest"):
        rc.ledgers(tmp_path)


def test_isolated_negative_controls_and_hash_chain(tmp_path):
    for script in ("recount.py", "negative_controls.py"):
        shutil.copyfile(Path(rc.__file__).with_name(script), tmp_path / script)
    sample = archived_group(tmp_path)
    rows = sealed()
    rows = [sample, *[r for r in rows if rc.key(r) != rc.key(sample)]]
    (tmp_path / "decisions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    for name, records in zip(
        ("effects.csv", "route_switch_matrix.csv"), rc.statistics(rows)
    ):
        with (tmp_path / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    def digest(name):
        return rc.sha((tmp_path / name).read_bytes())

    def save(name, hour, **data):
        (tmp_path / name).write_text(
            json.dumps(dict(utc=f"2026-01-01T0{hour}:00:00Z", **data))
        )

    save("manifest.json", 1)
    save("freeze.json", 2, manifest_sha256=digest("manifest.json"))
    save("sealed_lock.json", 3, freeze_sha256=digest("freeze.json"))
    save(
        "receipt.json",
        4,
        lock_sha256=digest("sealed_lock.json"),
        hashes={name: digest(name) for name in ("episodes.jsonl", "decisions.jsonl")},
    )
    before = {p.name: digest(p.name) for p in tmp_path.iterdir()}
    result = json.loads(
        subprocess.check_output(
            [sys.executable, "-I", "negative_controls.py"], cwd=tmp_path
        )
    )
    assert result["verified"] and result["count"] >= 22
    assert {
        "switch_disabled",
        "changed_hold_validation",
        "changed_hold_initial",
    } <= result["rejected"].keys()
    assert before == {p.name: digest(p.name) for p in tmp_path.iterdir()}
    (tmp_path / "episodes.jsonl").write_text("")
    with pytest.raises(ValueError, match="artifact digest episodes"):
        rc.integrity(tmp_path)
