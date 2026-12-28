"""Only synthetic records. No simulator, benchmark request, or shared lock access."""

from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from franka_rsi.rsi.v8 import recount as rc


def synthetic():
    rows = []
    for task_id, task in enumerate(rc.TASKS):
        for j, perturbation in enumerate(rc.PERTURBATIONS):
            for rep in range(10):
                config = 100 * task_id + 10 * j + rep
                for method in rc.METHODS:
                    child = method == "chain-1"
                    strict = int(child and rep < 5)
                    rows.append(
                        dict(
                            split="Sealed",
                            chain=0,
                            task=task,
                            perturbation=perturbation,
                            config=config,
                            method=method,
                            strict=strict,
                            safe_sr=0.5 + 0.5 * strict,
                            route=rc.ROUTES[1 + rep % 3] if child else "parametric_law",
                            steps=4000 + config - 250 * child,
                            teacher_steps=600 - 100 * child,
                        )
                    )
    return rows


def episodes(d):
    tags = {k: d[k] for k in rc.TAGS}
    sizes = [d["teacher_steps"], d["steps"] - d["teacher_steps"] - 2000, 1000, 1000]
    return [
        dict(
            **tags,
            stage=s,
            layout=j,
            steps=n,
            teacher_steps=n if s == "train" else 0,
            reason="support_complete"
            if s == "train"
            else "timeout"
            if j == 20 and not d["strict"]
            else "success",
            peak_n=5.0,
        )
        for (s, j), n in zip(
            [("train", 1), ("validation", 10), ("final", 20), ("final", 21)], sizes
        )
    ]


def test_paired_configuration_bootstrap():
    rows = synthetic()
    np.random.default_rng(532).shuffle(rows)
    tables = rc.statistics(rows)
    effects = {
        (r["scope"], r["method"], r["baseline"], r["metric"]): [
            r["estimate"],
            r["low"],
            r["high"],
        ]
        for r in tables["effects.csv"]
    }
    assert len(effects) == 8 * 6 * 7 * 5
    assert effects["all", "pooled", "U0", "steps"] == pytest.approx([50] * 3)
    assert effects[
        "parametric", "pooled", "always_dagger", "teacher_steps"
    ] == pytest.approx([20] * 3)
    assert effects[
        "nonlinear", "pooled", "hand_adaptive", "appropriate"
    ] == pytest.approx([0.2] * 3)
    assert effects["parametric", "pooled", "U0", "appropriate"] == pytest.approx(
        [-0.2] * 3
    )
    # All five frozen policies see the exact same two strata of ten unseen cases.
    rng = np.random.default_rng(880401)
    successes = sum(
        (rng.integers(10, size=(10000, 10)) < 5).sum(axis=1) for _ in range(2)
    )
    expected = np.array([0.5, *np.percentile(successes / 20, [2.5, 97.5])])
    assert effects["unseen_D", "chain-1", "U0", "strict"] == pytest.approx(expected)
    assert effects[
        "unseen_D", "pooled", "always_parametric", "strict"
    ] == pytest.approx(expected / 5)
    assert effects["unseen_D", "pooled", "U0", "safe_sr"] == pytest.approx(
        expected / 10
    )
    assert all(
        sum(r[k] for k in rc.ROUTES) == pytest.approx(1)
        for r in tables["method_selection_matrix.csv"]
    )


def test_frame_and_invalid_pairs():
    frame = rc.sampling_frame()
    assert Counter(r[0] for r in frame) == dict(
        Gate=120, Dev=360, Promo=360, Sealed=960
    )
    assert {r[0] for r in frame if r[3] == "ratchet_peg"} == {"Sealed"}
    rows = synthetic()
    with pytest.raises(ValueError, match="duplicate"):
        rc.paired(rows + rows[:1])
    with pytest.raises(ValueError, match="incomplete"):
        rc.paired(rows[1:])
    with pytest.raises(ValueError, match="cross-stratum"):
        rc.paired([*rows[:-1], dict(rows[-1], config=0)])


def test_timeout_and_rescue_do_not_restore_strict_pass():
    d = synthetic()[0]
    rows = episodes(d)
    rc.check_decision(d, rows)
    rows[1]["reason"] = "timeout"
    after = dict(rows[0], layout=2)
    outcome = rc.score([*rows[:2], after, *rows[2:]])
    assert outcome == dict(
        strict=0,
        safe_sr=1.0,
        steps=d["steps"] + after["steps"],
        teacher_steps=2 * after["steps"],
    )
    with pytest.raises(ValueError, match="budget"):
        rc.score([rows[0]] * 7 + rows[1:])
    with pytest.raises(ValueError, match="evaluation"):
        rc.score(rows[:-1])
    rows[2].update(peak_n=15.01)
    with pytest.raises(ValueError, match="force"):
        rc.score(rows)


def test_terminal_61_steps_and_both_contacts():
    n = 62
    checks = np.zeros((n, 8))
    checks[0, [0, 5]] = [0.02, 1.0]
    checks[1:, 0] = 0.09
    checks[1:, [4, 7]] = 1
    data = {"checks": checks, "forces": np.full(n, 4.0)}
    row = dict(
        task="ratchet_peg",
        steps=n,
        peak_n=4.0,
        reason="success",
        case=dict(distance=0.09, first=0.016, crest=0.007),
    )
    rc.verify_physics(row, data)
    checks[0, 5] = 0
    with pytest.raises(ValueError, match="engagement"):
        rc.verify_physics(row, data)
    checks[0, 5] = 1
    checks[1, 6] = 1
    with pytest.raises(ValueError, match="stable"):
        rc.verify_physics(row, data)
    data["forces"][0] = 16.0
    with pytest.raises(ValueError, match="physical force"):
        rc.verify_physics(row, data)


def test_offline_controls_and_csv(tmp_path):
    rows = synthetic()
    for script in ("recount.py", "negative_controls.py"):
        shutil.copyfile(Path(rc.__file__).with_name(script), tmp_path / script)
    for name, objects in (("decisions", rows), ("episodes", episodes(rows[0]))):
        (tmp_path / (name + ".jsonl")).write_text(
            "".join(json.dumps(o) + "\n" for o in objects)
        )
    manifest = dict(
        seed=880401, baseline=rc.BASELINE, registered_at="2026-01-01T01:00:00Z"
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    freeze = dict(
        frozen_at="2026-01-01T02:00:00Z",
        hashes={"manifest.json": rc.sha((tmp_path / "manifest.json").read_bytes())},
    )
    (tmp_path / "freeze.json").write_text(json.dumps(freeze))
    lock = dict(
        opened_at="2026-01-01T03:00:00Z",
        freeze_sha256=rc.sha((tmp_path / "freeze.json").read_bytes()),
    )
    (tmp_path / "sealed_lock.json").write_text(json.dumps(lock))
    assert rc.integrity(tmp_path) == lock["opened_at"]
    tables = rc.generate(tmp_path)
    assert len(tables["stage3_sealed_results.csv"]) == 960
    before = {p: rc.sha(p.read_bytes()) for p in tmp_path.iterdir()}
    result = json.loads(
        subprocess.check_output(
            [sys.executable, "-I", str(tmp_path / "negative_controls.py")], cwd=tmp_path
        )
    )
    assert result["verified"] and result["count"] >= 11
    assert before == {p: rc.sha(p.read_bytes()) for p in tmp_path.iterdir()}
    (tmp_path / "sealed_lock-2.json").write_text("{}")
    with pytest.raises(ValueError, match="multiple lock"):
        rc.integrity(tmp_path)
