"""Audit attacks use fabricated records only. Never request sealed cases."""

import ast
from pathlib import Path

import numpy as np
import pytest

from franka_rsi.rsi.v7_2 import recount


def synthetic():
    rows = []
    for k, kind in enumerate(recount.KINDS):
        for j, group in enumerate(recount.STRATA):
            for i in range(8):
                seed = k * 100 + j * 10 + i
                for arm in recount.ARMS:
                    child = arm == "chain-1"
                    rows.append(
                        dict(
                            case=f"unit-{seed}",
                            seed=seed,
                            kind=kind,
                            stratum=group,
                            arm=arm,
                            strict=int(child and i < 4),
                            full=int(i % 2 == 1),
                            total=1000 + seed - 100 * child,
                        )
                    )
    return rows


def test_case_pairing_and_stratified_bootstrap():
    rows = synthetic()
    np.random.default_rng(414).shuffle(rows)
    effects = recount.resample(rows)
    assert len(effects) == 270
    # Every fifth child improves. The saved cost is constant within each pair.
    assert effects["all", "pooled", "fixed", "steps"] == pytest.approx([20] * 3)
    assert effects["drawer", "pooled", "hand", "full"] == pytest.approx([0] * 3)
    rng = np.random.default_rng(720401)
    count = sum((rng.integers(0, 8, (10000, 8)) < 4).sum(axis=1) for _ in range(3))
    expected = [0.5, *np.percentile(count / 24, [2.5, 97.5])]
    assert effects["cup", "chain-1", "U0", "strict"] == pytest.approx(expected)
    assert effects["cam_detent", "pooled", "hand", "strict"] == pytest.approx(
        np.array(expected) / 5
    )


def test_duplicate_or_missing_arm_rejected():
    rows = synthetic()
    with pytest.raises(ValueError, match="incomplete"):
        recount.resample(rows[:-1])
    with pytest.raises(ValueError, match="repeated"):
        recount.resample([*rows, rows[0]])
    with pytest.raises(ValueError, match="unpaired"):
        recount.resample([*rows[:-1], dict(rows[-1], seed=1)])


def test_hostless_imports():
    tree = ast.parse(Path(recount.__file__).read_bytes())
    imports = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imports.update(
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    )
    assert imports <= {
        "numpy",
        "ast",
        "collections",
        "csv",
        "hashlib",
        "io",
        "json",
        "math",
        "pathlib",
        "sys",
        "itertools",
    }


def test_public_feedback_reconstructed_only_from_observation():
    # Pulse starts at tick 2. The visible marker follows two ticks behind TCP.
    obs = np.zeros((19, 10))
    obs[:, 6] = 0.08
    obs[:, 0] = np.interp(np.arange(19), [2, 7, 11], [0, 0.015, -0.002])
    obs[:, 3] = np.clip((np.arange(19) - 4) * 0.003, 0, 0.015)
    obs[2:8, 9] = np.linspace(1, 2, 6)
    f = recount.probe_features(obs, 0.014)
    assert f["lag_s"] == pytest.approx(0.1)
    assert f["valid"] and f["release_tick"] == 7 and f["rest_tick"] == 11
    assert f["post_release_disp"] == pytest.approx(0)
    assert f["raw_disp"] == pytest.approx(0.006)
    r = dict(
        id="support",
        reason="probe_complete",
        contact=True,
        detached=True,
        unsafe=False,
        program={"stroke": 0.014, "speed": 0.003},
        feedback=dict(f, source="support"),
    )
    recount.verify_feedback(r, obs)
    r["feedback"]["delay"] = 2
    with pytest.raises(ValueError, match="feedback"):
        recount.verify_feedback(r, obs)
    r["feedback"] = dict(f, source="eval")
    with pytest.raises(ValueError, match="feedback"):
        recount.verify_feedback(r, obs)


def test_detent_crest_requires_positive_load():
    n = 12
    q = np.zeros((3, 11))
    q[1:, 10] = 0.001
    errors = np.r_[np.full(8, -0.006), np.full(4, -0.003)]
    pin = np.column_stack((np.full(n, 0.001), np.zeros(n)))
    data = dict(pin_checks=pin, pin_forces_n=np.ones(n), stop_forces_n=np.zeros(n))
    row = dict(first_crossing=9, engaged=True, kind="cam_detent")
    args = row, q, np.array([9, 11]), errors, np.ones(n), np.zeros(n), data
    assert recount.detent_check(*args).sum() == 4
    data["pin_forces_n"][8] = 0
    with pytest.raises(ValueError, match="crossing"):
        recount.detent_check(*args)


def test_lock_pins_freeze_and_both_witnesses(tmp_path):
    import json

    run = tmp_path / "logs" / "rsi-v7-2" / "demo"
    library = tmp_path / "skill_library" / "v7_2"
    run.mkdir(parents=True)
    library.mkdir(parents=True)
    manifest = dict(time="0", plan={"sealed": 99})
    (run / "manifest.json").write_text(json.dumps(manifest))
    freeze = dict(
        time="1", manifest_sha=recount.sha((run / "manifest.json").read_bytes())
    )
    (run / "freeze.json").write_text(json.dumps(freeze))
    lock = dict(
        time="2",
        run="demo",
        split=99,
        freeze_sha=recount.sha((run / "freeze.json").read_bytes()),
    )
    blob = json.dumps(lock).encode()
    for directory in (library, run.parent):
        (directory / "opened-99.json").write_bytes(blob)
    (run / "sealed_lock.json").write_bytes(blob)
    receipt = dict(time="3", mirrors=[recount.sha(blob)] * 2)
    recount.verify_lock(run, manifest, freeze, receipt)
    (library / "opened-99.json").write_text("{}")
    with pytest.raises(ValueError, match="guard"):
        recount.verify_lock(run, manifest, freeze, receipt)
    (library / "opened-99.json").write_bytes(blob)
    (run / "sealed_lock-2.json").write_bytes(blob)
    with pytest.raises(ValueError, match="multiple openings"):
        recount.verify_lock(run, manifest, freeze, receipt)


@pytest.mark.parametrize(
    "source",
    ["x=o['kind']", "import os", "x=o.delay", "import numpy as np\nx=np.load('k')"],
)
def test_policy_privileged_features(source):
    with pytest.raises(ValueError):
        recount.verify_policy(source)


def test_cost_counts_both_evals_and_probe_faults():
    rows = [
        dict(
            role=role,
            index=i,
            steps=100,
            reason="success",
            unsafe=False,
            safe_success=True,
            peak_n=4.0,
        )
        for role, i in [("validation", 10), ("eval", 20), ("eval", 21)]
    ]
    assert recount.cost(rows, False)["charge"] == 300
    probe = dict(
        role="support",
        index=0,
        steps=650,
        reason="timeout",
        unsafe=False,
        safe_success=False,
        peak_n=3.0,
    )
    met = recount.cost([probe, *rows], False)
    assert met["strict"] == 0 and met["full"] == met["probe_timeout"] == 1
    assert met["total"] == 950 and met["charge"] == 12800
    probe.update(reason="force_limit", unsafe=True, peak_n=16.0)
    met = recount.cost([probe, *rows], False)
    assert met["full"] == 0 and met["unsafe"] == met["first_force"] == 1
    with pytest.raises(ValueError, match="protocol"):
        recount.cost([probe, *rows[:-1]], False)


def test_promotion_veto_ties_and_cost():
    rows = [
        dict(arm=a, strict=0, total=100, unsafe=0) for a in ("U0", *recount.CANDIDATES)
    ]
    rows[-1].update(strict=1, unsafe=1, total=99)
    assert recount.promotion(rows)["winner"] == "U0"
    rows[1]["total"] = rows[2]["total"] = 90
    assert recount.promotion(rows)["winner"] == "refit"
    rows[2].update(strict=1, total=200)
    assert recount.promotion(rows)["winner"] == "cautious"
