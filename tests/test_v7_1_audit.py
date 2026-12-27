"""Independent checks use synthetic outcomes. No access to sealed simulations."""

from copy import deepcopy

import numpy as np
import pytest

from franka_rsi.rsi.v7_1 import protocol, results, recount, study


def test_bootstrap_recounts_configurations_across_tasks():
    rng = np.random.default_rng(202)
    arms = ["U0", "original", "new", "best", "hand", *protocol.CHAINS]
    pairs = {}
    for task in ("latch", "cup", "drawer", "slide"):
        for group in protocol.STRATA:
            for i in range(6):
                key = f"{task}/{group}/{i}"
                for arm in arms:
                    d = dict(
                        case=key,
                        arm=arm,
                        kind=task,
                        stratum=group,
                        passed=int(rng.integers(2)),
                    )
                    pairs[key, arm] = (d, d, None)
    independent = recount.resample(pairs, protocol.plan())
    primary = results.bootstrap([d for d, _, _ in pairs.values()], protocol.plan())
    assert len(primary) == len(independent) == 100
    for r in primary:
        assert np.allclose(
            independent[r["kind"], r["child"], r["baseline"]],
            [r["effect"], r["lo"], r["hi"]],
        )


def test_no_success_from_abstention_or_support_overload():
    d = dict(
        spec={"mode": "probe"},
        decision={"route": "abstain"},
        final=None,
        metrics=dict(
            actual=0,
            adapt=0,
            validation=0,
            eval_steps=0,
            total=0,
            wins=0,
            passed=0,
            charge=12800,
            unsafe=0,
            first_force=0,
            force=0,
            timeout=0,
        ),
    )
    assert recount.verify_decision(d, [])["passed"] == 0
    with pytest.raises(ValueError):
        recount.verify_decision(dict(d, final={"speed": 0.005}), [])
    tags = dict(
        case="same", kind="slide", arm="trial", seed=123, split="dev", stratum="unit"
    )
    d.update(tags, final={"speed": 0.005})
    d["metrics"].update(
        actual=200,
        adapt=100,
        validation=100,
        eval_steps=200,
        total=400,
        wins=2,
        unsafe=1,
        first_force=1,
        force=1,
    )
    rs = [
        dict(
            tags,
            role=role,
            index=j,
            peak_n=16 if j == 0 else 1,
            unsafe=j == 0,
            steps=100,
            safe_success=j != 0,
            reason="force_limit" if j == 0 else "success",
        )
        for j, role in [(0, "support"), (10, "validation"), (20, "eval"), (21, "eval")]
    ]
    assert recount.verify_decision(d, rs)["passed"] == 0
    with pytest.raises(ValueError):
        recount.verify_decision(d, rs[:-1])
    bad = deepcopy(rs)
    bad[0]["case"] = "swapped"
    with pytest.raises(ValueError):
        recount.verify_decision(d, bad)


def test_cli_rejects_consumed_split_before_new_output(tmp_path, monkeypatch):
    for key in ["LOG", "LIB"]:
        monkeypatch.setattr(study, key, tmp_path / key)
    run = tmp_path / "new"
    study.LOG.mkdir()
    (study.LOG / f"opened-{protocol.SEALED}.json").touch()
    with pytest.raises(FileExistsError):
        study.run(run, "all", 1)
    assert not run.exists()


def test_static_audit_rejects_privileged_features(tmp_path):
    (tmp_path / "source").mkdir()
    for name in ["learner", "evidence", "motion", "controls"]:
        (tmp_path / "source" / f"{name}.py").write_text(
            "x = state['delay']" if name == "learner" else ""
        )
    with pytest.raises(ValueError, match="privileged"):
        recount.verify_source(tmp_path, dict(code={}))
