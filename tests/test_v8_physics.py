"""Physical, deployment and lock invariants. No registered study seeds."""

from pathlib import Path
import json
import numpy as np
import pytest

from franka_rsi.rsi.v8 import learner, world, teacher


def case(task):
    return world.scene(dict(task=task, config=8800154, delay=3), 0)


@pytest.mark.parametrize("task", world.TASKS[:3])
def test_active_pulse(task):
    c = case(task)
    pulse = learner.ActiveShortProbe(0.020, 0.004)
    ep, log = world.roll(c, pulse, limit=650)
    assert ep["reason"] == "probe_complete"
    assert ep["teacher_steps"] == 0 and ep["steps"] <= 650
    assert ep["peak_n"] == max(log["forces"]) <= 15
    assert len(log["qpos"]) == ep["steps"] // 10 + 1
    assert world.model_for(c).opt.timestep == 0.005
    assert pulse.features()["valid"]
    assert set(pulse.signature()) == {
        "disp",
        "lag",
        "nonlinear",
        "jitter",
        "margin",
        "load",
        "side",
    }
    assert all(
        set(o) == {"tcp", "tip", "pivot", "vector", "time", "force"}
        for o in pulse.packets
    )


def test_closed_loop_and_teacher():
    c = case(world.TASKS[2])
    program = learner.legacy.fixed(0.005, 0.006)
    student = learner.Controller(program)
    ep, log = world.roll(c, student, teacher=teacher.label, limit=900, training=True)
    assert ep["teacher_steps"] == ep["steps"] == len(log["forces"])
    assert all(f <= 15 for f in log["forces"][:-1])
    assert (ep["reason"] == "force_limit") == (ep["peak_n"] > 15)
    x, y = zip(*student.samples)
    weights = learner.fit(x, y)
    assert np.any(np.abs(weights["weight"]) > 1e-6)
    assert not np.allclose(
        learner.residual(weights, x[0]), learner.residual(weights, x[-1])
    )


@pytest.mark.parametrize("force", [0.0, 8.0, 10.0, 12.0, 12.5, 25.0])
def test_projection(force):
    a = learner.project([0.01, 0.01, 0.001], force)
    assert np.linalg.norm(a) <= 0.008000001
    if force >= 12.5:
        assert a[0] < 0


def test_friction():
    from franka_rsi.rsi.v8 import nonlinear_slot_env as slot

    c = case(world.TASKS[2])
    q = c["distance"] - c["center"]
    assert slot.bearing(c, q, 0.02, 0) > slot.bearing(c, q, 0.02, -0.0005)
    assert slot.bearing(c, q, 0.02, 0) > slot.bearing(c, q, 0.1, 0)
    assert all(v * slot.drag(c, c["first"], v, 0) <= 0 for v in (-0.1, 0, 0.1))


def test_regression_history_read_only():
    history = json.loads(
        Path("skill_library/v7_2/v72-20261228-0036/chain-1/U1.json").read_text()
    )
    snapshot = history.copy()
    p = learner.ActiveShortProbe(0.020, 0.004)
    world.roll(case(world.TASKS[0]), p, limit=650)
    assert (
        learner.parametric_law(p.features(), {"tau": None}, history)["mode"]
        == "response"
    )
    assert history == snapshot


def test_exclusive_witness(tmp_path):
    from franka_rsi.rsi.v8.study import witness

    p = tmp_path / "canary"
    witness(p, {"run": "one"})
    with pytest.raises(FileExistsError):
        witness(p, {"run": "two"})
    assert json.loads(p.read_text()) == {"run": "one"}


@pytest.mark.parametrize("split", ["Sealed", "REFERENCE", "unrecognized"])
def test_no_unblinding(split):
    from franka_rsi.rsi.v8.study import development

    with pytest.raises(PermissionError):
        development(split)


def test_distinct_chains():
    from franka_rsi.rsi.v8.study import development

    cases = [
        c
        for split in ("Dev", "Promo")
        for j in range(1, 6)
        for c in development(split, j)
    ]
    assert len({c["config"] for c in cases}) == 180
    assert {c["task"] for c in cases} == set(world.TASKS[:3])


@pytest.mark.parametrize(
    "route", ["parametric_law", "residual_bc", "residual_dagger", "residual_es_rl"]
)
def test_end_to_end_training(route, tmp_path):
    from franka_rsi.rsi.v8 import host, recount

    (tmp_path / "weights").mkdir()
    (tmp_path / "traces").mkdir()
    cfg = dict(
        task=world.TASKS[2],
        config=8800154,
        delay=3,
        device="unknown",
        split="unit",
        chain=0,
        perturbation="unknown",
    )
    rows, d = host.job((tmp_path, cfg, "unit", dict(host.DEFAULT, always=route)))
    recount.check_decision(d, rows)
    for ep in rows:
        recount.verify_trace(tmp_path.resolve(), ep)
    teacher = route in ("residual_bc", "residual_dagger")
    assert (d["teacher_steps"] > 0) == teacher
    assert bool(d["weights"]) == (route != "parametric_law")
    assert (
        len(d["update"][0]["fit"])
        == dict(parametric_law=0, residual_bc=1, residual_dagger=2, residual_es_rl=6)[
            route
        ]
    )
    if teacher:
        assert all(
            e["role"] == ("student" if route == "residual_dagger" else "teacher")
            for e in rows
            if e["stage"] == "train"
        )
        assert d["update"][0]["fit"][-1]["aggregate"] > 0
