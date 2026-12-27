"""Engineering fixtures. No published skills, training data or evaluation seeds."""

import json
import math

import numpy as np
import pytest

from franka_rsi.rsi.v6 import coupled_env as scene
from franka_rsi.rsi.v6.baselines import Pursuit
from franka_rsi.rsi.v6.channels import PUBLIC
from franka_rsi.rsi.v6.coupled_audit import check


def _fixture(d=1):
    return dict(
        pivot=[0.38, 0.0, 0.17],
        length=0.12,
        damping=0.085,
        friction=0.012,
        noise=0.0002,
        delay=1,
        slide_delay=2,
        sensor_seed=301,
        start=-d * math.pi / 4,
        direction=d,
        goal=d * math.pi / 4,
        rail_x=0.195,
        slide_half=0.12,
        slide_start=d * 0.085,
        slide_goal=-d * 0.07,
        slide_friction=0.3,
        slide_damping=2.5,
    )


class Baseline:
    """The same public pursuit baseline for both effects."""

    def __init__(self, missing=None):
        self.missing = missing
        self.executed = []

    def retrieve(self, goal, obs):
        assert obs.keys() == set(PUBLIC)
        assert (goal == scene.TURN) == (obs["frame"] == "world")
        version = None if self.missing == goal else goal
        return version, [dict(goal=goal, version=version)]

    def execute(self, version):
        assert version is not None
        self.executed.append(version)
        return Pursuit(0.005)


@pytest.mark.parametrize("direction", [-1, 1])
def test_continuous_physics_and_locked_counterexample(monkeypatch, direction):
    layout = _fixture(direction)
    step = scene.mj.mj_step
    plant = []

    def observe(model, data):
        if not plant:
            assert data.time == 0
            assert model.nu == 8 and model.nq == 11 and model.opt.timestep == 0.005
            assert model.joint("hinge").id == 9 and model.joint("travel").id == 10
            assert tuple(data.qpos[-2:]) == (layout["start"], layout["slide_start"])
            plant.extend([model, data])
        else:
            assert model is plant[0] and data is plant[1]
            assert data.time == plant[2]
            assert np.array_equal(data.qpos, plant[3])
            assert np.array_equal(data.qvel, plant[4])
        assert not data.qfrc_applied.any() and not data.xfrc_applied.any()
        step(model, data)
        plant[2:] = [data.time, data.qpos.copy(), data.qvel.copy()]

    monkeypatch.setattr(scene.mj, "mj_step", observe)
    baseline = Baseline()
    row = scene.run(layout, baseline)
    assert baseline.executed == [scene.TURN, scene.PUSH]
    trace = row["trace"]
    assert trace[159]["end_qpos"] == trace[160]["qpos"]
    assert trace[160]["obs"]["time"] == 8 and trace[160]["obs"]["stamp"] == 7.9
    assert row["safe_success"] and row["lever_success"] and row["slide_success"]
    assert not row["jammed"] and not row["dropped"] and row["peak_n"] <= 15
    assert row["teacher_steps"] == 0 and 1600 < row["steps"] <= 3200
    assert trace[-1]["stable_steps"][-1][1] == 60
    assert all("stop" not in g for e in trace for g in e["contacts_n"])
    assert abs(row["final_qpos"][-1] - layout["slide_goal"]) <= 0.005
    check(row, layout, trace)

    # Identical robot, start, scene and pursuit speed. Omit turning the lever.
    plant.clear()
    blocked = scene.run(layout, Baseline(), blocked_test=True)
    assert blocked["trace"][0]["qpos"] == trace[0]["qpos"]
    assert not blocked["safe_success"] and not blocked["slide_success"]
    assert blocked["jammed"] and blocked["reason"] == "force_limit"
    angle, position = blocked["final_qpos"][-2:]
    assert angle == pytest.approx(layout["start"], abs=0.0001)
    assert abs(position - layout["slide_start"]) == pytest.approx(0.009, abs=0.001)
    forces = [f for e in blocked["trace"] for f in e["forces_n"]]
    assert max(forces[:-1]) <= 15 < forces[-1] == blocked["peak_n"]
    contacts = blocked["trace"][-1]["contacts_n"][-1]
    assert contacts["slide"] > 0 and contacts["stop"] > 0
    check(blocked, layout, blocked["trace"])


@pytest.mark.parametrize("push", [False, True])
def test_clock_alone_never_opens_the_stop(push):
    # Even on the ordinary two-slot route, a push after 8 s of waiting jams.
    layout = _fixture()
    store = Baseline()

    def execute(key):
        if push and key == scene.PUSH:
            return Pursuit(0.005)
        return lambda obs: [0, 0, 0]

    store.execute = execute
    row = scene.run(layout, store)
    assert not row["safe_success"] and not row["lever_success"]
    assert row["final_qpos"][-2] == pytest.approx(layout["start"])
    if push:
        assert row["jammed"] and 1600 < row["steps"] < 3200
        assert row["reason"] == "force_limit"
    else:
        assert not row["jammed"] and row["steps"] == 3200
        assert row["reason"] == "timeout"
    check(row, layout, row["trace"])


@pytest.mark.parametrize("missing,spent", [(scene.TURN, 0), (scene.PUSH, 1600)])
def test_retrieval_refusal_has_no_hidden_fallback(missing, spent):
    layout = _fixture()
    store = Baseline(missing)
    row = scene.run(layout, store)
    assert row["reason"] == "capability_gap" and row["steps"] == spent
    assert not row["safe_success"] and row["lever_success"] is bool(spent)
    assert store.executed == ([scene.TURN] if spent else [])
    assert row["retrieval"][-1]["version"] is None
    assert "action" not in row["trace"][-1]
    check(row, layout, row["trace"])


def test_recount_catches_false_success_teleport_and_bad_samples():
    layout = _fixture()
    row = json.loads(
        json.dumps(scene.run(layout, Baseline()), sort_keys=True, allow_nan=False)
    )
    trace = row.pop("trace")
    check(row, layout, trace)
    for altered in (
        dict(row, safe_success=False),
        dict(row, peak_n=0.0),
        dict(row, steps=3200),
        dict(row, teacher_steps=1),
    ):
        with pytest.raises(ValueError):
            check(altered, layout, trace)
    for container, key, value in (
        (trace[160], "sim_time", 0.0),
        (trace[160]["qpos"], 0, 0.0),
        (trace[-1]["stable_steps"][-1], 1, 59),
        (trace[0]["hinge_rad"][1], 1, 1.0),
        (trace[0]["slide_m"][1], 0, 0.0),
        (trace[-1]["forces_n"], -1, 20.0),
    ):
        original = container[key]
        container[key] = value
        with pytest.raises(ValueError):
            check(row, layout, trace)
        container[key] = original


@pytest.mark.parametrize(
    "command,reason",
    [([0, 0, float("inf")], "invalid_action"), ([0.01, 0, 0], "bounds")],
)
def test_invalid_control_stops_before_solve(command, reason):
    store = Baseline()
    store.execute = lambda version: lambda obs: command
    layout = _fixture()
    row = scene.run(layout, store)
    assert row["reason"] == reason and row["steps"] == 0
    check(row, layout, row["trace"])
