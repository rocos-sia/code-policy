"""Host-side faults and mechanical invariants. Never replace mj_contactForce."""

import math

import numpy as np
import pytest

from franka_rsi.rsi.v6 import lever_env


def test_real_contact_overload_aborts_first_physics_step(monkeypatch):
    # Inject a bad reset at the real knob instead of the safe standoff.
    original = lever_env._initial_tcp
    monkeypatch.setattr(
        lever_env, "_initial_tcp", lambda layout: original(layout) - [0, 0, lever_env.STANDOFF]
    )
    calls = []

    def hold(obs):
        calls.append(obs)
        return [0, 0, 0]

    result = lever_env.run(lever_env.make_layout(31001, 32001), hold)
    assert not result["safe_success"]
    assert result["reason"] == "force_limit"
    assert result["steps"] == len(calls) == 1
    assert result["peak_n"] > 15
    assert result["trace"][0]["peak_n"] == result["peak_n"]


def test_mount_collision_below_limit_stops_between_policy_updates(monkeypatch):
    monkeypatch.setattr(
        lever_env, "_initial_tcp", lambda layout: np.array(layout["pivot"]) + [0.028, 0.0, 0.0]
    )
    out = lever_env.run(lever_env.make_layout(33001, 34001), lambda _: [-0.001, 0, 0])
    assert not out["safe_success"] and out["reason"] == "forbidden_collision"
    assert out["steps"] % 10 != 0 and 0 < out["peak_n"] < 15


@pytest.mark.parametrize(
    "command,reason",
    [
        ([0, float("nan"), 0], "invalid_action"),
        ([0.006, 0.006, 0], "bounds"),
        ([[0.0, 0.0], []], "invalid_action"),
    ],
)
def test_command_rejected_before_solve(command, reason):
    out = lever_env.run(lever_env.make_layout(33001, 34001), lambda _: command)
    assert not out["safe_success"] and out["steps"] == 0 and out["reason"] == reason


def test_noop_timeout_dagger_labels_only_and_public_observations():
    layout = lever_env.make_layout(33001, 34001)
    layout["delay"] = 2

    def stationary(obs):
        assert set(obs) == {"tip", "pivot", "tcp", "frame", "gripper", "time", "stamp", "direction", "goal"}
        assert obs["stamp"] == pytest.approx(max(0.0, obs["time"] - 0.1))
        # Mutating the serialized student copy must leave the audit and sensor queue intact.
        assert obs["pivot"][0] > 0
        obs["pivot"][0] = -1
        return [0, 0, 0]

    out = lever_env.run(layout, stationary, dagger=True)
    assert not out["contact"] and not out["safe_success"] and out["reason"] == "timeout"
    assert out["steps"] == out["teacher_steps"] == 1600 and len(out["trace"]) == 160
    assert out["angle_deg"] == pytest.approx(math.degrees(layout["start"]))
    assert all(row["label"] != row["action"] and row["obs"]["pivot"][0] > 0 for row in out["trace"])


@pytest.mark.parametrize("offset, direction", [(0, -1), (2, 1)])
def test_two_directions_no_hidden_hinge_actuator_and_auditable_hold(offset, direction):
    layout = lever_env.make_layout(33001 + offset, 34001 + offset)
    assert layout["direction"] == direction
    assert 90 <= math.degrees((layout["goal"] - layout["start"]) * direction) <= 120
    model = lever_env.model_for(layout)
    assert model.nu == 8 and model.joint("hinge").id == 9
    assert model.opt.timestep == 0.005
    out = lever_env.run(layout, teacher=True)
    assert out["safe_success"] and out["steps"] == out["teacher_steps"]
    assert out["stable_steps"] == 60 and out["first_contact"] > 1
    trace = out["trace"]
    assert min(i for e in trace for i in e["effective_steps"]) == out["first_contact"]
    assert max(i for e in trace for i in e["contact_steps"]) <= out["steps"] - 60
    assert max(f for e in trace for f in e["forces_n"]) == out["peak_n"] <= 15
    hinge = [sample for e in trace for sample in e["hinge_rad"]]
    assert len(hinge) == out["steps"]
    assert all(max(abs(a - layout["goal"]), abs(v)) <= math.radians(5) for a, v in hinge[-60:])


def test_initial_success_and_stop_targets_rejected():
    layout = lever_env.make_layout(33001, 34001)
    for goal in (layout["start"], 2.1 * layout["direction"]):
        with pytest.raises(ValueError, match="interior"):
            lever_env.run(dict(layout, goal=goal), lambda _: [0.0, 0.0, 0.0])
