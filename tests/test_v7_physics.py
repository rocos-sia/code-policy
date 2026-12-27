"""Offline mechanical fixtures. No transfer policy is fitted or run here."""

import json
import math

import mujoco as mj
import numpy as np
import pytest

from franka_rsi.rsi.v7 import cup_slide_env, drawer_env, physics


def _case(kind="slide", delay=3):
    return physics.layout(kind, 4, 10, delay, 0.2, 0.3, 0.3, 0.08)


def _idle(obs):
    return [0.0, 0.0, 0.0]


def test_layout_lanes_and_replay():
    case = _case()
    repeat = physics.layout(
        kind="slide",
        seed=4,
        index=10,
        delay=3,
        mass=0.2,
        friction=0.3,
        damping=0.3,
        distance=0.08,
    )
    assert case == json.loads(json.dumps(repeat, allow_nan=False))
    other_seed = physics.layout("slide", 6, 10, 3, 0.2, 0.3, 0.3, 0.08)
    other_pose = physics.layout("slide", 4, 11, 3, 0.2, 0.3, 0.3, 0.08)
    assert other_seed["start"] == case["start"] != other_pose["start"]
    assert other_seed["noise"] != case["noise"] == other_pose["noise"]
    result = physics.run(case, _idle)
    assert result == physics.run(repeat, _idle)
    assert result["reason"] == "timeout" and not result["contact"]
    assert result["steps"] == 1600 and len(result["trace"]) == 160
    start = np.array(case["start"]) + [0, 0, 0.055]
    assert result["trace"][0]["obs"]["tcp"] == pytest.approx(start)
    assert len({row["obs"]["tip"][0] for row in result["trace"][:6]}) == 6


@pytest.mark.parametrize("kind", ["slide", "cup", "drawer"])
def test_passive_mass_and_step_rate(kind):
    case = _case(kind)
    model = physics.model_for(case)
    assert model.nu == 8 and model.opt.timestep == 0.005
    assert model.body(kind).mass[0] == pytest.approx(case["mass"])
    if kind == "cup":
        assert model.nq == 16 and model.nv == 15
        assert model.joint("free_cup").type[0] == mj.mjtJoint.mjJNT_FREE
        assert not model.dof_damping[12:].any()
        assert model.geom("tabletop").friction[0] == case["friction"]
    else:
        assert model.nq == 10 and model.nv == 10
        assert model.joint("travel").type[0] == mj.mjtJoint.mjJNT_SLIDE
        assert model.dof_frictionloss[9] == case["friction"]
    assert model.dof_damping[9] == case["damping"]
    assert physics.model_for(case, visual=True).nq == model.nq


@pytest.mark.parametrize("delay", [1, 3, 5])
def test_blind_delayed_markers_and_copy_boundary(delay, monkeypatch):
    # An initial rail impulse creates a measurable trajectory without an arm.
    original = physics._reset

    def moving(model, start, site):
        data = original(model, start, site)
        data.qvel[9] = 0.08
        return data

    def idle(obs):
        assert set(obs) == {
            "tcp",
            "tip",
            "pivot",
            "frame",
            "direction",
            "time",
            "goal",
            "gripper",
            "force",
        }
        obs["tip"][0] = -99
        return _idle(obs)

    monkeypatch.setattr(physics, "_reset", moving)
    case = dict(_case(delay=delay), noise=0)
    out = physics.run(case, idle)
    trace = out["trace"]
    assert trace[1]["qpos"][9] > 0
    for i, row in enumerate(trace):
        assert row["obs"]["time"] == pytest.approx(i / 20)
        expected = case["start"][0] + trace[max(0, i - delay)]["qpos"][9]
        assert row["obs"]["tip"][0] == pytest.approx(expected)
    assert not out["contact"] and not out["safe_success"]


def test_nonlinear_resistance_reduces_coast_without_a_kick(monkeypatch):
    original = physics._reset

    def coast(model, start, site):
        data = original(model, start, site)
        data.qvel[9] = 0.05
        return data

    monkeypatch.setattr(physics, "_reset", coast)
    case = _case()
    light = physics.run(case, _idle)
    sticky = physics.run(dict(case, stick=0.5), _idle)
    assert 0 < sticky["final_qpos"][9] < light["final_qpos"][9]
    assert physics._resistance(0.0, 0.2, 0.5) == 0
    assert physics._resistance(0.035, 0.2, 0.5) == pytest.approx(-0.25)


def test_real_finger_release_requires_sixty_detached_solves(monkeypatch):
    original = physics._reset
    case = dict(_case(), damping=2.0)

    def contact(model, start, site):
        data = original(model, np.array(case["pivot"]) - [0.026, 0, 0.055], site)
        data.qpos[9] = case["distance"]
        return data

    monkeypatch.setattr(physics, "_reset", contact)
    out = physics.run(case, lambda _: [-0.004, 0, 0])
    assert out["safe_success"] and out["contact"] and out["detached"]
    assert out["stable_steps"] == 60 and abs(out["error_m"]) <= 0.005
    assert abs(out["velocity_m_s"]) <= 0.005
    trace = out["trace"]
    assert max(i for row in trace for i in row["contact_steps"]) <= out["steps"] - 60
    assert out["steps"] == sum(len(row["forces_n"]) for row in trace)
    assert out["peak_n"] == max(f for row in trace for f in row["forces_n"]) <= 15
    assert trace[0]["obs"]["force"] == 0
    for prev, curr in zip(trace, trace[1:]):
        assert curr["obs"]["force"] == max(prev["tool_forces_n"])


@pytest.mark.parametrize("kind, radius", [("drawer", 0.020), ("cup", 0.030)])
def test_midheight_contact_clears_panda_palm(kind, radius):
    # Geometric fixture only. Bring the 8.5 mm half-width finger pads to
    # the surface at marker height without running a controller.
    case = _case(kind)
    model = physics.model_for(case)
    start = np.array(case["start"]) - [radius + 0.0084, 0, 0.055]
    data = physics._reset(model, start, model.site("tcp").id)
    fingers = {model.body(n).id for n in ("left_finger", "right_finger")}
    _, support = physics._judge(model, kind)
    _, _, touching, forbidden = physics._contacts(
        model, data, fingers, model.body(kind).id, support, np.empty(6)
    )
    assert touching and not forbidden


def test_drawer_stop_impact_alone_aborts_in_first_solve(monkeypatch):
    case = _case("drawer")
    original = physics._reset

    def impact(model, start, site):
        data = original(model, start, site)
        data.qpos[9] = case["distance"] + 0.0002
        data.qvel[9] = 1.0
        assert data.qpos[9] < model.joint("travel").range[1]
        return data

    monkeypatch.setattr(physics, "_reset", impact)
    out = physics.run(case, _idle)
    assert out["reason"] == "force_limit" and out["steps"] == 1
    assert not out["contact"] and out["peak_n"] > 15
    assert out["trace"][0]["forces_n"] == [out["peak_n"]]


def test_cup_support_is_measured_but_never_tool_contact():
    case = _case("cup", 5)
    out = physics.run(case, _idle)
    assert out["reason"] == "timeout" and not out["contact"]
    assert out["final_qpos"][9:11] == pytest.approx(case["start"][:2], abs=1e-5)
    assert max(out["trace"][-1]["forces_n"]) == pytest.approx(0.2 * 9.81, rel=0.01)
    assert all(e["obs"]["force"] == 0 for e in out["trace"])


def test_airborne_tilt_aborts_before_second_solve(monkeypatch):
    original = physics._reset

    def tilted(model, start, site):
        data = original(model, np.array(start) - [0.08, 0, 0], site)
        a = math.radians(14) / 2
        data.qpos[12:] = [math.cos(a), math.sin(a), 0, 0]
        data.qpos[11] += 0.015
        return data

    monkeypatch.setattr(physics, "_reset", tilted)
    out = physics.run(_case("cup"), _idle)
    assert out["reason"] == "tilt_limit" and out["steps"] == 1
    assert out["tilt_deg"] == out["trace"][0]["tilt_deg"] > 12


def test_judges_measure_slide_speed_and_off_axis_cup_motion():
    case = _case("drawer")
    data = mj.MjData(physics.model_for(case))
    data.qpos[9] = case["distance"] - 0.0049
    assert drawer_env.state(data, case)[3]
    data.qvel[9] = -0.0051
    assert not drawer_env.state(data, case)[3]
    case = _case("cup")
    data = mj.MjData(physics.model_for(case))
    data.qpos[9:12] = case["pivot"]
    assert cup_slide_env.state(data, case)[3]
    a = math.radians(12) / 2
    data.qpos[12:] = [math.cos(a), math.sin(a), 0, 0]
    assert cup_slide_env.state(data, case)[4] is None
    data.qpos[10] += 0.0101
    assert not cup_slide_env.state(data, case)[3]
    data.qpos[9:12] = case["pivot"]
    data.qvel[10] = -0.0081
    assert not cup_slide_env.state(data, case)[3]


@pytest.mark.parametrize(
    "command,reason",
    [([0.009, 0, 0], "bounds"), ([float("nan")] * 3, "invalid_action")],
)
def test_invalid_action_rejected_before_physics(command, reason):
    out = physics.run(_case(), lambda _: command)
    assert out["reason"] == reason and out["steps"] == 0
    json.dumps(out, allow_nan=False)
