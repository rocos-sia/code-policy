"""Independent mechanical checks for the V7.2 Panda cam fixture."""

from copy import copy
import json
import math

import mujoco as mj
import numpy as np
import pytest

from franka_rsi.rsi.v7_2 import cam_detent_env as cam


def _fixture(delay=3):
    return cam.layout(cam.FIXTURE_SEED, cam.FIXTURE_SEED, delay, 0.32, 0, 2.2, 0.090)


def _samples(result, field):
    return [value for frame in result["trace"] for value in frame[field]]


def test_progressive_spring_in_both_directions_and_asymmetric_contact():
    # No control calls. With friction removed, the last two constraint forces
    # are the projections of the single normal force on the two slide axes.
    case = _fixture()
    model = cam.model_for(case)
    assert (model.nu, model.nq) == (8, 11)
    assert model.geom("cam").type[0] == mj.mjtGeom.mjGEOM_MESH
    data = cam.physics._reset(model, case["start"], model.site("tcp").id)

    def restoring(displacement):
        data.qpos[10] = displacement
        mj.mj_forward(model, data)
        assert data.ncon == 0
        return -data.qfrc_spring[10]

    for d in (0.001, 0.003):
        assert restoring(d) == pytest.approx(-restoring(-d))
    assert restoring(0.003) > 3 * restoring(0.001) > 0

    def contact_at(offset):
        # Place the follower 20 microns into the nominal plane of each face.
        slope = cam.RAMP_SLOPE if offset < 0 else cam.REVERSE_SLOPE
        data.qpos[9] = case["distance"] - cam.CREST_BEFORE_GOAL + offset
        data.qpos[10] = (
            cam.LIFT
            + cam.ROLLER_RADIUS * (math.hypot(1, slope) - 1)
            - slope * abs(offset)
            - 0.00002
        )
        mj.mj_forward(model, data)
        assert data.ncon == 1
        fx, fy = data.qfrc_constraint[9:]
        assert fy > 0
        assert fx / fy == pytest.approx(math.copysign(slope, offset), abs=1e-4)
        return fx

    approach = [-contact_at(x) for x in (-0.009, -0.006, -0.003)]
    low, mid, high = approach
    assert high - mid > mid - low > 0
    assert contact_at(0.003) > high > 0


def test_free_mechanism_locks_against_return_spring_without_dry_friction():
    # The arm is parked above the pad. Release on the far side from rest,
    # clear of both follower and stop, with no observer or policy attached.
    case = _fixture()
    original = cam.model_for(case)

    def released(disable_flexure):
        model = copy(original)
        assert model.joint("travel").stiffness[0] > 0
        if disable_flexure:
            model.joint("deflection").stiffness[0] = 0
            model.tendon_stiffness[model.tendon("flexure").id] = 0
        data = cam.physics._reset(model, case["start"], model.site("tcp").id)
        data.qpos[9] = case["distance"] + 0.002
        data.ctrl[:7] = (
            data.qpos[:7] + data.qfrc_bias[:7] / model.actuator_gainprm[:7, 0]
        )
        data.ctrl[7] = 0.0005 / 0.04 * 255
        mj.mj_forward(model, data)
        assert data.ncon == 0
        mj.mj_step(model, data, nstep=2 * cam.PHYSICS_HZ)
        assert not data.warning.number.any()
        assert not data.qfrc_applied.any()
        return data.qpos[9]

    assert abs(released(False) - case["distance"]) < 0.002
    assert abs(released(True)) < 0.002


def test_snap_accelerates_unassisted_then_settles_detached():
    case, r = cam.demo("success")
    assert r["safe_success"] and r["engaged"] and r["detached"]
    assert r["first_contact"] < r["first_crossing"] < r["steps"]
    assert r["peak_n"] == max(_samples(r, "forces_n")) <= 15
    assert max(_samples(r, "stop_forces_n")) == 0
    for field, values in r["mechanics"].items():
        assert values == _samples(r, field)
    checks = _samples(r, "checks")
    pin, force = _samples(r, "pin_checks"), _samples(r, "pin_forces_n")
    crossing = r["first_crossing"] - 1
    assert checks[crossing - 1][0] <= -cam.CREST_BEFORE_GOAL < checks[crossing][0]
    assert pin[crossing][0] > 0.9 * cam.LIFT and force[crossing] > 0
    tool = _samples(r, "tool_forces_n")
    free = max(i for i, value in enumerate(tool) if value > 0) + 1
    assert free < crossing + 20
    assert max(v for _, v, _ in checks[free : free + 12]) > checks[free][1] + 0.01
    assert min(force[crossing : crossing + 20]) < 0.25 * force[crossing]
    held = r["steps"] - r["stable_steps"]
    assert r["stable_steps"] / cam.PHYSICS_HZ > 0.3
    assert max(_samples(r, "contact_steps")) <= held
    assert all(abs(e) <= 0.005 and abs(v) <= 0.005 for e, v, _ in checks[held:])
    assert all(d > 0 and abs(v) <= 0.005 for d, v in pin[held:])
    assert min(force[held:]) > 0
    assert case["distance"] + r["error_m"] == r["final_qpos"][9]


def test_withdrawal_on_loaded_ramp_springs_back_and_slow_push_times_out():
    for mode in ("early", "slow"):
        case, r = cam.demo(mode)
        assert r["reason"] == "timeout" and not r["safe_success"]
        assert r["steps"] == 8 * cam.PHYSICS_HZ
        assert r["first_crossing"] is None and not r["engaged"]
        assert r["contact"] and r["peak_n"] <= 15
        travel = [e + case["distance"] for e, _, _ in _samples(r, "checks")]
        if mode == "early":
            assert r["detached"] and max(_samples(r, "pin_forces_n")) > 0
            assert travel[-1] < max(travel) / 3
        else:
            assert not r["detached"] and 0 < travel[-1] < case["distance"] / 2


def test_continued_push_overloads_backstop_and_aborts_on_first_violation():
    _, r = cam.demo("late")
    assert r["reason"] == "force_limit" and not r["safe_success"]
    assert r["first_crossing"] < r["steps"] < cam.MAX_STEPS
    assert r["error_m"] >= cam.STOP_AFTER_GOAL
    total = _samples(r, "forces_n")
    assert len(total) == r["steps"]
    assert max(total[:-1]) <= 15 < total[-1] == r["peak_n"]
    stop, tool = _samples(r, "stop_forces_n")[-1], _samples(r, "tool_forces_n")[-1]
    assert stop > 0 and tool > 0
    assert total[-1] == pytest.approx(stop + tool)


@pytest.mark.parametrize("delay", [1, 3, 5])
def test_delayed_markers_current_tcp_and_previous_tool_force(delay):
    assert (cam.PHYSICS_HZ, cam.POLICY_HZ, cam.MAX_STEPS) == (200, 20, 1600)
    case = _fixture(delay)
    replay = cam.model_for(case, visual=True)
    assert replay.joint("travel").qposadr[0] == 9
    assert replay.joint("deflection").qposadr[0] == 10
    assert replay.opt.timestep == 1 / cam.PHYSICS_HZ
    data = mj.MjData(replay)
    controller = cam.reference()

    def command(obs):
        assert set(obs) == {
            "tcp",
            "tip",
            "pivot",
            "force",
            "frame",
            "time",
            "direction",
            "goal",
            "gripper",
        }
        obs["tip"][0] = None
        return controller(obs)

    r = cam.run(case, command)
    assert json.loads(json.dumps(r, allow_nan=False)) == r
    rng = np.random.default_rng(case["sensor_seed"])
    history = [
        np.array([case["pivot"], case["start"]]) + rng.normal(0, case["noise"], (2, 3))
        for _ in range(5)
    ]
    previous = 0
    for i, row in enumerate(r["trace"]):
        data.qpos[:] = row["qpos"]
        mj.mj_forward(replay, data)
        history.append(
            np.array([case["pivot"], data.body("latch").xpos])
            + rng.normal(0, case["noise"], (2, 3))
        )
        obs = row["obs"]
        np.testing.assert_array_equal([obs["pivot"], obs["tip"]], history[-1 - delay])
        np.testing.assert_array_equal(obs["tcp"], data.site("tcp").xpos)
        assert obs["time"] == i / cam.POLICY_HZ and obs["force"] == previous
        previous = max(row["tool_forces_n"])
        assert len(row["checks"]) == min(10, r["steps"] - 10 * i)


def test_probe_budget_and_safety_precedence():
    class Probe:
        finished = False
        action = [0, 0, 0]

        def __call__(self, obs):
            return self.action

    probe = Probe()
    case = _fixture()
    r = cam.run(case, probe)
    assert r["reason"] == "timeout" and r["steps"] == 650
    probe.finished = True
    r = cam.run(case, probe)
    assert r["reason"] == "probe_complete" and r["steps"] == 10
    assert not r["safe_success"]
    for action, reason in (
        ([np.nan, 0, 0], "invalid_action"),
        ([0.01, 0, 0], "bounds"),
    ):
        probe.action = action
        r = cam.run(case, probe)
        assert r["reason"] == reason and r["steps"] == 0
    with pytest.raises(ValueError, match="clear the follower"):
        cam.layout(cam.FIXTURE_SEED, cam.FIXTURE_SEED, 1, 0.32, 0.08, 1.8, 0.012)
