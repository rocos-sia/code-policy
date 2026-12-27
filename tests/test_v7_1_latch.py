"""Mechanical fixtures independent of all V7.1 development and scoring sets."""

from copy import copy
import json

import mujoco as mj
import numpy as np
import pytest

from franka_rsi.rsi.v7_1 import latch_env as latch


def _samples(result, key):
    return [value for row in result["trace"] for value in row[key]]


def test_success_requires_real_crossing_and_sustained_detached_hold():
    case, result = latch.demo("success")
    assert result["safe_success"] and result["reason"] == "success"
    assert result["contact"] and result["detached"] and result["engaged"]
    assert result["first_contact"] < result["first_crossing"] < result["steps"]
    assert result["stable_steps"] / latch.PHYSICS_HZ > 0.3
    assert result["peak_n"] == max(_samples(result, "forces_n")) <= 15
    crest = -latch.CREST_BEFORE_GOAL
    crossing = result["first_crossing"] - 1
    plunger = _samples(result, "checks")
    pin = _samples(result, "pin_checks")
    pin_force = _samples(result, "pin_forces_n")
    assert plunger[crossing - 1][0] <= crest < plunger[crossing][0]
    assert pin_force[crossing] > 0 and pin[crossing][0] > 0
    held = result["steps"] - result["stable_steps"]
    assert max(_samples(result, "contact_steps")) <= held
    assert all(abs(e) <= 0.005 and abs(v) <= 0.005 for e, v, _ in plunger[held:])
    assert all(d > 0 and abs(v) <= 0.005 for d, v in pin[held:])
    assert min(pin_force[held:]) > 0
    assert max(_samples(result, "stop_forces_n")[held:]) == 0
    assert case["distance"] + result["error_m"] == result["final_qpos"][9]


def test_native_spring_retains_plunger_even_without_rail_friction():
    # Start on the far flank, clear of both stop and pin. Let the mechanism
    # run freely for two seconds with the robot parked overhead. No run()
    # bookkeeping, applied forces, controller, joint resets or callbacks.
    case = latch.layout(8931, 8931, 3, 0.32, 0, 2.2, 0.090)
    original = latch.model_for(case)
    assert original.nu == 8 and original.nq == 11
    assert original.joint("travel").stiffness[0] > 0
    assert original.joint("deflection").stiffness[0] > 0

    def released(disable_pin_spring):
        model = copy(original)
        if disable_pin_spring:
            model.joint("deflection").stiffness[0] = 0
        data = latch.physics._reset(model, case["start"], model.site("tcp").id)
        data.qpos[9] = case["distance"] + 0.002
        data.ctrl[:7] = (
            data.qpos[:7] + data.qfrc_bias[:7] / model.actuator_gainprm[:7, 0]
        )
        data.ctrl[7] = 0.0005 / 0.04 * 255
        mj.mj_step(model, data, nstep=2 * latch.PHYSICS_HZ)
        assert not data.warning.number.any()
        return data.qpos[9]

    assert abs(released(False) - case["distance"]) < 0.002
    assert abs(released(True)) < 0.002
    assert original.joint("deflection").stiffness[0] > 0


def test_early_withdrawal_returns_and_slow_push_runs_out_of_time():
    for mode in ("early", "slow"):
        case, result = latch.demo(mode)
        assert result["reason"] == "timeout" and not result["safe_success"]
        assert result["steps"] == 8 * latch.PHYSICS_HZ
        assert result["contact"] and result["peak_n"] <= 15
        assert result["first_crossing"] is None and not result["engaged"]
        checks = _samples(result, "checks")
        travel = [case["distance"] + e for e, _, _ in checks]
        if mode == "early":
            assert result["detached"]
            assert max(travel) > case["distance"] / 2
            assert travel[-1] < max(travel) / 3
            assert min(v for _, v, _ in checks) < 0
        else:
            assert not result["detached"]
            assert 0 < travel[-1] < case["distance"] / 2


def test_late_stop_counts_all_contacts_and_aborts_on_first_violation():
    _, result = latch.demo("late")
    assert result["reason"] == "force_limit" and not result["safe_success"]
    assert result["first_crossing"] < result["steps"] < latch.MAX_STEPS
    assert result["error_m"] >= latch.STOP_AFTER_GOAL
    forces = _samples(result, "forces_n")
    assert len(forces) == result["steps"]
    assert max(forces[:-1]) <= 15 < forces[-1] == result["peak_n"]
    impact = _samples(result, "stop_forces_n")[-1]
    tool = _samples(result, "tool_forces_n")[-1]
    assert impact > 0 and tool > 0
    assert forces[-1] == pytest.approx(impact + tool)


def test_public_observations_and_replay_are_v7_compatible():
    assert (latch.PHYSICS_HZ, latch.POLICY_HZ, latch.MAX_STEPS) == (200, 20, 1600)
    case, expected = latch.demo("success")
    decoded = json.loads(json.dumps(case, allow_nan=False))
    commands = latch.reference()

    def check_and_mutate(obs):
        assert set(obs) == {
            "tip",
            "tcp",
            "pivot",
            "gripper",
            "time",
            "force",
            "frame",
            "goal",
            "direction",
        }
        command = commands(obs)
        obs["tip"][0] = None
        return command

    result = latch.run(decoded, check_and_mutate)
    assert result == expected
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    model = latch.model_for(decoded, visual=True)
    assert model.opt.timestep == 1 / latch.PHYSICS_HZ
    assert model.nq == len(result["final_qpos"])
    assert model.joint("travel").qposadr[0] == 9
    assert model.joint("deflection").qposadr[0] == 10
    previous = 0
    for i, row in enumerate(result["trace"]):
        assert row["obs"]["time"] == i / latch.POLICY_HZ
        assert row["obs"]["force"] == previous
        previous = max(row["tool_forces_n"])
        steps = min(10, result["steps"] - i * 10)
        assert len(row["qpos"]) == model.nq
        for field in (
            "checks",
            "pin_checks",
            "forces_n",
            "pin_forces_n",
            "tool_forces_n",
            "stop_forces_n",
        ):
            assert len(row[field]) == steps


@pytest.mark.parametrize("delay", [1, 3, 5])
def test_only_noisy_marker_pair_is_delayed(delay):
    case = latch.layout(8931, 8931, delay, 0.32, 0.08, 1.8, 0.090)
    rng = np.random.default_rng(case["sensor_seed"])
    history = [
        np.array([case["pivot"], case["start"]]) + rng.normal(0, case["noise"], (2, 3))
        for _ in range(5)
    ]
    model = latch.model_for(case)
    data = mj.MjData(model)
    for row in latch.run(case, latch.reference())["trace"]:
        data.qpos[:] = row["qpos"]
        mj.mj_forward(model, data)
        obs = row["obs"]
        history.append(
            np.array([case["pivot"], data.body("latch").xpos])
            + rng.normal(0, case["noise"], (2, 3))
        )
        np.testing.assert_array_equal([obs["pivot"], obs["tip"]], history[-1 - delay])
        np.testing.assert_array_equal(obs["tcp"], data.site("tcp").xpos)


@pytest.mark.parametrize("mass", [0.24, 0.42])
@pytest.mark.parametrize("distance", [0.075, 0.105])
@pytest.mark.parametrize("friction", [0.045, 0.12])
@pytest.mark.parametrize("damping", [1.3, 2.2])
@pytest.mark.parametrize("x", [0.350, 0.390])
def test_reference_at_mechanical_range_endpoints(mass, distance, friction, damping, x):
    case = latch.layout(8931, 8931, 5, mass, friction, damping, distance)
    case["start"][0] = x
    case["pivot"][0] = x + distance
    case["noise"] = 0.0005
    result = latch.run(case, latch.reference())
    assert result["safe_success"] and result["peak_n"] <= 15


def test_reject_invalid_command_and_initial_overlap():
    case = latch.layout(8931, 8931, 1, 0.32, 0.08, 1.8, 0.090)
    for action, reason in (
        ([np.nan, 0, 0], "invalid_action"),
        ([0.01, 0, 0], "bounds"),
    ):
        result = latch.run(case, lambda _: action)
        assert result["reason"] == reason and result["steps"] == 0
    with pytest.raises(ValueError, match="clear the detent"):
        latch.layout(8931, 8931, 1, 0.32, 0.08, 1.8, 0.012)
