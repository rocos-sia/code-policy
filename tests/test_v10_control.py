import pytest
import numpy as np
from franka_rsi.rsi.v10_ruabench import ABLATION, METHODS, BACKEND, MODES
from franka_rsi.rsi.v10_ruabench.guards import SafeDescentGuard, Feed
from franka_rsi.rsi.v10_ruabench.clock import Mailbox
from franka_rsi.rsi.v10_ruabench.mujoco_four_mode import episode
from franka_rsi.rsi.v10_ruabench.agent_adapter import Planner


@pytest.mark.parametrize("mode,n", zip(MODES, [0, 50, 100, 400]))
def test_latency(mode, n):
    r, t = episode("M1", 0, METHODS[0], mode)
    assert r["think_steps"] == n and r["backend"] == BACKEND
    assert abs(t["qpos"][n // 10, 6] - 0.022 * n / 200) < 0.001
    assert len(t["totals"]) == r["steps"]


def test_sweep():
    box = [([0, 0, 0], [1, 1, 1])]
    assert not SafeDescentGuard.clear([0, 0, 3], [0, 0, -3], box)
    assert not SafeDescentGuard.clear([1, 0, 3], [1, 0, -2], box)
    assert SafeDescentGuard.clear([2, 0, 3], [2, 0, -2], box)
    assert SafeDescentGuard.clear([0, 0, 3], [0, 0, 2], box)
    with pytest.raises(ValueError):
        SafeDescentGuard.clear([0, 0, np.nan], [0, 0, 0], box)


def test_retreat():
    class Kit:
        def move_delta(self, dxyz, *, substeps):
            assert substeps == 1
            return dxyz

        def observe(self):
            return "blocked"

    p = Planner(Kit())
    assert (
        p.step([0, 0, 0.006], [0, 0, -0.008], [([0, 0, 0], [0.01] * 3)], [0, 0, 0], 0)
        == "blocked"
    )
    v = [-4.14, 0, -5.25]
    assert np.dot(p.step([0, 0, 0], [0, 0, -0.008], [], v, 0.05), v) < 0
    with pytest.raises(RuntimeError):
        p.step([0] * 3, [0] * 3, [], [15, 0, 0], 0)
    assert Feed().step(0, 0.008, 0, 0) <= 0.0017


def test_v91_regression():
    off, t = episode("M5", 0, ABLATION, "realtime")
    on, _ = episode("M5", 0, METHODS[2], "realtime")
    assert off["steps"] == 1931 and off["adjacent"] == off["hard"] == 1
    assert t["totals"][-1] == pytest.approx(46.2148, abs=0.01)
    assert on["SR"] == 100 and on["adjacent"] == on["hard"] == 0 and on["reroutes"] == 1


def test_cancellation():
    b = Mailbox(METHODS[2], 40)
    b.submit(0, "pick", 0)
    b.submit(12, "pick", 1)
    assert b.poll(40) is None and b.poll(52)["target"] == 1
    r, t = episode("M2", 0, METHODS[2], "realtime")
    assert r["cancel"] == 1 and r["SR"] == 100 and set(t["order"]) == {0, 1}


@pytest.mark.parametrize("task", ["M1", "M2", "M3", "M4"])
def test_no_brain(task):
    a, t = episode(task, 0, METHODS[3], "offline")
    b, u = episode(task, 0, METHODS[3], "realtime")
    assert a["brain_calls"] == b["brain_calls"] == 0
    np.testing.assert_array_equal(t["qpos"], u["qpos"])
    assert 0 <= a["AT_Score"] <= a["Score"] <= 100
    if task == "M4":
        assert a["disturbance"] and a["shield"] and a["residual"]


def test_jacobian_matches_finite_differences():
    from franka_rsi.rsi.v10_ruabench.visual_servo import kinematics

    q = np.array([0, -0.569, 0, -2.81, 0, 3.037, 0.741])
    p, j = kinematics(q)
    for i, d in enumerate(np.eye(7) * 1e-7):
        np.testing.assert_allclose(
            (kinematics(q + d)[0] - p) * 1e7, j[:3, i], atol=1e-6
        )


def test_open_loop_vault():
    r, t = episode("M5", 0, METHODS[0], "realtime")
    assert r["brain_calls"] >= 1 and not np.any(t["action"][:40])
