"""P0 Verification: pin_ik speed/success rate, safety collision filtering, and Sim/Real RobotEnv parity."""
from __future__ import annotations

import time

import numpy as np

from franka_rsi.adapters.pin_ik_solver import PinIKSolver
from franka_rsi.adapters.ultra_lavira_env import UltraLaViRAEnvAdapter
from franka_rsi.core.frames import PANDA_Q_HI, PANDA_Q_LO, Q_READY, pose_error, top_down_tcp_pose
from franka_rsi.core.robot_env import RobotAPI
from franka_rsi.sim.mujoco_env import MuJoCoEnv


def test_p0_pin_ik_100_random_reachable_poses():
    solver = PinIKSolver(joint_margin_rad=np.radians(5.0), speed_timeout_s=0.002, distance_timeout_s=0.005)
    rng = np.random.default_rng(7)
    lo = PANDA_Q_LO + np.radians(8.0)
    hi = PANDA_Q_HI - np.radians(8.0)

    n_total = 100
    n_ok = 0
    t0 = time.perf_counter()
    for _ in range(n_total):
        q_gt = rng.uniform(lo, hi)
        T_goal = solver.fk(q_gt)
        q_seed = np.clip(q_gt + rng.normal(0.0, 0.15, size=7), solver.q_lo, solver.q_hi)
        q_sol = solver.solve(T_goal, q_seed=q_seed, check_collision=False, allow_branch_jump=True)
        if q_sol is None:
            continue
        dp, dr = pose_error(T_goal, solver.fk(q_sol))
        in_lims = bool(np.all(q_sol >= solver.q_lo - 1e-6) and np.all(q_sol <= solver.q_hi + 1e-6))
        if dp < 1e-3 and dr < 1e-2 and in_lims:
            n_ok += 1
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n_total

    assert n_ok >= 99, f"Expected >= 99/100 pin_ik solutions, got {n_ok}/100"
    assert avg_ms < 3.0, f"Expected avg pin_ik solve < 3.0 ms, got {avg_ms:.2f} ms"


def test_p0_pin_ik_batch_solve_many():
    solver = PinIKSolver(pool_size=4)
    poses = [
        top_down_tcp_pose([0.42 + 0.02 * i, -0.10 + 0.02 * i, 0.20 + 0.01 * (i % 4)], yaw_rad=0.1 * i)
        for i in range(16)
    ]
    sols = solver.solve_many(poses, q_seed=Q_READY, check_collision=False, allow_branch_jump=True)
    assert len(sols) == 16
    assert sum(q is not None for q in sols) == 16


def test_p0_safety_rejects_table_collision_both_envs():
    shadow_env = UltraLaViRAEnvAdapter(shadow=True, no_robot=True)
    mj_env = MuJoCoEnv(safety_layer=shadow_env.safety)

    try:
        # Target TCP 2 mm above table violates Franka fingertip + SafetyLayer table floor
        T_low = top_down_tcp_pose([0.46, 0.0, 0.002], yaw_rad=0.0)
        assert shadow_env.check_ik(T_low, check_collision=True) is None
        assert mj_env.check_ik(T_low, check_collision=True) is None

        res_sh = shadow_env.move_tcp(T_low)
        res_mj = mj_env.move_tcp(T_low)
        assert not res_sh.ok
        assert not res_mj.ok
    finally:
        shadow_env.close()


def _sample_skill_sequence(robot: RobotAPI) -> list[bool]:
    """Identical synchronous skill sequence executed identically on MuJoCoEnv and Shadow Franka."""
    outcomes = []
    p1 = top_down_tcp_pose([0.45, 0.0, 0.25], yaw_rad=0.0)
    p2 = top_down_tcp_pose([0.45, 0.0, 0.14], yaw_rad=0.0)
    p3 = top_down_tcp_pose([0.48, 0.12, 0.25], yaw_rad=np.radians(20.0))

    outcomes.append(robot.set_gripper(0.08))
    outcomes.append(robot.move_tcp(p1, mode="line", speed_scale=0.8).ok)
    outcomes.append(robot.move_tcp(p2, mode="line", speed_scale=0.6).ok)
    outcomes.append(robot.set_gripper(0.02))
    outcomes.append(robot.move_tcp(p3, mode="line", speed_scale=0.8).ok)
    outcomes.append(robot.set_gripper(0.08))
    return outcomes


def test_p0_unified_robot_env_parity_mujoco_and_shadow():
    shadow_env = UltraLaViRAEnvAdapter(shadow=True, no_robot=True)
    mj_env = MuJoCoEnv(safety_layer=shadow_env.safety)

    try:
        res_mj = _sample_skill_sequence(RobotAPI(mj_env))
        res_sh = _sample_skill_sequence(RobotAPI(shadow_env))

        assert all(res_mj), f"MuJoCo skill sequence failed: {res_mj}"
        assert all(res_sh), f"Shadow skill sequence failed: {res_sh}"
        assert shadow_env.safety.n_reject == 0
        assert mj_env.safety_rejects == 0
        assert len(mj_env.cmd_stream) > 0
        assert len(shadow_env.cmd_stream) > 0

        # Final TCP pose in canonical panda_link0 frame should agree closely across MuJoCo & Shadow
        dp, dr = pose_error(mj_env.get_state().tcp_pose_base, shadow_env.get_state().tcp_pose_base)
        assert dp < 0.01, f"Final TCP mismatch between MuJoCo & Shadow: {dp * 1000:.2f} mm"
        assert np.degrees(dr) < 2.0, f"Final rot mismatch between MuJoCo & Shadow: {np.degrees(dr):.2f} deg"
    finally:
        shadow_env.close()
