"""P0 Hard Gate: Three-way FK alignment between MuJoCo Menagerie, pin_ik (Pinocchio), and ultra-lavira Chain7.

Acceptance criterion (from Franka-GPT plan Section 11):
  - Across 50 random valid joint configurations:
      position error < 0.1 mm (1e-4 m)
      orientation error < 0.05 deg
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from franka_rsi.adapters.pin_ik_solver import PinIKSolver
from franka_rsi.core.frames import (
    DEFAULT_TCP_OFFSET,
    PANDA_Q_HI,
    PANDA_Q_LO,
    Q_READY,
    base_tcp_to_world_vlink,
    pose_error,
    world_vlink_to_base_tcp,
)
from franka_rsi.sim.mujoco_env import MuJoCoEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
ULTRA_ROOT = REPO_ROOT / "third_party" / "ultra-lavira-code"
if str(ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRA_ROOT))


def test_p0_three_way_fk_alignment_50_random_configs():
    from ultra_lavira.franka import robot_spec as RS
    from ultra_lavira.franka.kin_franka import Chain7

    cell_path = ULTRA_ROOT / "config" / "franka_cell.example.json"
    cell = RS.load_cell(str(cell_path))
    spec = RS.spec_from_cell(cell)
    assert abs(float(spec.tcp_offset) - DEFAULT_TCP_OFFSET) < 1e-9

    chain7 = Chain7(spec)
    pin_ik = PinIKSolver(joint_margin_rad=np.radians(5.0))
    mj_env = MuJoCoEnv(ik_solver=pin_ik, tcp_offset=DEFAULT_TCP_OFFSET)

    rng = np.random.default_rng(2026)
    margin = np.radians(5.0)
    configs = [Q_READY] + [rng.uniform(PANDA_Q_LO + margin, PANDA_Q_HI - margin) for _ in range(49)]

    max_dp_mj_pin = 0.0
    max_dr_mj_pin = 0.0
    max_dp_ul_pin = 0.0
    max_dr_ul_pin = 0.0

    for q in configs:
        T_pin = pin_ik.fk(q)
        T_mj = mj_env.fk_tcp(q)
        T_ul_world_vlink = chain7.fk("right", q)
        T_ul = world_vlink_to_base_tcp(
            T_ul_world_vlink,
            table_z_in_base=float(cell.get("table_z_in_base", 0.0)),
            tcp_offset=float(spec.tcp_offset),
        )

        # Round-trip check of world <-> base helper
        T_rt = base_tcp_to_world_vlink(
            T_ul,
            table_z_in_base=float(cell.get("table_z_in_base", 0.0)),
            tcp_offset=float(spec.tcp_offset),
        )
        assert np.allclose(T_rt, T_ul_world_vlink, atol=1e-10)

        dp1, dr1 = pose_error(T_mj, T_pin)
        dp2, dr2 = pose_error(T_ul, T_pin)
        max_dp_mj_pin = max(max_dp_mj_pin, dp1)
        max_dr_mj_pin = max(max_dr_mj_pin, dr1)
        max_dp_ul_pin = max(max_dp_ul_pin, dp2)
        max_dr_ul_pin = max(max_dr_ul_pin, dr2)

    assert max_dp_mj_pin < 1e-4, f"MuJoCo vs pin_ik position error {max_dp_mj_pin * 1000:.4f} mm >= 0.1 mm"
    assert np.degrees(max_dr_mj_pin) < 0.05, f"MuJoCo vs pin_ik rotation error {np.degrees(max_dr_mj_pin):.4f} deg >= 0.05 deg"
    assert max_dp_ul_pin < 1e-4, f"ultra-lavira vs pin_ik position error {max_dp_ul_pin * 1000:.4f} mm >= 0.1 mm"
    assert np.degrees(max_dr_ul_pin) < 0.05, f"ultra-lavira vs pin_ik rotation error {np.degrees(max_dr_ul_pin):.4f} deg >= 0.05 deg"
