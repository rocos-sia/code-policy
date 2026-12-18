"""Adapter wrapping `ultra-lavira-code` (`TabletopRealEnv` / `FrankaRealEnv` + `SafetyLayer`)
into the unified `RobotEnv` interface without modifying any file inside `ultra_lavira/`.
"""
from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp

from franka_rsi.adapters.pin_ik_solver import PinIKSolver, UltraLaViRAPinIK
from franka_rsi.core.frames import (
    DEFAULT_TCP_OFFSET,
    Q_READY,
    make_T,
    pose_error,
    world_vlink_to_base_tcp,
)
from franka_rsi.core.robot_env import RobotEnv
from franka_rsi.core.types import MotionResult, RobotState

REPO_ROOT = Path(__file__).resolve().parents[2]
ULTRA_ROOT = REPO_ROOT / "third_party" / "ultra-lavira-code"
DEFAULT_CELL_PATH = ULTRA_ROOT / "config" / "franka_cell.example.json"


def _ensure_ultra_on_path() -> None:
    s = str(ULTRA_ROOT)
    if s not in sys.path:
        sys.path.insert(0, s)


class UltraLaViRAEnvAdapter(RobotEnv):
    """Unified `RobotEnv` backed by `ultra-lavira-code` (`shadow=True` offline or `real=True` FCI).

    - Preserves `SafetyLayer` (38 hand/camera collision spheres, joint margins, workspace box)
      and `FrankaRealEnv` 100 Hz CBF tabletop floor barrier untouched.
    - Mounts `PinIKSolver` as the primary IK engine.
    - Logs deterministic `cmd_stream` and reads `tau_ext` / `wrench_ext` when hardware provides them.
    """

    def __init__(
        self,
        cell_path: str | Path = DEFAULT_CELL_PATH,
        *,
        shadow: bool = True,
        no_robot: bool = True,
        ik_solver: PinIKSolver | None = None,
        q_init: np.ndarray = Q_READY,
        time_scale: float = 4.5,
    ):
        _ensure_ultra_on_path()
        from ultra_lavira.core import env_base, ra
        from ultra_lavira.core.env_base import FakeArm, FakeGripper, TabletopRealEnv
        from ultra_lavira.franka import env as FE, robot_spec as RS, runtime as RT

        self.shadow = bool(shadow)
        self.no_robot = bool(no_robot)
        self.cell_path = Path(cell_path)
        self.cell = RS.load_cell(str(self.cell_path))
        self.spec = RS.spec_from_cell(self.cell)
        self.table_z_in_base = float(self.cell.get("table_z_in_base", 0.0))
        self.tcp_offset = float(self.spec.tcp_offset)

        FE.install(self.spec, ik="dls", cell=self.cell)
        self.safety_cfg = RT.safety_cfg(self.cell)

        q0 = np.asarray(q_init, dtype=float).reshape(7)
        if not self.shadow and not self.no_robot:
            from ultra_lavira.franka.hw import FrankaHand, FrankyArm

            rc = self.cell["robot"]
            self._arm_hw = FrankyArm(
                rc["ip"],
                control=True,
                dynamics=rc.get("dynamics_factor", 0.3),
                dynamics_max=rc.get("dynamics_factor_max", 0.8),
            )
            g = self.cell.get("gripper") or {}
            self._grip_hw = FrankaHand(rc["ip"], speed=g.get("speed", 0.1), force=g.get("force", 25.0))
            arms = {"left": FakeArm(Q_READY), "right": self._arm_hw}
            grippers = {"right": self._grip_hw}
        else:
            self._arm_hw = FakeArm(q0)
            self._grip_hw = FakeGripper("right", held_width=None)
            arms = {"left": FakeArm(Q_READY), "right": self._arm_hw}
            grippers = {"left": FakeGripper("left"), "right": self._grip_hw}

        self._env = TabletopRealEnv(
            self.spec,
            arms,
            cams={},
            cell=RS.env_cell_dict(self.cell),
            time_scale=float(time_scale),
            safety=self.safety_cfg,
            instruction="franka_gpt",
            grippers=grippers,
            locked_arms=("left",),
        )
        self.safety = self._env.safety

        # Bind PinIKSolver with SafetyLayer collision guard and mount on ra._IK for compatibility
        self.ik = ik_solver if ik_solver is not None else PinIKSolver(
            joint_margin_rad=float(self.safety.cfg.joint_margin),
            collision_fn=self._safety_collides,
        )
        ra._IK = UltraLaViRAPinIK(
            self.ik,
            table_z_in_base=self.table_z_in_base,
            tcp_offset=self.tcp_offset,
            safety_layer=self.safety,
        )
        self._env_base = env_base
        self._chain = self._env.chain
        self.cmd_stream: list[dict[str, Any]] = []
        self._grip_width_m = 0.08
        self._t0 = time.monotonic()

    def _safety_collides(self, q: np.ndarray) -> bool:
        if self.safety.table_clearance_margin("right", q) < 0.0:
            return True
        _, why = self.safety.filter({"right": q}, {"right": q})
        return bool(why)

    def _read_ext_feedback(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        robot = getattr(self._arm_hw, "robot", None)
        if robot is None:
            return None, None
        try:
            st = robot.state
            tau = np.asarray(st.tau_ext_hat_filtered, dtype=float)
            wrench = np.asarray(st.O_F_ext_hat_K, dtype=float)
            return tau, wrench
        except Exception:  # noqa: BLE001
            return None, None

    def get_state(self) -> RobotState:
        q = np.asarray(self._arm_hw.read_q(), dtype=float).reshape(7)
        T_world_vlink = self._chain.fk("right", q)
        T_base_tcp = world_vlink_to_base_tcp(
            T_world_vlink,
            table_z_in_base=self.table_z_in_base,
            tcp_offset=self.tcp_offset,
        )
        w = self._grip_hw.read_width()
        width_m = float(self._grip_width_m if w is None else w)
        tau_ext, wrench_ext = self._read_ext_feedback()
        return RobotState(
            timestamp=time.monotonic() - self._t0,
            q=q,
            dq=np.zeros(7, dtype=float),
            tcp_pose_base=T_base_tcp,
            gripper_width_m=width_m,
            gripper_is_grasped=(self._grip_width_m < 0.015) and (width_m > 0.004),
            tau_ext=tau_ext,
            wrench_ext=wrench_ext,
        )

    def get_rgbd(self, cam: str = "cam_head") -> dict[str, Any] | None:
        return None

    def _send_safe_q(self, q_want: np.ndarray) -> tuple[bool, list[str]]:
        q_last = np.asarray(self._arm_hw.read_q(), dtype=float).reshape(7)
        safe, why = self.safety.filter({"right": np.asarray(q_want, dtype=float)}, {"right": q_last})
        if why:
            return False, why
        q_safe = safe["right"]
        self._arm_hw.send_q(q_safe)
        self.cmd_stream.append(
            {
                "t": round(time.monotonic() - self._t0, 5),
                "q_cmd": [round(float(v), 6) for v in q_safe],
                "gripper_width_m": round(self._grip_width_m, 5),
            }
        )
        return True, []

    def check_ik(
        self,
        T_base_tcp: np.ndarray,
        q_seed: np.ndarray | None = None,
        check_collision: bool = True,
    ) -> np.ndarray | None:
        seed = self.get_state().q if q_seed is None else np.asarray(q_seed, dtype=float).reshape(7)
        return self.ik.solve(
            T_base_tcp,
            q_seed=seed,
            check_collision=check_collision,
            collision_fn=self._safety_collides if check_collision else None,
            allow_branch_jump=True,
        )

    def move_joints(self, q_target: np.ndarray, speed_scale: float = 0.5) -> MotionResult:
        if self._env.stopped or self._env.hard_stopped:
            return MotionResult(ok=False, reason="estop")
        q_goal = np.asarray(q_target, dtype=float).reshape(7)
        if self._safety_collides(q_goal):
            return MotionResult(ok=False, reason="safety_reject", safety_rejects=1)

        q_start = self.get_state().q
        max_dq = float(np.max(np.abs(q_goal - q_start)))
        # Keep each tick strictly below SafetyCfg.max_dq_tick so SafetyLayer never clips/rejects valid paths
        step_dq = min(
            float(self.safety.cfg.max_dq_tick) * 0.9,
            0.04 * float(np.clip(speed_scale, 0.1, 2.0)),
        )
        n_steps = max(1, int(np.ceil(max_dq / max(step_dq, 1e-4))))

        for i in range(1, n_steps + 1):
            f = i / n_steps
            q_i = q_start * (1.0 - f) + q_goal * f
            ok, _why = self._send_safe_q(q_i)
            if not ok:
                return MotionResult(ok=False, reason="safety_reject", steps=i, safety_rejects=1)

        T_goal = world_vlink_to_base_tcp(
            self._chain.fk("right", q_goal),
            table_z_in_base=self.table_z_in_base,
            tcp_offset=self.tcp_offset,
        )
        dp, dr = pose_error(T_goal, self.get_state().tcp_pose_base)
        return MotionResult(ok=True, reason="ok", final_tcp_err_m=dp, final_rot_err_rad=dr, steps=n_steps)

    def move_tcp(
        self,
        T_base_tcp: np.ndarray,
        mode: str = "line",
        speed_scale: float = 0.5,
    ) -> MotionResult:
        if self._env.stopped or self._env.hard_stopped:
            return MotionResult(ok=False, reason="estop")
        T_goal = np.asarray(T_base_tcp, dtype=float).reshape(4, 4)
        st0 = self.get_state()

        if mode == "joint":
            q_goal = self.check_ik(T_goal, q_seed=st0.q, check_collision=True)
            if q_goal is None:
                return MotionResult(ok=False, reason="ik_fail")
            return self.move_joints(q_goal, speed_scale=speed_scale)

        T_start = st0.tcp_pose_base
        dp_total, dr_total = pose_error(T_goal, T_start)
        step_p = 0.015 * float(np.clip(speed_scale, 0.2, 2.0))
        step_r = np.radians(5.0) * float(np.clip(speed_scale, 0.2, 2.0))
        n_wp = max(1, int(np.ceil(dp_total / step_p)), int(np.ceil(dr_total / step_r)))
        slerp = Slerp([0.0, 1.0], Ro.from_matrix([T_start[:3, :3], T_goal[:3, :3]]))

        q_seed = st0.q.copy()
        waypoints: list[np.ndarray] = []
        for i in range(1, n_wp + 1):
            f = i / n_wp
            T_i = make_T(slerp(f).as_matrix(), T_start[:3, 3] * (1.0 - f) + T_goal[:3, 3] * f)
            q_i = self.ik.solve(
                T_i,
                q_seed=q_seed,
                check_collision=True,
                collision_fn=self._safety_collides,
                allow_branch_jump=False,
            )
            if q_i is None:
                return MotionResult(ok=False, reason="ik_fail", steps=i - 1)
            waypoints.append(q_i)
            q_seed = q_i

        total_steps = 0
        for q_wp in waypoints:
            res = self.move_joints(q_wp, speed_scale=speed_scale)
            total_steps += res.steps
            if not res.ok:
                return res

        dp, dr = pose_error(T_goal, self.get_state().tcp_pose_base)
        return MotionResult(ok=dp < 0.01, reason="ok" if dp < 0.01 else "stall", final_tcp_err_m=dp, final_rot_err_rad=dr, steps=total_steps)

    def set_gripper(self, width_m: float, force_n: float = 30.0) -> bool:
        if self._env.stopped or self._env.hard_stopped:
            return False
        w = float(np.clip(width_m, 0.0, 0.08))
        self._grip_width_m = w
        self._grip_hw.send(w)
        return True

    def stop(self) -> None:
        self._env.estop(hard=False, why="adapter_stop")

    def close(self) -> None:
        self._env.close()
