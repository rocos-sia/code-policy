"""Unified `RobotEnv` interface shared by `MuJoCoEnv` and `FrankaRealEnvAdapter`,
plus the restricted synchronous `RobotAPI` exposed to GPT-generated skills.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from franka_rsi.core.types import MotionResult, RobotState


class RobotEnv(ABC):
    """Unified robot execution interface implemented identically by MuJoCo and Franka backends."""

    @abstractmethod
    def get_state(self) -> RobotState:
        """Return current joint, TCP (`panda_link0`), gripper, and optional wrench state."""

    @abstractmethod
    def get_rgbd(self, cam: str = "cam_head") -> dict[str, Any] | None:
        """Return calibrated RGB-D dictionary (or None if camera is unavailable)."""

    @abstractmethod
    def move_joints(self, q_target: np.ndarray, speed_scale: float = 0.5) -> MotionResult:
        """Move smoothly to target 7-DOF joint configuration `q_target`."""

    @abstractmethod
    def move_tcp(
        self,
        T_base_tcp: np.ndarray,
        mode: str = "line",
        speed_scale: float = 0.5,
    ) -> MotionResult:
        """Move `panda_hand_tcp` to target 4x4 pose in `panda_link0` frame (`mode`: 'line' | 'joint')."""

    @abstractmethod
    def set_gripper(self, width_m: float, force_n: float = 30.0) -> bool:
        """Command Franka Hand total finger opening width in metres `[0.0, 0.08]`."""

    @abstractmethod
    def check_ik(
        self,
        T_base_tcp: np.ndarray,
        q_seed: np.ndarray | None = None,
        check_collision: bool = True,
    ) -> np.ndarray | None:
        """Solve collision-aware IK for `T_base_tcp`, returning 7-DOF `q` or None."""

    @abstractmethod
    def stop(self) -> None:
        """Immediately halt robot motion (safe hold)."""


class RobotAPI:
    """Narrow, synchronous facade injected into GPT-generated skills.

    Prevents GPT skills from touching private driver/simulator internals or safety configs.
    """

    def __init__(self, env: RobotEnv):
        self._env = env

    def get_state(self) -> RobotState:
        return self._env.get_state()

    def get_tcp_pose(self) -> np.ndarray:
        return self._env.get_state().tcp_pose_base.copy()

    def get_joint_positions(self) -> np.ndarray:
        return self._env.get_state().q.copy()

    def get_gripper_width(self) -> float:
        return float(self._env.get_state().gripper_width_m)

    def get_ext_wrench(self) -> np.ndarray | None:
        w = self._env.get_state().wrench_ext
        return None if w is None else w.copy()

    def check_ik(
        self,
        T_base_tcp: np.ndarray,
        q_seed: np.ndarray | None = None,
        check_collision: bool = True,
    ) -> np.ndarray | None:
        return self._env.check_ik(T_base_tcp, q_seed=q_seed, check_collision=check_collision)

    def move_tcp(
        self,
        T_base_tcp: np.ndarray,
        mode: str = "line",
        speed_scale: float = 0.5,
    ) -> MotionResult:
        return self._env.move_tcp(T_base_tcp, mode=mode, speed_scale=speed_scale)

    def move_joints(self, q_target: np.ndarray, speed_scale: float = 0.5) -> MotionResult:
        return self._env.move_joints(q_target, speed_scale=speed_scale)

    def set_gripper(self, width_m: float, force_n: float = 30.0) -> bool:
        return self._env.set_gripper(width_m=float(width_m), force_n=float(force_n))

    def stop(self) -> None:
        self._env.stop()
