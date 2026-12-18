"""Canonical coordinate frame conversions for Franka-GPT.

Canonical convention used throughout `franka_rsi`:
  - Base frame: `panda_link0` (tabletop sits at `z = table_z_in_base`, default `0.0 m`).
  - End-effector TCP frame (`panda_hand_tcp`):
      * Origin at fingertip pad center (`tcp_offset = 0.1034 m` along `panda_hand +z`,
        where `panda_hand` sits at `panda_link8 @ Rz(-pi/4)`).
      * `+z` = approach axis (pointing downward `[0, 0, -1]` for top-down grasp).
      * `+y` = finger opening axis.
  - Quaternions are explicitly `[qw, qx, qy, qz]` (`wxyz`) unless suffixed `_xyzw`.

Conversion to `ultra-lavira-code`:
  - Policy world frame: `T_world_base = Trans(0, -0.65, 0.766 - table_z_in_base) @ Rz(+90 deg)`.
  - Virtual link6 (`vlink6`): `T_link8_vlink6 = Rz(-45 deg) @ Ry(-90 deg) @ Rx(180 deg)`,
    so `T_hand_vlink6 = Ry(-90 deg) @ Rx(180 deg)` (vlink6 `+x` = hand `+z`, vlink6 `+y` = hand `-y`).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Ro

PANDA_Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=float)
PANDA_Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=float)
Q_READY = np.array([0.0, -np.pi / 4.0, 0.0, -3.0 * np.pi / 4.0, 0.0, np.pi / 2.0, np.pi / 4.0], dtype=float)

DEFAULT_TCP_OFFSET = 0.1034
DEFAULT_FLANGE_D = 0.107
ULTRA_TABLE_Z = 0.766
ULTRA_BASE_XY = np.array([0.0, -0.65], dtype=float)


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def T_to_pose_wxyz(T: np.ndarray) -> np.ndarray:
    """Convert 4x4 homogeneous transform to `[x, y, z, qw, qx, qy, qz]`."""
    T = np.asarray(T, dtype=float)
    qx, qy, qz, qw = Ro.from_matrix(T[:3, :3]).as_quat()
    return np.array([T[0, 3], T[1, 3], T[2, 3], qw, qx, qy, qz], dtype=float)


def pose_wxyz_to_T(pose_wxyz: np.ndarray | list[float]) -> np.ndarray:
    """Convert `[x, y, z, qw, qx, qy, qz]` to 4x4 homogeneous transform."""
    p = np.asarray(pose_wxyz, dtype=float).reshape(7)
    R = Ro.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
    return make_T(R, p[:3])


def pose_error(T_target: np.ndarray, T_actual: np.ndarray) -> tuple[float, float]:
    """Return `(position_err_m, rotation_err_rad)` between two 4x4 transforms."""
    dp = float(np.linalg.norm(T_target[:3, 3] - T_actual[:3, 3]))
    R_err = T_target[:3, :3] @ T_actual[:3, :3].T
    dr = float(np.linalg.norm(Ro.from_matrix(R_err).as_rotvec()))
    return dp, dr


# Fixed frame transforms on the Franka flange/hand
T_LINK8_HAND = make_T(_rot_z(-np.pi / 4.0), np.zeros(3))
T_HAND_VLINK = make_T(_rot_y(-np.pi / 2.0) @ _rot_x(np.pi), np.zeros(3))
T_VLINK_HAND = np.linalg.inv(T_HAND_VLINK)
T_LINK8_VLINK = T_LINK8_HAND @ T_HAND_VLINK


def T_hand_tcp(tcp_offset: float = DEFAULT_TCP_OFFSET) -> np.ndarray:
    """Transform from `panda_hand` origin to `panda_hand_tcp` (`+z` by `tcp_offset`)."""
    return make_T(np.eye(3), np.array([0.0, 0.0, float(tcp_offset)]))


def T_vlink_tcp(tcp_offset: float = DEFAULT_TCP_OFFSET) -> np.ndarray:
    """Transform from `ultra-lavira` virtual link6 to canonical `panda_hand_tcp`."""
    return T_VLINK_HAND @ T_hand_tcp(tcp_offset)


def T_world_base(table_z_in_base: float = 0.0) -> np.ndarray:
    """`ultra-lavira` policy world frame from `panda_link0` base frame."""
    return make_T(
        _rot_z(np.pi / 2.0),
        np.array([ULTRA_BASE_XY[0], ULTRA_BASE_XY[1], ULTRA_TABLE_Z - float(table_z_in_base)]),
    )


def base_tcp_to_world_vlink(
    T_base_tcp: np.ndarray,
    *,
    table_z_in_base: float = 0.0,
    tcp_offset: float = DEFAULT_TCP_OFFSET,
) -> np.ndarray:
    """Convert canonical `T_{base <- tcp}` to `ultra-lavira` `T_{world <- vlink6}`."""
    T_wb = T_world_base(table_z_in_base)
    T_tcp_vlink = np.linalg.inv(T_vlink_tcp(tcp_offset))
    return T_wb @ np.asarray(T_base_tcp, dtype=float) @ T_tcp_vlink


def world_vlink_to_base_tcp(
    T_world_vlink: np.ndarray,
    *,
    table_z_in_base: float = 0.0,
    tcp_offset: float = DEFAULT_TCP_OFFSET,
) -> np.ndarray:
    """Convert `ultra-lavira` `T_{world <- vlink6}` to canonical `T_{base <- tcp}`."""
    T_bw = np.linalg.inv(T_world_base(table_z_in_base))
    return T_bw @ np.asarray(T_world_vlink, dtype=float) @ T_vlink_tcp(tcp_offset)


def top_down_tcp_pose(xyz_base: np.ndarray | list[float], yaw_rad: float = 0.0) -> np.ndarray:
    """Build a canonical top-down grasp pose (`+z` pointing straight down `[0, 0, -1]`) in `panda_link0`."""
    # Base top-down: R_x(pi) maps +z -> -z and +y -> -y; compose R_z(yaw) on the left in base frame.
    R = _rot_z(float(yaw_rad)) @ _rot_x(np.pi)
    return make_T(R, np.asarray(xyz_base, dtype=float))
