"""Exact Franka Panda 7-DoF kinematics and smooth damped-LS IK in Panda base frame."""

from __future__ import annotations

import numpy as np

from franka_rsi.core.frames import PANDA_Q_HI, PANDA_Q_LO
from franka_rsi.rsi.v10_ruabench.visual_servo import MOUNT, OFFSETS

Q_INIT = np.array([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741], dtype=np.float64)
Q_LO_SAFE = PANDA_Q_LO + 0.035
Q_HI_SAFE = PANDA_Q_HI - 0.035

# Fixed -pi/4 flange-to-hand rotation so hand_y matches gripper finger opening axis.
_C45 = float(np.cos(-np.pi / 4.0))
_S45 = float(np.sin(-np.pi / 4.0))
_R_FLANGE_TO_HAND = np.array(
    [[_C45, -_S45, 0.0], [_S45, _C45, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)

# Nominal inspection pose: holds grasped parcel centered in main_rgb with bottom facing camera.
Q_INSPECT = np.array([0.0, 0.30, 0.0, -2.30, 0.0, 3.65, 0.785], dtype=np.float64)
Q_INSPECT_HIGH = np.array([0.0, 0.15, 0.0, -2.05, 0.0, 3.68, 0.785], dtype=np.float64)


def fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (tcp_xyz, r_hand_3x3, jacobian_6x7) in Panda base frame."""
    p = np.zeros(3, dtype=np.float64)
    r = np.eye(3, dtype=np.float64)
    axes = []
    centers = []
    for offset, rot, c, s in zip(OFFSETS, MOUNT, np.cos(q), np.sin(q)):
        p = p + r @ offset
        r = r @ rot
        centers.append(p.copy())
        axes.append(r[:, 2].copy())
        r = r @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_hand = r @ _R_FLANGE_TO_HAND
    tcp = p + 0.2104 * r_hand[:, 2]
    jac = np.column_stack((np.cross(axes, tcp - centers), axes)).T
    return tcp, r_hand, jac


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product for two fixed 3-vectors in the IK inner loop."""
    x, y, z = a
    u, v, w = b
    return np.array([y * w - z * v, z * u - x * w, x * v - y * u])


def solve_ik(
    q_seed: np.ndarray,
    target_pos: np.ndarray,
    target_z: tuple[float, float, float] = (0.0, 0.0, -1.0),
    target_y: tuple[float, float, float] = (0.0, -1.0, 0.0),
    *,
    iters: int = 45,
    q_null: np.ndarray | None = None,
) -> np.ndarray:
    """Solve 6-DoF Panda IK with elbow-up nullspace bias."""
    q = np.asarray(q_seed, dtype=np.float64).copy()
    tpos = np.asarray(target_pos, dtype=np.float64)
    tz = np.asarray(target_z, dtype=np.float64)
    tz = tz / max(float(np.linalg.norm(tz)), 1e-9)
    ty = np.asarray(target_y, dtype=np.float64)
    ty = ty - np.dot(ty, tz) * tz
    ty = ty / max(float(np.linalg.norm(ty)), 1e-9)
    q_ref = Q_INIT if q_null is None else np.asarray(q_null, dtype=np.float64)
    damping = 1.2e-3 * np.eye(6)
    identity = np.eye(7)

    for _ in range(iters):
        tcp, rh, jac = fk(q)
        ep = tpos - tcp
        ez = _cross3(rh[:, 2], tz)
        ey = _cross3(rh[:, 1], ty)
        er = ez + 0.65 * ey
        if float(np.linalg.norm(ep)) < 5e-4 and float(np.linalg.norm(er)) < 5e-3:
            break
        err = np.concatenate((ep, 0.55 * er))
        jjt = jac @ jac.T + damping
        j_pinv = jac.T @ np.linalg.inv(jjt)
        null = (identity - j_pinv @ jac) @ (0.12 * (q_ref - q))
        dq = j_pinv @ err + null
        q = np.clip(q + np.clip(dq, -0.18, 0.18), Q_LO_SAFE, Q_HI_SAFE)
    return q


def step_toward_q(
    q_cur: np.ndarray, q_goal: np.ndarray, max_dq: float = 0.065
) -> np.ndarray:
    """Rate-limited joint-space interpolation step."""
    diff = np.asarray(q_goal, dtype=np.float64) - np.asarray(q_cur, dtype=np.float64)
    m = float(np.max(np.abs(diff)))
    if m <= max_dq or m < 1e-9:
        return np.clip(q_goal, Q_LO_SAFE, Q_HI_SAFE)
    return np.clip(q_cur + diff * (max_dq / m), Q_LO_SAFE, Q_HI_SAFE)


def estimate_travel_time(
    q_cur: np.ndarray, q_goal: np.ndarray, max_dq: float = 0.065, dt: float = 0.05
) -> float:
    """Estimate execution time in seconds for joint move at 20 Hz."""
    m = float(np.max(np.abs(np.asarray(q_goal) - np.asarray(q_cur))))
    return (m / max(max_dq, 1e-6)) * dt
