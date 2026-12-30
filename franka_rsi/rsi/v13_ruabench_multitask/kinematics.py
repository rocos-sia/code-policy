"""Exact Franka Panda 7-DoF kinematics and smooth damped-LS IK in Panda base frame."""

from __future__ import annotations

import numpy as np

PANDA_Q_LO = np.array(
    [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=float
)
PANDA_Q_HI = np.array(
    [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=float
)

# Link origins and fixed rotations from the repository's Panda Menagerie MJCF.
OFFSETS = np.array(
    [
        [0, 0, 0.333],
        [0, 0, 0],
        [0, -0.316, 0],
        [0.0825, 0, 0],
        [-0.0825, 0.384, 0],
        [0, 0, 0],
        [0.088, 0, 0],
    ]
)
MOUNT = np.array(
    [
        np.eye(3) if not s else [[1, 0, 0], [0, 0, -s], [0, s, 0]]
        for s in (0, -1, 1, 1, -1, 1, 1)
    ]
)

Q_INIT = np.array([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741], dtype=np.float64)
Q_LO_SAFE = PANDA_Q_LO + 0.035
Q_HI_SAFE = PANDA_Q_HI - 0.035

# Fixed -pi/4 flange-to-hand rotation so hand_y matches gripper finger opening axis.
_C45 = float(np.cos(-np.pi / 4.0))
_S45 = float(np.sin(-np.pi / 4.0))
_R_FLANGE_TO_HAND = np.array(
    [[_C45, -_S45, 0.0], [_S45, _C45, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)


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


def solve_ik(
    q_seed: np.ndarray,
    target_pos: np.ndarray,
    target_z: tuple[float, float, float] = (0.0, 0.0, -1.0),
    target_y: tuple[float, float, float] = (0.0, -1.0, 0.0),
    *,
    iters: int = 32,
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
    goal = np.column_stack((np.cross(ty, tz), ty, tz))
    damping = 8e-4 * np.eye(6)

    for _ in range(iters):
        tcp, rh, jac = fk(q)
        ep = tpos - tcp
        delta = goal @ rh.T
        # Skew part of the relative rotation encodes axis * sin(angle).
        skew = (delta - delta.T) * 0.5
        er = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
        if delta.trace() < 1.0:
            # Large rotation, including pi where the skew part vanishes.
            axis = np.linalg.eigh(delta + delta.T)[1][:, -1]
            er = axis if axis @ er >= 0 else -axis
        if ep @ ep < 1.6e-7 and er @ er < 4e-6:
            break
        # J+ e + (I - J+ J) b, with one small linear solve per iteration.
        bias = 0.04 * (q_ref - q)
        residual = np.concatenate((ep, er)) - jac @ bias
        dq = bias + jac.T @ np.linalg.solve(jac @ jac.T + damping, residual)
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
