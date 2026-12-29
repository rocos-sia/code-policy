"""Nominal single Panda geometry. Estimates only, no privileged Isaac state."""

import numpy as np
from scipy.ndimage import label, find_objects
from franka_rsi.core.frames import PANDA_Q_LO, PANDA_Q_HI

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
# Standard external camera relative to the nominal panda_single base.
EYE = np.array([1.91, 0, 0.698])
FWD = np.array([-3.0, 0, -1]) / np.sqrt(10)
RIGHT = np.array([0, 1, 0])
UP = np.cross(RIGHT, FWD)
GAIN = np.full(7, 400.0)


def kinematics(q):
    p = np.zeros(3)
    r = np.eye(3)
    axes = []
    centers = []
    for offset, rot, c, s in zip(OFFSETS, MOUNT, np.cos(q), np.sin(q)):
        p = p + r @ offset
        r = r @ rot
        centers.append(p)
        axes.append(r[:, 2])
        r = r @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    p = p + 0.2104 * r[:, 2]
    return p, np.column_stack((np.cross(axes, p - centers), axes)).T


def detect(rgb):
    a = rgb[::8, ::8].astype(np.int16)
    ids, _ = label((a[:, :, 0] - a[:, :, 2] > 45) & (a[:, :, 0] - a[:, :, 1] > 20))
    h, w = ids.shape
    found = []
    for i, (ys, xs) in enumerate(find_objects(ids)):
        size = np.count_nonzero(ids[ys, xs] == i + 1)
        if size >= 3:
            found.append(
                (
                    size,
                    ((xs.stop + xs.start) / 2 - w / 2) / h,
                    ((ys.stop + ys.start) / 2 - h / 2) / h,
                )
            )
    return sorted(found, reverse=True)


def project(frame):
    # Flat support approximation for C-TR-01. Neither depth nor extrinsics are on the wire.
    visible = []
    for _, u, v in detect(frame)[:16]:
        ray = FWD + 2 * np.tan(np.deg2rad(21)) * (RIGHT * u - UP * v)
        if ray[2] < -0.05:
            p = EYE + ray * ((0.015 - EYE[2]) / ray[2])
            if 0.10 < p[0] < 0.85 and abs(p[1]) < 0.55:
                visible.append(p)
    return visible


def solve(q, j, delta):
    dq = j.T @ np.linalg.solve(
        j @ j.T + 0.003 * np.eye(6), np.r_[delta, [0.0, 0.0, 0.0]]
    )
    return np.clip(q + np.clip(dq, -0.025, 0.025), PANDA_Q_LO, PANDA_Q_HI)


def proxy(j, current, previous):
    if previous is None:
        return np.zeros(3)
    # A PD position error can reflect lag or friction as well as contact.
    a = j[:3]
    return np.linalg.solve(
        a @ a.T + 0.005 * np.eye(3), a @ (GAIN * (previous - current))
    )
