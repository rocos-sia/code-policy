"""Geometry in metres. Normal input is force ON the obstacle."""

import numpy as np
from ..v8_1.learner import CompliantSafetyShield
from ..v9_1.recontact_guard import RecontactGuard


class SafeDescentGuard:
    def __init__(self):
        self.reroutes = self.retreats = 0

    @staticmethod
    def clear(start, end, boxes):
        # Segment slab test against obstacles inflated by the TCP envelope.
        p = np.asarray(start)
        d = np.subtract(end, p)
        if not np.isfinite([p, d]).all():
            raise ValueError("nonfinite sweep")
        for center, half in boxes:
            if not np.isfinite([center, half]).all() or np.min(half) <= 0:
                raise ValueError("invalid bounds")
            a, b = 0.0, 1.0
            for offset, r, v in zip(np.subtract(center, p), half, d):
                if abs(v) < 1e-10:
                    if abs(offset) > r:
                        a = 2.0
                        break
                else:
                    l, h = sorted(((offset - r) / v, (offset + r) / v))
                    a, b = max(l, a), min(h, b)
            if a <= b:
                return False
        return True

    def normal(self, vector):
        self.retreats += 1
        n = np.asarray(vector, float)
        if not np.isfinite(n).all():
            raise ValueError("invalid contact")
        return (
            -0.004 * n / np.linalg.norm(n)
            if np.linalg.norm(n) > 1e-6
            else np.array([0.0, 0.0, 0.003])
        )

    def approach(self, poses, key):
        pose = poses[key]
        u = np.asarray(pose["axis"])
        near = pose["pos"] - 0.043 * u
        boxes = []
        for k, o in poses.items():
            if k == key:
                continue
            axis = np.asarray(o["axis"])
            boxes.append(
                (
                    o["pos"] - (0.014 if axis[0] else 0.006) * axis,
                    np.array([0.041, 0.043, 0.030]) - 0.020 * np.abs(axis),
                )
            )
            boxes.append(
                (o["pos"] + 0.008 * axis - [0, 0, 0.014], [0.032, 0.032, 0.015])
            )
        for shift in (0, 0.004, 0.006, 0.008, 0.010):
            p = near + shift * u
            if self.clear(p + [0, 0, 0.045], p, boxes):
                self.reroutes += int(shift > 0)
                return shift
        return None


class Feed:
    def __init__(self):
        self.shield = CompliantSafetyShield(8.7, 12.0)
        self.guard = RecontactGuard()

    def step(self, x, request, force, t):
        o = dict(tcp=[x, 0, 0], force=force, time=t, vector=[force, 0, 0])
        a = self.shield.project(o, [request, 0, 0])[0]
        return self.guard.project(force, x, a, retreat=bool(self.shield.event))[0]
