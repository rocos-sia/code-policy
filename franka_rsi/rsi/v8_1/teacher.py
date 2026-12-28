"""Isolated positive control and the only privileged imitation arm."""

import numpy as np
from ..v7_2.learner import fixed
from . import world, learner


def label(case, data, student):
    a = student.base.copy()
    if student.x is None:
        return a
    q, side = data.qpos[9:11]
    left = case["distance"] - q
    # Independent geometry-aware teacher. Only the imitation arm sees deltas.
    a[0] = min(0.00415 if left > 0.015 else 0.00335, a[0])
    if q > 0.013 and left > 0.009:
        a[1] = -0.0014 - 0.00008 * np.tanh(side / 0.0004)
    student.samples.append((student.x, (a - student.base)[:2]))
    return a


class Reference:
    def __init__(self, c, early=False):
        p = dict(
            fixed(0.0058, 0.038 if early else 0.0025),
            tracking=0.9,
            lag=0.05 * c["delay"],
            crawl=0.0038,
        )
        self.drive = learner.v8.legacy.Drive(p, 0.006)
        self.samples = []
        self.x = None

    def __call__(self, o):
        self.base = np.asarray(self.drive(o))
        self.x = self.drive.contact if self.drive.phase == 2 else None
        return self.base


def solve(c, early=False):
    return world.roll(c, Reference(c, early), teacher=label, execute=True)
