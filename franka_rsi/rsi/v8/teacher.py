"""Trusted teacher. Only local two-axis difference labels leave this file."""

import math
import numpy as np
from .learner import project


def label(c, d, student):
    a = student.base.copy()
    if student.x is not None:
        left = c["distance"] - float(d.qpos[9])
        center = c.get("center", 0.0)
        if center:
            w = math.exp(-(((left - center - 0.003) / 0.017) ** 4))
            direction = -0.00152 - 0.00016 * math.tanh(d.qpos[10] / 0.0004)
            a[1] = (1 - w) * np.clip(a[1], -0.0009, 0.0009) + w * direction
            a[0] = min(
                0.0053,
                0.0043 - 0.00013 * student.load + 0.014 * (0.035 - float(d.qvel[9])),
            )
            if left < 0.016:
                a[0] = min(a[0], 0.0034)
        else:
            a[0] = min(a[0], 0.0053 if left > 0.023 else 0.00385)
        a = project(a, student.load)
        student.samples.append((student.x, (a - student.base)[:2]))
    return a


def reference(c, mode="normal"):
    """Isolated positive control. No student fit or deployment knowledge."""
    from ..v7_2.learner import Drive, fixed
    from .world import roll

    class Reference:
        def __init__(self):
            self.driver = Drive(
                dict(
                    fixed(
                        0.005,
                        {
                            "normal": 0.003,
                            "late": -0.025,
                            "early": 0.043,
                            "slow": 0.003,
                        }[mode],
                    ),
                    lag=0.05 * c["delay"],
                    tracking=0.9,
                ),
                0.005,
            )
            self.samples = []
            self.load = 0.0

        def __call__(self, obs):
            self.base = np.array(self.driver(obs))
            self.load = max(obs["force"], 0.85 * self.load)
            self.x = (
                True
                if self.driver.phase == 2 and self.driver.contact is not None
                else None
            )
            return self.base

    def action(case, data, ref):
        command = label(case, data, ref)
        if mode == "slow" and ref.x:
            command[0] = 0.0007
        return command

    return roll(c, Reference(), teacher=action, execute=True)
