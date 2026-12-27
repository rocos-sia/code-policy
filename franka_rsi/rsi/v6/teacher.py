"""Privileged host-only reference. Never imported on the student path."""

import math

import numpy as np


class Reference:
    """Use the true bearing and angular velocity to label one bounded delta."""

    def __init__(self):
        self.phase = "approach"

    def action(self, layout, tcp, tip, angle, rate):
        tangent = layout["direction"] * np.array([-math.sin(angle), math.cos(angle), 0.0])
        behind = tip - 0.048 * tangent
        if self.phase == "approach":
            target = behind + [0.0, 0.0, 0.055]
            if np.linalg.norm(target - tcp) <= 0.003:
                self.phase = "lower"
        if self.phase == "lower":
            target = behind
            if np.linalg.norm(target - tcp) <= 0.003:
                self.phase = "push"
        if self.phase == "push":
            target = tip - 0.016 * tangent
            if (layout["goal"] - angle - 0.06 * rate) * layout["direction"] <= math.radians(1.5):
                self.phase = "withdraw"
        if self.phase == "withdraw":
            target = behind
        delta = target - tcp
        return delta * min(1.0, 0.008 / max(1e-12, np.linalg.norm(delta)))
