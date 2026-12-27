"""Fixed, executable planar push baselines with the same TCP interface."""

from types import SimpleNamespace

import numpy as np

from skill_library.primitives.push.policy import execute
from .runtime import bounded, target

GOAL = "orient_and_release"


class SeedPush:
    """Translate the actual v1.0 primitive's waypoints to the position-only contract."""

    def __init__(self):
        self.moves = []
        self.started = False

    def set_gripper(self, width, force_n):
        return width == 0.0

    def move_tcp(self, pose, mode, speed_scale):
        self.moves.append((pose[:3, 3].copy(), 0.008 * speed_scale / 0.8))
        return SimpleNamespace(ok=True)

    def __call__(self, o):
        if not self.started:
            self.started = True
            d = target(o) - o["tip"]
            obj = SimpleNamespace(
                id="marker",
                geometry="cylinder",
                pose_wxyz=(*o["tip"], 1, 0, 0, 0),
                dimensions=(0.026, 0.026, 0.026),
            )
            scene = SimpleNamespace(objects=[obj], table_height_m=o["tip"][2] - 0.028)
            outcome = execute(
                self, scene, obj.id, dict(direction_xy=d[:2], push_distance_m=np.linalg.norm(d[:2]))
            )
            if not outcome.ok:
                raise ValueError(outcome.message)
        while self.moves:
            point, speed = self.moves[0]
            err = point - o["tcp"]
            if np.linalg.norm(err) > 0.003:
                return bounded(err, speed)
            self.moves.pop(0)
        return [0.0, 0.0, 0.0]


def instruction(origin, frame, offset, speed=0.008, until="near", threshold=0.004):
    return dict(
        origin=origin, frame=frame, offset=list(offset), speed=speed, until=until, threshold=threshold
    )


def planar_push(clearance=0.046, distance=0.026, speed=0.006):
    """Goal-directed straight-line servo, compensated for contact radii.

    Re-estimate the destination from the measured object extent on every tick.
    Keep translation on the displacement axis, then lift clear of the object.
    """
    return dict(
        states=[
            instruction("initial", "chord", [-clearance, 0.0, 0.055]),
            instruction("initial", "chord", [-clearance, 0.0, 0.0]),
            instruction("goal", "chord", [-distance, 0.0, 0.0], speed, threshold=0.003),
            instruction("tcp", "world", [0.0, 0.0, 0.06]),
        ]
    )


class Pursuit:
    """Re-steer a point push from the observed marker toward its destination.

    This additional strong generic baseline has no model of mechanical constraints.
    It can correct lateral drift and withdraw on measured arrival.
    """

    def __init__(self, contact_speed=0.008):
        self.phase = 0
        self.speed = contact_speed

    def __call__(self, o):
        d = target(o) - o["tip"]
        d[2] = 0.0
        r = np.linalg.norm(d)
        u = d / max(r, 1.0e-9)
        tip = np.asarray(o["tip"])
        if self.phase == 2 and r <= 0.006:
            self.phase = 3
            self.clear = np.array(o["tcp"]) + [0.0, 0.0, 0.055]
        if self.phase == 3:
            return bounded(self.clear - o["tcp"])
        dest = tip - (0.046 if self.phase < 2 else 0.012) * u
        if self.phase == 0:
            dest[2] += 0.055
        delta = dest - o["tcp"]
        if self.phase < 2 and np.linalg.norm(delta) < 0.004:
            self.phase += 1
        return bounded(delta, self.speed if self.phase == 2 else 0.008)
