"""Independent feasibility check, never a teaching signal or a tournament arm.

Build a minimum-length alternating-axis path through the measured handle
frames. No privileged attachment labels or K.
"""

from itertools import permutations

import numpy as np
from ..v7.student import bound
from ..v7_2.learner import Drive, fixed


class Survey:
    aborts = 0

    def go(self, point):
        while np.linalg.norm(point - self.o["tcp"]) > 0.0032:
            self.o = self.advance(bound(point - self.o["tcp"], 0.008))

    def push(self, k):
        pose = self.o["poses"][k]
        pt = np.array(pose["pos"])
        u = np.array(pose["axis"])
        up = np.array([0, 0, 0.047])
        high = np.array(self.o["tcp"])
        high[2] = pt[2] + 0.047
        self.go(high)
        self.go(pt - 0.045 * u + up)
        end = self.o["goal"] if k == "target" else pt + 0.024 * u
        drive = Drive(
            dict(fixed(0.005, 0.0025), tracking=0.9, lag=0.05, crawl=0.00365), 0.006
        )
        count = 0
        back = retry = 0
        for _ in range(405):
            o = self.o
            p = np.array(o["poses"][k]["pos"])
            x = (p - pt) @ u
            action = np.asarray(drive(dict(o, tip=p, pivot=end)))
            if drive.phase == 2 and drive.contact is not None:
                # Tangential unload along a compliant rail, irrespective of
                # whether the fixture actually has a spring-loaded follower.
                if k == "target" and x > 0.014 and (end - p) @ u > 0.010:
                    action[1] = -0.00138
                action = bound(action, 0.0036)
                if x > 0.018 and (end - p) @ u > 0.012:
                    if not back and o["force"] > 6.25:
                        back, retry = 9, 0
                    if back:
                        action = -0.003 * u if back > 5 else np.zeros(3)
                        back -= 1
                        retry = 33
                    elif retry:
                        action[0] = min(action[0], 0.00052 if retry > 6 else 0.00145)
                        if o["force"] < 0.25:
                            action[1] = 0.25 * (pt[1] - o["tcp"][1])
                        retry -= 1
            if drive.phase == 3:
                count += 1
                if count > 5:
                    action = np.zeros(3)
            self.o = self.advance(bound(np.asarray(action), 0.008))
            if count == 18:
                return

    def execute(self, o, advance):
        self.o, self.advance = o, advance
        pose = o["poses"]

        def cost(seq):
            return sum(
                np.linalg.norm(np.subtract(pose[a]["pos"], pose[b]["pos"]))
                + 0.8 * abs(np.dot(pose[a]["axis"], pose[b]["axis"]))
                for a, b in zip(seq, (*seq[1:], "target"))
            )

        # A geometric prior alone is ambiguous on mirror-symmetric layouts.
        keys = sorted(set(pose) - {"target"})
        path = min(permutations(keys, len(keys) - 1), key=cost)
        for k in [*path, "target"]:
            self.push(k)
