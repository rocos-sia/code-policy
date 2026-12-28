"""Two series spring catches on an eccentric, side-loaded rail.

A one-way catch compresses under forward motion. A short recoil drops its
pawl; opening depends on displacement history alone. All motion is produced
by the MuJoCo integrator, never by editing coordinates, contacts or velocity.
"""

import numpy as np


def configure(c, seed):
    v = c["vault"]
    rng = np.random.default_rng(seed + 3815)
    v["catches"] = [rng.uniform(0.033, 0.035), rng.uniform(0.054, 0.056)]
    v["lobes"] = [p + 0.009 for p in v["catches"]]
    v["rate"] = rng.uniform(2850, 3150)
    v["unseat"] = rng.uniform(0.00042, 0.00055)
    return c


class TwinCatch:
    def __init__(self, v):
        self.v = v
        self.high = [0.0, 0.0]
        self.open = [False, False]

    def load(self, q, speed):
        for i, face in enumerate(self.v["catches"]):
            if self.open[i]:
                continue
            depth = q - face
            self.high[i] = max(self.high[i], depth)
            if self.high[i] >= 0.001 and self.high[i] - depth >= self.v["unseat"]:
                self.open[i] = True
                continue
            if depth <= 0:
                return 0.0
            return -self.v["rate"] * depth - 22 * speed
        return 0.0
