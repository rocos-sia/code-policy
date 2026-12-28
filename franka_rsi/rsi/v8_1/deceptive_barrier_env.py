"""Floating rail with two passive cam followers. No policy callbacks."""

import math
from ..v8 import nonlinear_slot_env


def build(xml, case):
    nonlinear_slot_env.build(xml, case)
    if case["kind"] == "drawer_v81":
        # Blank track. Identical moving mass and inertia, both rollers out of reach.
        world = xml.find("worldbody")
        for name in ("early", "pin"):
            b = world.find(f"body[@name='{name}']")
            b.set(
                "pos",
                str(case["start"][0] + (0.24 if name == "pin" else 0.18))
                + " "
                + " ".join(b.get("pos").split()[1:]),
            )
        for site in ("left_anchor", "right_anchor"):
            b = world.find(f"site[@name='{site}']")
            coords = list(map(float, b.get("pos").split()))
            coords[0] += 0.24 - (case["distance"] + 0.008 - 0.005)
            b.set("pos", " ".join(map(str, coords)))


def resistance(c, q, v, side):
    """Smooth compact eccentric constrictions. Exactly zero excess before entry."""
    friction = c["friction"]
    if c["kind"] == "drawer_v81" or q <= 0.022:
        return 0.0, friction
    strain = min(1.0, max(0.0, 1.0 + side / 0.000175))
    # Speed dependent frictionloss solved natively, plus axial viscous drag.
    outer = 0.0
    for pos in c["lobes"]:
        t = (q - pos) / 0.009
        if abs(t) < 1:
            outer += (1 - t * t) ** 2
    lo = 0.84 + 0.16 / (1 + (v / 0.026) ** 2)
    drag = -10 * (q - 0.022) - c["drag"] * outer * math.tanh(v / 0.012)
    return drag, friction + c["preload"] * strain * outer * lo
