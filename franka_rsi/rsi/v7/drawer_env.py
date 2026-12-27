"""Recessed drawer riding on a passive prismatic joint.

The rear of the moving tray meets a fixed cabinet stop at nominal closure.
The emergency joint limit is beyond that contact, so it cannot replace or
hide impact forces in the stop's MuJoCo contact manifold.
"""

import xml.etree.ElementTree as ET

from .physics import _xyz

WOOD = ".69 .40 .22 1"
EDGE = ".91 .60 .28 1"
STEEL = ".30 .39 .47 1"


def build(world, case):
    x, y, z = case["start"]
    goal = case["pivot"][0]
    tray = ET.SubElement(world, "body", name="drawer", pos=_xyz(case["start"]))
    ET.SubElement(
        tray,
        "joint",
        name="travel",
        type="slide",
        axis="1 0 0",
        range=f"-.025 {case['distance'] + 0.010}",
        frictionloss=str(case["friction"]),
        damping=str(case["damping"]),
    )

    def box(parent, name, pos, size, color, fraction=0.0):
        ET.SubElement(
            parent,
            "geom",
            name=name,
            type="box",
            pos=_xyz(pos),
            size=_xyz(size),
            rgba=color,
            mass=str(fraction * case["mass"]),
        )

    # Moving tray. The central panel is inset 10 mm between the side lips.
    box(tray, "panel", (-0.014, 0, -0.016), (0.006, 0.070, 0.044), WOOD, 0.32)
    box(tray, "sill", (-0.025, 0, -0.044), (0.005, 0.036, 0.016), EDGE, 0.04)
    box(tray, "bottom", (0.047, 0, -0.056), (0.055, 0.070, 0.004), WOOD, 0.24)
    box(tray, "back", (0.107, 0, -0.035), (0.005, 0.070, 0.025), WOOD, 0.16)
    length = (0.112 + goal - x) / 2
    for side in (-1, 1):
        box(
            tray,
            f"lip{side}",
            (-0.025, side * 0.053, -0.016),
            (0.005, 0.017, 0.044),
            EDGE,
            0.04,
        )
        box(
            tray,
            f"wall{side}",
            (0.047, side * 0.066, -0.031),
            (0.055, 0.004, 0.021),
            WOOD,
            0.08,
        )
        # The prismatic bearing carries the load. Clearance avoids rubbing
        # against the housing while leaving it collidable with the Panda.
        box(
            world,
            f"rail{side}",
            (x + length, y + side * 0.060, z - 0.066),
            (length, 0.010, 0.004),
            STEEL,
        )
        box(
            world,
            f"cabinet{side}",
            (goal + 0.050, y + side * 0.080, 0.094),
            (0.072, 0.008, 0.094),
            STEEL,
        )
    box(
        world,
        "stop",
        (goal + 0.118, y, z - 0.043),
        (0.006, 0.072, 0.043),
        ".32 .35 .39 1",
    )


def state(data, case):
    """Judge true signed closure error and post-integration rail speed."""
    travel = data.qpos[9]
    error = travel - case["distance"]
    speed = data.qvel[9]
    fault = "bounds" if travel <= -0.025 or error >= 0.010 else None
    return error, speed, 0.0, abs(error) <= 0.005 and abs(speed) <= 0.005, fault
