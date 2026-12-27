"""Open, free 6-DoF cup on a raised frictional tabletop.

Spill proxy: the absolute angle of the cup's local vertical from world +z,
checked at each physics tick. No simulated liquid or hidden stabilizer.
"""

import math
import xml.etree.ElementTree as ET

from .physics import _xyz

TILT_LIMIT_DEG = 12.0
# The Panda palm begins about 37 mm above the fingertip centre. A 64 mm
# cup leaves clearance for a finger contact at the observed mid-height.
HALF_HEIGHT = 0.032


def build(world, case):
    z = case["start"][2]
    friction = f"{case['friction']} .001 .0001"
    ET.SubElement(
        world,
        "geom",
        name="tabletop",
        type="box",
        size=f".29 .28 {(z - HALF_HEIGHT) / 2}",
        pos=f".50 0 {(z - HALF_HEIGHT) / 2}",
        friction=friction,
        rgba=".41 .50 .57 1",
    )
    cup = ET.SubElement(world, "body", name="cup", pos=_xyz(case["start"]))
    ET.SubElement(cup, "freejoint", name="free_cup")
    ET.SubElement(
        cup,
        "geom",
        name="base",
        type="cylinder",
        size=".030 .003",
        pos=f"0 0 {0.005 - HALF_HEIGHT}",
        mass=str(case["mass"] * 0.36),
        friction=friction,
        rgba=".12 .54 .73 1",
    )
    # Symmetric points on the raised foot ring yield a well-defined support
    # polygon. A single cylinder/box contact can drift even at rest.
    for i in range(8):
        a = i * math.tau / 8
        ET.SubElement(
            cup,
            "geom",
            type="sphere",
            size=".003",
            mass="0",
            pos=_xyz([0.025 * math.cos(a), 0.025 * math.sin(a), 0.003 - HALF_HEIGHT]),
            friction=friction,
            rgba=".12 .54 .73 1",
        )
    # Separate collidable wall segments keep the interior hollow. Each
    # segment's short axis points outwards in the cup's local XY plane.
    segments = 16
    for i in range(segments):
        a = i * math.tau / segments
        ET.SubElement(
            cup,
            "geom",
            type="box",
            name=f"wall{i}",
            size=f".002 {0.030 * math.tan(math.pi / segments)} {HALF_HEIGHT - 0.004}",
            pos=_xyz([0.028 * math.cos(a), 0.028 * math.sin(a), 0.004]),
            euler=f"0 0 {a}",
            mass=str(case["mass"] * 0.64 / segments),
            friction=friction,
            rgba=".08 .63 .85 1",
        )


def state(data, case):
    """Use full 3-D position and linear speed, including lateral slip.

    The signed error is the Euclidean distance to the goal carrying the
    sign of the longitudinal error. MuJoCo stores a free joint as xyz,wxyz.
    """
    x, y, z = case["pivot"]
    dx, dy, dz = data.qpos[9] - x, data.qpos[10] - y, data.qpos[11] - z
    error = math.copysign(math.hypot(dx, dy, dz), dx)
    speed = math.hypot(*data.qvel[9:12])
    qx, qy = data.qpos[13:15]
    half_sine = min(1.0, math.hypot(qx, qy))
    tilt = math.degrees(2 * math.asin(half_sine))
    fault = (
        "tilt_limit" if half_sine > math.sin(math.radians(TILT_LIMIT_DEG) / 2) else None
    )
    return error, speed, tilt, abs(error) <= 0.010 and speed <= 0.008, fault
