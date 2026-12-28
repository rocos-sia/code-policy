"""Twin eccentric cam followers and a floating carriage. SI units throughout."""

import math
import xml.etree.ElementTree as ET
from ..v7.physics import _xyz
from ..v7_2 import cam_detent_env as cam


def build(xml, case):
    cam._build(xml, case)
    world = xml.find("worldbody")
    carriage = world.find("body[@name='latch']")
    ET.SubElement(
        carriage,
        "joint",
        name="float",
        type="slide",
        axis="0 1 0",
        stiffness="2400",
        damping="30",
    )
    # Independent early corrugation. The terminal follower keeps the nonlinear
    # spatial tendon. Both bear on the same moving, laterally compliant shoe.
    x, y, z = case["start"]
    pin = ET.SubElement(
        world,
        "body",
        name="early",
        pos=_xyz(
            [x + 0.008 + case["first"], y + 0.009 + 0.004 - case["lift"], z - 0.034]
        ),
    )
    ET.SubElement(
        pin,
        "joint",
        name="bump",
        type="slide",
        axis="0 1 0",
        stiffness=str(case["spring"]),
        damping="14",
    )
    ET.SubElement(
        pin,
        "geom",
        name="roller",
        type="sphere",
        size=".004",
        mass=".065",
        rgba=".95 .34 .19 1",
    )
    ET.SubElement(
        xml.find("contact"),
        "pair",
        geom1="cam",
        geom2="roller",
        condim="3",
        friction=".18 .18",
        solref=".010 1",
        solimp=".98 .99 .001",
    )
    last = world.find("body[@name='pin']")
    last.find("joint").set("stiffness", str(case["rear"]))
    last.find("joint").set("damping", "19")
    # Side-loaded bushing on an eccentric rail. Dissipation is evaluated in
    # drag() each physics step, separately from the native contact impulses.
    for sign in (-1, 1):
        ET.SubElement(
            world,
            "geom",
            type="box",
            size=_xyz([case["distance"] / 2 + 0.02, 0.002, 0.004]),
            pos=_xyz([x + case["distance"] / 2, y + 0.028 * sign, z - 0.040]),
            rgba=".37 .55 .65 1",
        )


def drag(case, q, v, side):
    """Velocity-dependent drag, largest on the approach flank of either crest."""
    a, b = case["first"], case["distance"] - case["crest"]
    rho = math.exp(-(((q - a + 0.004) / 0.006) ** 2)) + math.exp(
        -(((q - b + 0.006) / 0.007) ** 2)
    )
    # Bearing pressure rises with eccentricity and falls with lateral relief.
    pressure = max(0.05, 1 + side / 0.0015)
    return (
        -rho
        * pressure
        * case["drag"]
        * (0.75 + 1 / (1 + (v / 0.019) ** 2))
        * math.tanh(v / 0.008)
    )


def bearing(case, q, v, side):
    # Narrowed guide before the rear pawl. A side preload on a compliant
    # bushing can be released by roughly 0.15 mm of carriage displacement.
    strain = min(1.0, max(0.0, 1.0 + side / 0.00015))
    zone = math.exp(-(((case["distance"] - q - case["center"]) / 0.006) ** 4))
    return case["friction"] + case["preload"] * zone * strain * (
        0.84 + 0.16 / (1 + (v / 0.026) ** 2)
    )
