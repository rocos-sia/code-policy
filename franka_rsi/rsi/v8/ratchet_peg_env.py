"""Independent reference and sealed mechanism. Two spring teeth on an inclined key."""

import xml.etree.ElementTree as ET
from ..v7.physics import _xyz
from ..v7_1 import latch_env


def build(xml, case):
    w, p = xml.find("worldbody"), xml.find("contact")
    latch_env._build(w, p, case)
    peg = w.find("body[@name='latch']")
    ET.SubElement(
        peg,
        "joint",
        name="float",
        type="slide",
        axis="0 1 0",
        stiffness="2550",
        damping="26",
    )
    x, y, z = case["start"]
    # A rounded peg deflects two spring pawls. The first has an oblique
    # translation axis. The second catches the peg against its return spring.
    pin = ET.SubElement(
        w,
        "body",
        name="early",
        pos=_xyz([x + 0.008 + case["first"], y + 0.012 - case["lift"], z - 0.039]),
    )
    ET.SubElement(
        pin,
        "joint",
        name="tooth",
        type="slide",
        axis=".22 1 0",
        stiffness=str(case["spring"]),
        damping="12",
    )
    ET.SubElement(
        pin,
        "geom",
        name="pawl",
        type="sphere",
        size=".006",
        mass=".058",
        rgba=".98 .31 .25 1",
    )
    ET.SubElement(
        p,
        "pair",
        geom1="bead",
        geom2="pawl",
        condim="3",
        friction=".13 .13",
        solref=".010 1",
        solimp=".98 .99 .001",
    )
    last = w.find("body[@name='pin']")
    last.find("joint").attrib.update(
        stiffness=str(case["rear"]), axis="-.13 1 0", damping="15"
    )
    for body in (pin, last):
        ET.SubElement(
            body,
            "geom",
            type="capsule",
            fromto="0 0 0 0 .022 0",
            size=".002",
            mass=".010",
            rgba=".15 .63 .69 1",
        )
    ET.SubElement(
        w,
        "geom",
        type="box",
        pos=_xyz([x + case["distance"] / 2, y + 0.029, z - 0.048]),
        size=_xyz([case["distance"] / 2 + 0.016, 0.005, 0.004]),
        rgba=".17 .34 .41 1",
    )
