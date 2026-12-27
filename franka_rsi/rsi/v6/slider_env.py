"""Passive one-axis slide. The public point target is a second structured marker."""

import math
from functools import lru_cache
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import lever_env as panda
from .runtime import bounded

GOAL = "translate_and_release"


def make_layout(config_seed, layout_seed):
    c, l = np.random.default_rng(config_seed), np.random.default_rng(layout_seed)
    yaw = c.uniform(-math.pi / 2, math.pi / 2)
    half = c.uniform(0.115, 0.133)
    d = int(l.choice([-1, 1]))
    return dict(
        axis=[math.cos(yaw), math.sin(yaw), 0.0],
        half=half,
        friction=c.uniform(0.16, 0.48),
        damping=c.uniform(1.8, 3.5),
        noise=c.uniform(0.0001, 0.00065),
        delay=int(c.integers(2, 5)),
        sensor_seed=int(l.integers(2**32)),
        pivot=[l.uniform(0.423, 0.464), l.uniform(-0.055, 0.055), 0.17],
        start=-d * l.uniform(0.67, 0.78) * half,
        goal=d * l.uniform(0.54, 0.69) * half,
        direction=d,
    )


def point(layout, q):
    return np.array(layout["pivot"]) + np.array(layout["axis"]) * q


def xyz(a):
    return " ".join(map(str, a))


@lru_cache(maxsize=32)
def _model(center, axis, half, damping, friction, visual):
    xml = panda.scene_xml(center, 0.115, 0.065, 0.01, None)
    world = xml.find("worldbody")
    for key in ("mount", "lever"):
        world.remove(world.find(f"body[@name='{key}']"))
    contacts = xml.find("contact")
    contacts.remove(contacts.find("exclude[@body2='lever']"))
    a = np.array(axis) * half
    c = np.array(center) - [0, 0, 0.038]
    ET.SubElement(
        world,
        "geom",
        name="guide",
        type="capsule",
        fromto=xyz([*(c - a), *(c + a)]),
        size=".006",
        rgba=".45 .60 .74 1",
    )
    for side in (-1, 1):
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=xyz(c + side * a),
            size=".006 .006 .012",
            rgba=".18 .28 .32 1",
        )
    slide = ET.SubElement(world, "body", name="slide", pos=xyz(center))
    ET.SubElement(
        slide,
        "joint",
        name="travel",
        type="slide",
        axis=xyz(axis),
        range=xyz([-half, half]),
        frictionloss=str(friction),
        damping=str(damping),
    )
    ET.SubElement(
        slide,
        "geom",
        name="knob",
        type="sphere",
        size=".020",
        mass=".09",
        rgba=".95 .35 .14 1",
    )
    ET.SubElement(
        slide,
        "geom",
        name="carriage",
        type="capsule",
        size=".005",
        mass=".01",
        fromto="0 0 -.008 0 0 -.025",
        rgba=".94 .56 .19 1",
    )
    if visual is not None:
        v = ET.SubElement(xml, "visual")
        ET.SubElement(v, "global", offwidth="720", offheight="480")
        ET.SubElement(v, "headlight", ambient=".6 .6 .6")
        for err in [-0.005, 0, 0.005]:
            ET.SubElement(
                world,
                "site",
                type="sphere",
                pos=xyz(c + np.array(axis) * (visual + err) + [0, 0, 0.011]),
                rgba=".1 1 .64 1",
                size=".003",
            )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def model_for(layout, *, visual=False):
    return _model(
        tuple(layout["pivot"]),
        tuple(layout["axis"]),
        layout["half"],
        layout["damping"],
        layout["friction"],
        layout["goal"] if visual else None,
    )


class Reference:
    """Privileged feedback used only for a feasibility check or training labels."""

    def __init__(self):
        self.phase = 0

    def action(self, layout, tcp, tip, q, v):
        u = np.array(layout["axis"]) * layout["direction"]
        near = tip - u * 0.046
        if (
            self.phase == 2
            and (layout["goal"] - q - 0.045 * v) * layout["direction"] <= 0.001
        ):
            self.phase = 3
        target = [near + [0, 0, 0.055], near, tip - u * 0.016, near][self.phase]
        if self.phase < 2 and np.linalg.norm(target - tcp) < 0.003:
            self.phase += 1
        return np.asarray(bounded(target - tcp, 0.005 if self.phase == 2 else 0.008))


def run(layout, policy=None, *, teacher=False, dagger=False):
    if (
        not math.isclose(math.hypot(*layout["axis"]), 1.0)
        or layout["axis"][2] != 0
        or max(abs(layout["start"]), abs(layout["goal"])) >= layout["half"] - 0.005
        or layout["direction"] not in (-1, 1)
        or (layout["goal"] - layout["start"]) * layout["direction"] <= 0.005
    ):
        raise ValueError("invalid track or non-interior travel")
    return panda.integrate(layout, policy, teacher=teacher, dagger=dagger, linear=True)


def render_frames(layout, trace, final_qpos):
    model = model_for(layout, visual=True)
    data, camera = mj.MjData(model), mj.MjvCamera()
    camera.lookat[:] = np.array(layout["pivot"]) + [0, 0, 0.028]
    camera.azimuth, camera.elevation, camera.distance = 35.0, -32.0, 0.54
    with mj.Renderer(model, height=480, width=720) as renderer:
        for pose in [e["qpos"] for e in trace] + [final_qpos]:
            data.qpos[:] = pose
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            yield renderer.render()
