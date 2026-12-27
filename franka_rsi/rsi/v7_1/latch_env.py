"""Host-only Panda push latch with a sliding, spring-loaded ball detent.

The return spring acts along X. A bead under the plunger must ride past
a transverse Y pin. Both springs and the two contact surfaces are native
MuJoCo elements. Crossing the crest never changes a force or a constraint.
All distances are metres. Observation and actuation follow frozen V7.
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
import json
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..v6 import lever_env as panda
from ..v7 import physics

PHYSICS_HZ, POLICY_HZ = physics.PHYSICS_HZ, physics.POLICY_HZ
MAX_STEPS, STABLE_STEPS = physics.MAX_STEPS, physics.STABLE_STEPS + 1
FORCE_LIMIT_N, MAX_DELTA = physics.FORCE_LIMIT_N, physics.MAX_DELTA
CREST_BEFORE_GOAL = 0.007
STOP_AFTER_GOAL = 0.003


def layout(seed, index, delay, mass, friction, damping, distance):
    """Use the same pose, rail parameters and delayed marker noise as V7."""
    case = physics.layout(
        "slide", seed, index, delay, mass, friction, damping, distance
    )
    if distance <= CREST_BEFORE_GOAL + math.sqrt(0.012**2 - 0.0085**2):
        raise ValueError("Initial bead must clear the detent")
    case["kind"] = "latch"
    return case


def _build(world, pairs, case):
    x, y, z = case["start"]
    goal = case["pivot"][0]
    xyz = physics._xyz
    plunger = ET.SubElement(world, "body", name="latch", pos=xyz(case["start"]))
    ET.SubElement(
        plunger,
        "joint",
        name="travel",
        type="slide",
        axis="1 0 0",
        range=f"-.045 {case['distance'] + 0.012}",
        stiffness="7",
        frictionloss=str(case["friction"]),
        damping=str(case["damping"]),
    )
    # Keep the push pad and horizontal ram well above the detent channel.
    for name, shape, pos, size, fraction, color in (
        ("pad", "box", "-.014 0 0", ".006 .030 .021", 0.55, ".94 .45 .14 1"),
        ("ram", "box", ".014 0 -.013", ".022 .010 .005", 0.30, ".71 .80 .87 1"),
        ("stem", "cylinder", ".008 0 -.027", ".002 .009", 0.05, ".63 .65 .69 1"),
        ("bead", "sphere", ".008 0 -.039", ".006", 0.10, ".99 .65 .16 1"),
    ):
        ET.SubElement(
            plunger,
            "geom",
            name=name,
            type=shape,
            pos=pos,
            size=size,
            mass=str(fraction * case["mass"]),
            rgba=color,
        )
    # At alignment the ball moves 3.5 mm out of the bead's path. On the
    # far flank it springs back and resists the plunger's return spring.
    pin_x = goal + 0.008 - CREST_BEFORE_GOAL
    pin = ET.SubElement(
        world, "body", name="pin", pos=xyz([pin_x, y + 0.0085, z - 0.039])
    )
    ET.SubElement(
        pin,
        "joint",
        name="deflection",
        type="slide",
        axis="0 1 0",
        stiffness="1200",
        damping="8",
    )
    ET.SubElement(
        pin,
        "geom",
        name="ball",
        type="sphere",
        size=".006",
        mass=".065",
        rgba=".13 .74 .63 1",
    )
    # A frictionless rolling contact. The detent holds by shape and spring
    # load even if the rail has no dry friction.
    ET.SubElement(
        pairs,
        "pair",
        geom1="ball",
        geom2="bead",
        condim="1",
        solref=".010 1",
        solimp=".98 .99 .001",
    )
    ET.SubElement(
        world,
        "geom",
        name="stop",
        type="box",
        pos=xyz([goal + 0.042 + STOP_AFTER_GOAL, y, z - 0.013]),
        size=".006 .030 .012",
        rgba=".33 .36 .41 1",
    )
    ET.SubElement(
        world,
        "geom",
        name="guide",
        type="box",
        pos=xyz([(x + goal) / 2, y, z - 0.050]),
        size=xyz([(goal - x) / 2 + 0.045, 0.031, 0.004]),
        rgba=".32 .45 .55 1",
    )


@lru_cache(maxsize=12)
def _model(serialized, visual):
    case = json.loads(serialized)
    if case["kind"] != "latch":
        raise ValueError("Expected a latch layout")
    xml = panda.scene_xml(case["start"], 0.115, 0.065, 0.01, 0.0 if visual else None)
    world, pairs = xml.find("worldbody"), xml.find("contact")
    for name in ("mount", "lever"):
        world.remove(world.find(f"body[@name='{name}']"))
    pairs.remove(pairs.find("exclude[@body2='lever']"))
    if visual:
        for site in world.findall("site"):
            world.remove(site)
        xml.find("visual/global").attrib.update(offwidth="960", offheight="600")
        xml.find("visual/map").set("znear", ".025")
        x, y, z = case["pivot"]
        ET.SubElement(
            world,
            "site",
            name="target",
            type="capsule",
            size=".002",
            fromto=physics._xyz([x, y - 0.068, z - 0.046, x, y + 0.068, z - 0.046]),
            rgba=".15 1 .55 .85",
        )
    _build(world, pairs, case)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def model_for(layout, visual=False):
    """Read-only model. The last two coordinates are travel and pin deflection."""
    return _model(json.dumps(layout, sort_keys=True, allow_nan=False), visual)


def _contacts(model, data, fingers, obj, detent, stop, wrench):
    total = tool = pin = impact = 0.0
    touching = forbidden = False
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.efc_address < 0:
            continue
        mj.mj_contactForce(model, data, i, wrench)
        force = math.hypot(*wrench[:3])
        total += force
        g, h = contact.geom
        a, b = model.geom_bodyid[g], model.geom_bodyid[h]
        if (a in fingers and b == obj) or (b in fingers and a == obj):
            tool += force
            touching = True
        elif {g, h} == detent:
            pin += force
        elif {g, h} == stop:
            impact += force
        elif not (a in fingers and b in fingers):
            forbidden = True
    return total, tool, pin, impact, touching, forbidden


def run(layout, policy):
    """Run one episode. Pass only copies of V7 public observations to policy."""
    model = model_for(layout)
    site, obj = model.site("tcp").id, model.body("latch").id
    fingers = {model.body(n).id for n in ("left_finger", "right_finger")}
    detent = {model.geom(n).id for n in ("bead", "ball")}
    stop = {model.geom(n).id for n in ("ram", "stop")}
    hand = model.site_bodyid[site]
    data = physics._reset(model, layout["start"], site)
    noise = np.random.default_rng(layout["sensor_seed"])
    markers = deque(maxlen=layout["delay"] + 1)
    stationary = np.array([layout["pivot"], layout["start"]])
    for _ in range(5):
        markers.append((stationary + noise.normal(0, layout["noise"], (2, 3))).tolist())
    trace, wrench = [], np.empty(6)
    steps = stable = 0
    peak = previous = speed = 0.0
    error = -layout["distance"]
    first_contact = first_crossing = None
    touching = engaged = False
    reason = "timeout"
    while steps < MAX_STEPS:
        mj.mj_forward(model, data)
        tcp = data.site_xpos[site]
        points = np.array([layout["pivot"], data.xpos[obj]])
        markers.append((points + noise.normal(0, layout["noise"], (2, 3))).tolist())
        pivot, tip = markers[0]
        obs = dict(
            tcp=tcp.tolist(),
            tip=tip,
            pivot=pivot,
            frame="world-point",
            direction=1,
            time=steps / PHYSICS_HZ,
            goal=0.0,
            gripper=float(data.qpos[7:9].sum()),
            force=previous,
        )
        row = dict(
            obs=obs,
            qpos=data.qpos.tolist(),
            action=None,
            forces_n=[],
            tool_forces_n=[],
            pin_forces_n=[],
            stop_forces_n=[],
            contact_steps=[],
            checks=[],
            pin_checks=[],
            tilt_deg=0.0,
        )
        trace.append(row)
        action = physics._action(policy(json.loads(json.dumps(obs, allow_nan=False))))
        if action is None:
            reason = "invalid_action"
            break
        row["action"] = action.tolist()
        if np.linalg.norm(action) > MAX_DELTA + 1e-12 or not panda._bounded(
            tcp + action
        ):
            reason = "bounds"
            break
        dq = panda._ik_delta(model, data, site, action)
        data.ctrl[:7] = (
            data.qpos[:7] + dq + data.qfrc_bias[:7] / model.actuator_gainprm[:7, 0]
        )
        data.ctrl[7] = 0.0005 / 0.04 * 255
        previous = 0.0
        for _ in range(PHYSICS_HZ // POLICY_HZ):
            mj.mj_step(model, data)
            steps += 1
            total, tool, pin, impact, touching, forbidden = _contacts(
                model, data, fingers, obj, detent, stop, wrench
            )
            for field, value in (
                ("forces_n", total),
                ("tool_forces_n", tool),
                ("pin_forces_n", pin),
                ("stop_forces_n", impact),
            ):
                row[field].append(value if math.isfinite(value) else None)
            if (
                not math.isfinite(total)
                or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all()
            ):
                reason = "nonfinite"
                break
            previous, peak = max(previous, tool), max(peak, total)
            if touching:
                row["contact_steps"].append(steps)
            if first_contact is None and tool > 0:
                first_contact = steps
            was_before = error <= -CREST_BEFORE_GOAL
            error, speed = float(data.qpos[9] - layout["distance"]), float(data.qvel[9])
            deflection, pin_speed = float(data.qpos[10]), float(data.qvel[10])
            row["checks"].append([error, speed, 0.0])
            row["pin_checks"].append([deflection, pin_speed])
            beyond = error > -CREST_BEFORE_GOAL
            loaded = pin > 0 and deflection > 0
            if was_before and beyond and loaded and first_crossing is None:
                first_crossing = steps
            engaged = beyond and first_crossing is not None and loaded
            if total > FORCE_LIMIT_N:
                reason = "force_limit"
                break
            if forbidden or data.warning.number.any():
                reason = "forbidden_collision" if forbidden else "nonfinite"
                break
            mj.mj_kinematics(model, data)
            actual = (
                data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ model.site_pos[site]
            )
            if (
                not panda._bounded(actual)
                or data.qpos[9] <= -0.045
                or error >= 0.012
                or (data.qpos[:7] < model.jnt_range[:7, 0]).any()
                or (data.qpos[:7] > model.jnt_range[:7, 1]).any()
            ):
                reason = "bounds"
                break
            good = (
                first_contact is not None
                and not touching
                and impact == 0
                and engaged
                and abs(error) <= 0.005
                and max(abs(speed), abs(pin_speed)) <= 0.005
            )
            stable = stable + 1 if good else 0
            if stable >= STABLE_STEPS:
                reason = "success"
                break
        if reason != "timeout":
            break
    return dict(
        safe_success=reason == "success",
        reason=reason,
        steps=steps,
        stable_steps=stable,
        peak_n=peak,
        tilt_deg=0.0,
        contact=first_contact is not None,
        first_contact=first_contact,
        first_crossing=first_crossing,
        mechanics={
            k: [item for frame in trace for item in frame[k]]
            for k in ("pin_checks", "pin_forces_n", "stop_forces_n")
        },
        engaged=engaged,
        detached=not touching,
        error_m=error,
        velocity_m_s=speed,
        trace=trace,
        final_qpos=[float(q) if math.isfinite(q) else None for q in data.qpos],
    )


def reference(mode="success"):
    """Independent replay fixture. Uses only public observations, no labels."""
    if mode not in ("success", "early", "late", "slow"):
        raise ValueError("Unknown fixture mode")
    stage = 0
    origin = None

    def command(obs):
        nonlocal stage, origin
        tcp = np.asarray(obs["tcp"])
        if origin is None:
            origin = tcp - [0.0, 0.0, panda.STANDOFF]
        goal = obs["pivot"][0]
        if stage == 0 and tcp[0] <= origin[0] - 0.043:
            stage = 1
        if stage == 1 and tcp[2] <= origin[2] + 0.002:
            stage = 2
        if stage == 2 and mode != "late":
            margin = 0.054 if mode == "early" else 0.030
            if tcp[0] >= goal - margin:
                stage = 3
        if stage == 0:
            target = origin + [-0.046, 0.0, panda.STANDOFF]
        elif stage == 1:
            target = origin + [-0.046, 0.0, 0.0]
        elif stage == 2:
            advance = 0.0008 if mode == "slow" else 0.005
            return [advance, 0.0, 0.0]
        else:
            target = origin + [-0.046, 0.0, 0.0]
        delta = target - tcp
        return delta * (0.007 / max(0.007, np.linalg.norm(delta)))

    return command


def demo(mode):
    """One deterministic fixture, separate from all experimental splits."""
    case = layout(8931, 8931, 3, 0.32, 0.08, 1.8, 0.090)
    return case, run(case, reference(mode))
