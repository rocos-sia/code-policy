"""Panda driving an asymmetric flexible cam in MuJoCo.

A long ramp tensions a transverse leaf spring, approximated by a baseline
spring in parallel with a two-leg elastic tendon. The short, steep return
flank converts that stored energy back into forward motion and then resists
the ram's return spring. The controller sees only the frozen V7 observations.
All forces, including the snap through the crest, come from native elements.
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
from ..v7_1.latch_env import _contacts

PHYSICS_HZ, POLICY_HZ = physics.PHYSICS_HZ, physics.POLICY_HZ
MAX_STEPS, STABLE_STEPS = physics.MAX_STEPS, physics.STABLE_STEPS + 1
FORCE_LIMIT_N, MAX_DELTA = physics.FORCE_LIMIT_N, physics.MAX_DELTA
CREST_BEFORE_GOAL = 0.005
STOP_AFTER_GOAL = 0.003
RAMP_SLOPE = 0.30
REVERSE_SLOPE = 0.90
LIFT = 0.0035
ROLLER_RADIUS = 0.004
FIXTURE_SEED = 7200051


def layout(seed, index, delay, mass, friction, damping, distance):
    """Use the same pose, rail parameters and delayed marker noise as V7."""
    case = physics.layout(
        "slide", seed, index, delay, mass, friction, damping, distance
    )
    # Normal separation from the incoming planar face must exceed the radius.
    run_in = (LIFT + ROLLER_RADIUS * (math.hypot(1, RAMP_SLOPE) - 1)) / RAMP_SLOPE
    if distance <= CREST_BEFORE_GOAL + run_in:
        raise ValueError("Initial cam must clear the follower")
    case["kind"] = "cam_detent"
    return case


def _build(xml, case):
    world, pairs = xml.find("worldbody"), xml.find("contact")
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
    # A triangular prism under the ram. The leading face (positive local X)
    # gives a gradual ascent. The follower rolls over the common ridge onto
    # the steeper face. Its finite radius rounds the contact transition.
    depth = 0.0063
    profile = ((-depth / REVERSE_SLOPE, -depth), (0, 0), (depth / RAMP_SLOPE, -depth))
    vertices = [v for h in (-0.004, 0.004) for a, b in profile for v in (a, b, h)]
    ET.SubElement(xml.find("asset"), "mesh", name="wedge", vertex=xyz(vertices))
    for name, shape, pos, size, fraction, color in (
        ("pad", "box", "-.014 0 0", ".006 .030 .021", 0.55, ".94 .45 .14 1"),
        ("ram", "box", ".014 0 -.013", ".022 .010 .005", 0.30, ".71 .80 .87 1"),
        ("stem", "cylinder", ".012 .005 -.024", ".002 .007", 0.05, ".63 .65 .69 1"),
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
    ET.SubElement(
        plunger,
        "geom",
        name="cam",
        type="mesh",
        mesh="wedge",
        pos=".008 .009 -.034",
        mass=str(0.10 * case["mass"]),
        rgba=".99 .65 .16 1",
    )
    pin_x = goal + 0.008 - CREST_BEFORE_GOAL
    pin_y = y + 0.009 + ROLLER_RADIUS - LIFT
    pin_z = z - 0.034
    pin = ET.SubElement(world, "body", name="pin", pos=xyz([pin_x, pin_y, pin_z]))
    ET.SubElement(
        pin,
        "joint",
        name="deflection",
        type="slide",
        axis="0 1 0",
        stiffness="640",
        damping="12",
    )
    ET.SubElement(
        pin,
        "geom",
        name="follower",
        type="sphere",
        size=str(ROLLER_RADIUS),
        mass=".065",
        rgba=".13 .74 .63 1",
    )
    # With displacement d and half-span a the extension is
    # 2*(sqrt(a*a + d*d) - a). The restoring force grows faster than
    # linearly in both directions without a switched stiffness or callback.
    span, offset = 0.006, 0.012
    ET.SubElement(
        pin,
        "geom",
        name="shaft",
        type="capsule",
        fromto=xyz([0, 0, 0, 0, offset, 0]),
        size=".0015",
        mass=".010",
        rgba=".13 .74 .63 1",
    )
    ET.SubElement(pin, "site", name="eye", pos=xyz([0, offset, 0]), size=".001")
    tendon = ET.SubElement(
        xml.find("tendon"),
        "spatial",
        name="flexure",
        stiffness="1600",
        springlength=str(2 * span),
        width=".0008",
        rgba=".92 .37 .14 1",
    )
    for name, dx in (("left_anchor", -span), ("right_anchor", span)):
        ET.SubElement(
            world,
            "site",
            name=name,
            pos=xyz([pin_x + dx, pin_y + offset, pin_z]),
            size=".0015",
            rgba=".31 .46 .62 1",
        )
    for name in ("left_anchor", "eye", "right_anchor"):
        ET.SubElement(tendon, "site", site=name)
    ET.SubElement(
        pairs,
        "pair",
        geom1="cam",
        geom2="follower",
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
    if case["kind"] != "cam_detent":
        raise ValueError("Expected a cam detent layout")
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
    _build(xml, case)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def model_for(layout, visual=False):
    """Read-only model. The last two coordinates are travel and pin deflection."""
    return _model(json.dumps(layout, sort_keys=True, allow_nan=False), visual)


def run(layout, policy):
    """Run one episode. Pass only copies of V7 public observations to policy."""
    model = model_for(layout)
    site, obj = model.site("tcp").id, model.body("latch").id
    fingers = {model.body(n).id for n in ("left_finger", "right_finger")}
    detent = {model.geom(n).id for n in ("cam", "follower")}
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
    budget = 650 if hasattr(policy, "finished") else MAX_STEPS
    while steps < budget:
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
        if reason == "timeout" and getattr(policy, "finished", False):
            reason = "probe_complete"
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
            # About 30 mm separate the marker and TCP during contact.
            # Withdraw on the loaded ramp or just as the cam snaps through.
            margin = 0.041 if mode == "early" else 0.033
            if tcp[0] >= goal - margin:
                stage = 3
        if stage == 0:
            target = origin + [-0.046, 0.0, panda.STANDOFF]
        elif stage == 1:
            target = origin + [-0.046, 0.0, 0.0]
        elif stage == 2:
            advance = 0.0008 if mode == "slow" else 0.005
            if mode == "success" and tcp[0] > goal - 0.043:
                advance = 0.003
            return [advance, 0.0, 0.0]
        else:
            target = origin + [-0.046, 0.0, 0.0]
        delta = target - tcp
        return delta * (0.007 / max(0.007, np.linalg.norm(delta)))

    return command


def demo(mode):
    """One deterministic fixture, separate from all experimental splits."""
    case = layout(FIXTURE_SEED, FIXTURE_SEED, 3, 0.32, 0.08, 1.8, 0.090)
    return case, run(case, reference(mode))
