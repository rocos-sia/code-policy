"""Host-side Panda experiments, 200 Hz physics and 20 Hz commands.

Only the two noisy point markers are delayed. The policy gets current TCP
proprioception and the previous command interval's maximum finger/object
force. The host independently checks *all* contact pairs at each solve.
Distances are in metres, masses in kg, forces in N and time in seconds.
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

PHYSICS_HZ, POLICY_HZ = panda.PHYSICS_HZ, panda.POLICY_HZ
MAX_STEPS, STABLE_STEPS = panda.MAX_STEPS, panda.STABLE_STEPS
FORCE_LIMIT_N, MAX_DELTA = panda.FORCE_LIMIT_N, panda.MAX_DELTA


def layout(kind, seed, index, delay, mass, friction, damping, distance, *, stick=0.0):
    """Split configuration (sensor noise scale) and layout (pose, noise stream).

    Friction is a Coulomb force on either rail and a dimensionless sliding
    coefficient on the cup. Damping is translational viscous drag (N s/m).
    """
    if kind not in ("slide", "drawer", "cup") or delay not in (1, 3, 5):
        raise ValueError("Unknown task or marker delay")
    if not all(math.isfinite(v) for v in (mass, friction, damping, distance, stick)):
        raise ValueError("Nonfinite mechanical parameter")
    if mass <= 0 or min(friction, damping, stick) < 0 or not 0.01 < distance <= 0.20:
        raise ValueError("Invalid mass, resistance or travel")
    if kind == "cup" and stick:
        raise ValueError("Rail resistance does not apply to a free cup")
    config, pose = np.random.default_rng(seed), np.random.default_rng(index)
    x, y = pose.uniform(0.35, 0.39), pose.uniform(-0.055, 0.055)
    return dict(
        kind=kind,
        seed=int(seed),
        index=int(index),
        delay=int(delay),
        mass=float(mass),
        friction=float(friction),
        damping=float(damping),
        distance=float(distance),
        stick=float(stick),
        start=[x, y, 0.17],
        pivot=[x + distance, y, 0.17],
        sensor_seed=int(pose.integers(2**32)),
        noise=config.uniform(0.0001, 0.0005),
    )


def _xyz(v):
    return " ".join(map(str, v))


def _slide(world, case):
    """The V6 knob and stem, with variable mass on a horizontal rail."""
    x, y, z = case["start"]
    end = case["pivot"][0]
    ET.SubElement(
        world,
        "geom",
        name="guide",
        type="capsule",
        size=".006",
        fromto=_xyz([x - 0.045, y, z - 0.04, end + 0.045, y, z - 0.04]),
        rgba=".45 .60 .74 1",
    )
    body = ET.SubElement(world, "body", name="slide", pos=_xyz(case["start"]))
    ET.SubElement(
        body,
        "joint",
        name="travel",
        type="slide",
        axis="1 0 0",
        range=f"-.045 {case['distance'] + 0.045}",
        frictionloss=str(case["friction"]),
        damping=str(case["damping"]),
    )
    ET.SubElement(
        body,
        "geom",
        name="knob",
        type="sphere",
        size=".020",
        mass=str(0.9 * case["mass"]),
        rgba=".95 .35 .14 1",
    )
    ET.SubElement(
        body,
        "geom",
        name="carriage",
        type="capsule",
        size=".005",
        fromto="0 0 -.008 0 0 -.025",
        mass=str(0.1 * case["mass"]),
        rgba=".94 .56 .19 1",
    )


@lru_cache(maxsize=24)
def _model(serialized, visual):
    case = json.loads(serialized)
    # V6 assembles Menagerie meshes, the TCP, actuators and the workbench.
    xml = panda.scene_xml(case["start"], 0.115, 0.065, 0.01, 0.0 if visual else None)
    world = xml.find("worldbody")
    for body in ("mount", "lever"):
        world.remove(world.find(f"body[@name='{body}']"))
    pairs = xml.find("contact")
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
            fromto=_xyz([x, y - 0.068, z - 0.032, x, y + 0.068, z - 0.032]),
            rgba=".15 1 .55 .85",
        )
    if case["kind"] == "slide":
        _slide(world, case)
    elif case["kind"] == "drawer":
        from . import drawer_env

        drawer_env.build(world, case)
    elif case["kind"] == "cup":
        from . import cup_slide_env

        cup_slide_env.build(world, case)
    else:
        raise ValueError("Unknown task")
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    if case["kind"] == "cup":
        # Translational drag only. A scalar free-joint XML damping value
        # would also brake all three rotational DOFs and suppress tipping.
        model.dof_damping[9:12] = case["damping"]
    return model


def model_for(layout, visual=False):
    """Return a read-only simulation or replay model with identical qpos order."""
    return _model(json.dumps(layout, sort_keys=True, allow_nan=False), visual)


def _reset(model, start, site):
    # Free objects keep their XML-defined qpos0, including the unit quaternion.
    data = mj.MjData(model)
    target = np.array(start) + [0, 0, panda.STANDOFF]
    data.qpos[:9] = [0, -0.45, 0, -2.25, 0, 1.8, math.pi / 4, 0.0005, 0.0005]
    for _ in range(40):
        mj.mj_forward(model, data)
        dq = panda._ik_delta(model, data, site, target - data.site_xpos[site])
        if np.linalg.norm(dq) < 1e-7:
            return data
        data.qpos[:7] += np.clip(dq, -0.15, 0.15)
    raise ValueError("Infeasible arm reset")


def _contacts(model, data, fingers, obj, support, wrench):
    total, tool, touching, forbidden = 0.0, 0.0, False, False
    for i in range(data.ncon):
        c = data.contact[i]
        if c.efc_address < 0:
            continue
        mj.mj_contactForce(model, data, i, wrench)
        force = math.hypot(*wrench[:3])
        total += force
        g, h = c.geom
        a, b = model.geom_bodyid[g], model.geom_bodyid[h]
        if (a in fingers and b == obj) or (b in fingers and a == obj):
            tool += force
            touching = True
        elif (g == support and b == obj) or (h == support and a == obj):
            continue  # Cup/table and drawer/stop still count in total.
        elif not (a in fingers and b in fingers):
            forbidden = True
    return total, tool, touching, forbidden


def _resistance(velocity, mass, stick):
    """Additional velocity-weakening rail friction in N.

    The unobserved low-speed resistance halves at 35 mm/s. Limit its
    impulse to the incoming momentum so this explicit dissipative term
    cannot, by itself, reverse motion or launch an object at rest.
    """
    friction = stick / (1 + (velocity / 0.035) ** 2)
    return -math.copysign(min(friction, mass * abs(velocity) * PHYSICS_HZ), velocity)


def _slide_state(data, case):
    error = data.qpos[9] - case["distance"]
    speed = data.qvel[9]
    bounds = data.qpos[9] <= -0.045 or error >= 0.045
    settled = abs(error) <= 0.005 and abs(speed) <= 0.005
    return error, speed, 0.0, settled, "bounds" if bounds else None


def _judge(model, kind):
    if kind == "drawer":
        from . import drawer_env

        return drawer_env.state, model.geom("stop").id
    if kind == "cup":
        from . import cup_slide_env

        return cup_slide_env.state, model.geom("tabletop").id
    return _slide_state, None


def _action(command):
    try:
        v = np.asarray(command, dtype=float)
    except (ValueError, OverflowError, TypeError):
        return None
    return v if v.shape == (3,) and np.isfinite(v).all() else None


def run(layout, policy):
    """Run a fresh episode. Only a serialized public observation crosses to policy."""
    model = model_for(layout)
    site, obj = model.site("tcp").id, model.body(layout["kind"]).id
    state, support = _judge(model, layout["kind"])
    fingers = {model.body(n).id for n in ("left_finger", "right_finger")}
    hand = model.site_bodyid[site]
    data = _reset(model, layout["start"], site)
    noise = np.random.default_rng(layout["sensor_seed"])
    markers = deque(maxlen=layout["delay"] + 1)
    # Prefill with a stationary history. Duplicating the first noisy frame
    # until the delay line fills would disclose the lag on an idle arm.
    stationary = np.array([layout["pivot"], layout["start"]])
    for _ in range(5):
        markers.append((stationary + noise.normal(0, layout["noise"], (2, 3))).tolist())
    trace, wrench = [], np.empty(6)
    steps = stable = 0
    peak = tilt = previous = 0.0
    first_contact, touching, reason = None, False, "timeout"
    error, speed, *_ = state(data, layout)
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
            contact_steps=[],
            checks=[],
            tilt_deg=0.0,
        )
        trace.append(row)
        action = _action(policy(json.loads(json.dumps(obs, allow_nan=False))))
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
            if layout["stick"]:
                data.qfrc_applied[9] = _resistance(
                    data.qvel[9], layout["mass"], layout["stick"]
                )
            mj.mj_step(model, data)
            steps += 1
            total, tool, touching, forbidden = _contacts(
                model, data, fingers, obj, support, wrench
            )
            row["forces_n"].append(total if math.isfinite(total) else None)
            row["tool_forces_n"].append(tool if math.isfinite(tool) else None)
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
            error, speed, angle, settled, fault = state(data, layout)
            row["checks"].append([float(error), float(speed), float(angle)])
            tilt, row["tilt_deg"] = max(tilt, angle), max(row["tilt_deg"], angle)
            if total > FORCE_LIMIT_N:
                reason = "force_limit"
                break
            if forbidden or data.warning.number.any() or fault:
                reason = "forbidden_collision" if forbidden else fault or "nonfinite"
                break
            # Cartesian limits must use the integrated pose, not the previous solve.
            mj.mj_kinematics(model, data)
            actual = (
                data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ model.site_pos[site]
            )
            if (
                not panda._bounded(actual)
                or (data.qpos[:7] < model.jnt_range[:7, 0]).any()
                or (data.qpos[:7] > model.jnt_range[:7, 1]).any()
            ):
                reason = "bounds"
                break
            good = first_contact is not None and not touching and settled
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
        tilt_deg=tilt,
        contact=first_contact is not None,
        first_contact=first_contact,
        detached=not touching,
        error_m=float(error),
        velocity_m_s=float(speed),
        trace=trace,
        final_qpos=[float(q) if math.isfinite(q) else None for q in data.qpos],
    )
