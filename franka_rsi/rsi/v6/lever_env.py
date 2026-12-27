"""Host-only Panda/lever simulation. All distances in m, angles in rad.

The TCP is halfway between the two Panda fingertip pads. A command is a
bounded delta from its *measured* position, held by the joint servos for
50 ms. Only reset runs kinematic positioning. Contacts are the sum of
3-vector force norms over all active contacts (including forbidden pairs
and normal finger closure) at each 5 ms solve. No clipping or cancellation.
The sensor model is structured markers, not an RGB-D perception pipeline.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

PANDA = (
    Path(__file__).resolve().parents[3]
    / "third_party/mujoco_menagerie/franka_emika_panda"
)
PHYSICS_HZ, POLICY_HZ = 200, 20
MAX_STEPS, STABLE_STEPS = 1600, 60
FORCE_LIMIT_N, MAX_DELTA, STANDOFF = 15.0, 0.008, 0.055
WORKSPACE = np.array([[0.18, -0.38, 0.125], [0.68, 0.38, 0.45]])
DOWN = np.diag([1.0, -1.0, -1.0])


def make_layout(config_seed: int, layout_seed: int) -> dict:
    """Independent mechanical configuration, scene randomization and sensor stream."""
    c = np.random.default_rng(config_seed)
    l = np.random.default_rng(layout_seed)
    direction = int(l.choice([-1, 1]))
    start = -direction * math.radians(l.uniform(45, 60))
    return dict(
        length=c.uniform(0.105, 0.145),
        damping=c.uniform(0.045, 0.115),
        friction=c.uniform(0.007, 0.022),
        noise=c.uniform(0.0001, 0.0008),
        delay=int(c.integers(3)),
        sensor_seed=int(l.integers(2**32)),
        pivot=[l.uniform(0.36, 0.42), l.uniform(-0.055, 0.055), 0.17],
        start=start,
        direction=direction,
        goal=direction * math.radians(l.uniform(45, 60)),
    )


def _initial_tcp(layout):
    theta, radius = layout["start"], layout["length"]
    return np.array(layout["pivot"]) + [
        radius * math.cos(theta),
        radius * math.sin(theta),
        STANDOFF,
    ]


def _replay_scene(xml, world, pivot, length, goal):
    """Visual overlays are sites, with no mass and no collision geometry."""
    visual = ET.SubElement(xml, "visual")
    ET.SubElement(visual, "global", offwidth="720", offheight="480")
    ET.SubElement(visual, "map", znear=".14")
    ET.SubElement(
        xml.find("asset"),
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".13 .23 .34",
        rgb2=".41 .48 .55",
        width="256",
        height="256",
    )
    ET.SubElement(visual, "headlight", ambient=".45 .45 .45", diffuse=".55 .55 .55")
    ET.SubElement(
        world,
        "light",
        pos=".22 -.25 .95",
        dir=".3 .2 -1",
        directional="true",
        diffuse=".52 .52 .52",
    )
    x, y, z = pivot
    # Ticks show the target and both +/-5 degree tolerance boundaries.
    for offset in (-5, 0, 5):
        a = goal + math.radians(offset)
        px, py = x + length * math.cos(a), y + length * math.sin(a)
        ET.SubElement(
            world,
            "site",
            type="cylinder",
            pos=f"{px} {py} {z - 0.04}",
            rgba=".20 1 .55 1",
            size=".005 .002" if not offset else ".002 .002",
        )
    ET.SubElement(
        world,
        "site",
        type="capsule",
        size=".0018",
        rgba=".20 1 .55 1",
        fromto=f"{x} {y} {z - 0.04} {x + length * math.cos(goal)} {y + length * math.sin(goal)} {z - 0.04}",
    )


def scene_xml(pivot, length, damping, friction, visual_goal):
    xml = ET.parse(PANDA / "panda.xml").getroot()
    xml.find("compiler").set("meshdir", str(PANDA / "assets"))
    xml.find("option").set("timestep", str(1 / PHYSICS_HZ))
    xml.remove(xml.find("keyframe"))
    world = xml.find("worldbody")
    if visual_goal is not None:
        _replay_scene(xml, world, pivot, length, visual_goal)
    else:
        # Keep every collision mesh, inertia and actuator from the Menagerie model.
        for body in world.iter("body"):
            for geom in body.findall("geom[@class='visual']"):
                body.remove(geom)
        used = {g.get("mesh") for g in world.iter("geom")}
        asset = xml.find("asset")
        for mesh in asset.findall("mesh"):
            if mesh.get("name", Path(mesh.get("file")).stem) not in used:
                asset.remove(mesh)
    hand = world.find(".//body[@name='hand']")
    ET.SubElement(
        hand, "site", name="tcp", pos="0 0 .1029", size=".002", rgba="0 0 0 0"
    )
    x, y, z = pivot
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        pos=".50 0 -.013",
        size=".32 .40 .013",
        rgba=".30 .34 .38 1",
    )
    post = ET.SubElement(world, "body", name="mount")
    ET.SubElement(
        post,
        "geom",
        name="post",
        type="cylinder",
        size=".016 .085",
        pos=f"{x} {y} .085",
        rgba=".7 .7 .7 1",
    )
    lever = ET.SubElement(world, "body", name="lever", pos=f"{x} {y} {z}")
    ET.SubElement(
        lever,
        "joint",
        name="hinge",
        type="hinge",
        axis="0 0 1",
        range="-2.1 2.1",
        damping=str(damping),
        frictionloss=str(friction),
    )
    ET.SubElement(
        lever,
        "geom",
        name="shaft",
        type="capsule",
        fromto=f"0 0 -.023 {length} 0 -.023",
        size=".006",
        mass=".065",
        rgba=".98 .65 .10 1",
    )
    ET.SubElement(
        lever,
        "geom",
        name="stem",
        type="capsule",
        fromto=f"{length} 0 -.023 {length} 0 0",
        size=".005",
        mass=".012",
        rgba=".98 .65 .10 1",
    )
    ET.SubElement(
        lever,
        "geom",
        name="knob",
        type="sphere",
        pos=f"{length} 0 0",
        size=".013",
        mass=".042",
        rgba=".92 .25 .11 1",
    )
    # Bearing inside the post. The mount still collides with the arm.
    ET.SubElement(xml.find("contact"), "exclude", body1="mount", body2="lever")
    return xml


@lru_cache(maxsize=24)
def _build(pivot, length, damping, friction, visual_goal):
    xml = scene_xml(pivot, length, damping, friction, visual_goal)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def model_for(layout, *, visual=False):
    """Read-only model for simulation or replay with trace qpos."""
    return _build(
        tuple(layout["pivot"]),
        layout["length"],
        layout["damping"],
        layout["friction"],
        layout["goal"] if visual else None,
    )


def render_frames(layout, trace, final_qpos):
    """Replay 20 Hz audit samples plus terminal pose, without simulation or policy calls."""
    model = model_for(layout, visual=True)
    data, camera = mj.MjData(model), mj.MjvCamera()
    camera.lookat[:] = np.asarray(layout["pivot"]) + [0.055, 0.0, 0.035]
    camera.azimuth, camera.elevation, camera.distance = 0.0, -28.0, 0.57
    options = mj.MjvOption()
    options.geomgroup[3] = 0  # Hide Panda collision meshes in visual replay only.
    with mj.Renderer(model, height=480, width=720) as renderer:
        for qpos in [row["qpos"] for row in trace] + [final_qpos]:
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=options)
            yield renderer.render()


def _ik_delta(model, data, site, delta):
    jac = np.empty((6, model.nv))
    mj.mj_jacSite(model, data, jac[:3], jac[3:], site)
    jac = jac[:, :7]
    rotation = DOWN @ data.site_xmat[site].reshape(3, 3).T
    err = 0.5 * (rotation - rotation.T)
    task = np.r_[delta, err[2, 1], err[0, 2], err[1, 0]]
    return jac.T @ np.linalg.solve(jac @ jac.T + 0.0001 * np.eye(6), task)


def _reset(model, layout, site, target=None):
    if target is None:
        target = _initial_tcp(layout)
    data = mj.MjData(model)
    data.qpos[:] = [
        0,
        -0.45,
        0,
        -2.25,
        0,
        1.8,
        math.pi / 4,
        0.0005,
        0.0005,
        layout["start"],
    ]
    for _ in range(40):
        mj.mj_forward(model, data)
        dq = _ik_delta(model, data, site, target - data.site_xpos[site])
        if np.linalg.norm(dq) < 1e-7:
            return data
        data.qpos[:7] += np.clip(dq, -0.15, 0.15)
    raise ValueError("Infeasible arm reset")


def _contacts(model, data, fingers, lever, wrench):
    force, tip_force, touching, forbidden = 0.0, 0.0, False, False
    for index in range(data.ncon):
        c = data.contact[index]
        if c.efc_address < 0:
            continue
        mj.mj_contactForce(model, data, index, wrench)
        magnitude = math.hypot(*wrench[:3])
        force += magnitude
        a, b = model.geom_bodyid[c.geom]
        if (a in fingers and b == lever) or (b in fingers and a == lever):
            touching = True
            tip_force += magnitude
        elif not (a in fingers and b in fingers):  # opposing pads close normally
            forbidden = True
    return force, tip_force, touching, forbidden


def _bounded(v):
    return bool(np.all((WORKSPACE[0] <= v) & (v <= WORKSPACE[1])))


def run(layout: dict, policy=None, *, teacher=False, dagger=False) -> dict:
    return integrate(layout, policy, teacher=teacher, dagger=dagger, linear=False)


def integrate(layout, policy, *, teacher, dagger, linear):
    """Run one host-authorized episode. The policy is a trusted interpreter
    of declarative student data. Audit traces never flow back to this callback.
    """
    if (
        type(teacher) is not bool
        or type(dagger) is not bool
        or (teacher and dagger)
        or (policy is None) != teacher
    ):
        raise ValueError("Choose student, teacher or student with labels")
    goal = layout["goal"]
    if not linear and not (
        layout["direction"] in (-1, 1)
        and abs(goal) < 2.1 - math.radians(5)
        and (goal - layout["start"]) * layout["direction"] > math.radians(5)
    ):
        raise ValueError(
            "Expected a distinct interior target in the indicated direction"
        )
    if linear:
        from . import slider_env

        model = slider_env.model_for(layout)
        reference = slider_env.point(layout, goal)
        start = slider_env.point(layout, layout["start"]) + [0, 0, STANDOFF]
        limit, tolerance, signal = layout["half"], 0.005, "slide_m"
        if teacher or dagger:
            tutor = slider_env.Reference()
    else:
        model = model_for(layout)
        reference = layout["pivot"]
        start = None
        limit, tolerance, signal = 2.1, math.radians(5), "hinge_rad"
        if teacher or dagger:
            from .teacher import Reference

            tutor = Reference()
    site, lever = model.site("tcp").id, model.body("slide" if linear else "lever").id
    hand = model.site_bodyid[site]
    fingers = {model.body(name).id for name in ("left_finger", "right_finger")}
    data = _reset(model, layout, site, start)
    noise = np.random.default_rng(layout["sensor_seed"])
    frames, trace = [], []
    wrench = np.empty(6)
    peak, steps, stable, first_contact = 0.0, 0, 0, None
    touching, reason = False, "timeout"
    while steps < MAX_STEPS:
        mj.mj_forward(model, data)
        tip = data.geom("knob").xpos
        tcp = data.site_xpos[site]
        now = steps / PHYSICS_HZ
        markers = np.array([reference, tip]) + noise.normal(0, layout["noise"], (2, 3))
        if "marker_bias" in layout:
            markers += layout.get("marker_bias", [0, 0, 0])
        frames.append((now, markers.tolist()))
        stamp, (p, t) = frames[max(0, len(frames) - layout["delay"] - 1)]
        obs = dict(
            pivot=p,
            tip=t,
            tcp=tcp.tolist(),
            gripper=float(data.qpos[7:9].sum()),
            direction=layout["direction"],
            goal=0.0 if linear else goal,
            frame="world-point" if linear else "world",
            time=now,
            stamp=stamp,
        )
        entry = dict(
            obs=obs,
            qpos=data.qpos.tolist(),
            peak_n=0.0,
            forces_n=[],
            contact_steps=[],
            effective_steps=[],
        )
        entry[signal] = []
        trace.append(entry)
        if teacher or dagger:
            label = tutor.action(layout, tcp, tip, data.qpos[-1], data.qvel[-1])
            entry["label"] = label.tolist()
        command = (
            label if teacher else policy(json.loads(json.dumps(obs, allow_nan=False)))
        )
        try:
            action = np.asarray(command, dtype=float)
        except (ValueError, OverflowError, TypeError):
            reason = "invalid_action"
            break
        if action.shape != (3,) or not np.isfinite(action).all():
            reason = "invalid_action"
            break
        entry["action"] = action.tolist()
        if np.linalg.norm(action) > MAX_DELTA + 1e-12 or not _bounded(tcp + action):
            reason = "bounds"
            break
        dq = _ik_delta(model, data, site, action)
        data.ctrl[:7] = (
            data.qpos[:7] + dq + data.qfrc_bias[:7] / model.actuator_gainprm[:7, 0]
        )
        data.ctrl[7] = 0.0005 / 0.04 * 255
        for _ in range(PHYSICS_HZ // POLICY_HZ):
            mj.mj_step(model, data)
            steps += 1
            force, tip_force, touching, forbidden = _contacts(
                model, data, fingers, lever, wrench
            )
            # Per-step force comes from this solve. Angle and rate are its
            # integrated state. An invalid sample cannot poison the JSON audit.
            entry["forces_n"].append(force if math.isfinite(force) else None)
            valid = (
                math.isfinite(force)
                and np.isfinite(data.qpos).all()
                and np.isfinite(data.qvel).all()
            )
            entry[signal].append(
                [float(data.qpos[-1]), float(data.qvel[-1])] if valid else None
            )
            if not valid:
                reason = "nonfinite"
                break
            entry["peak_n"] = max(entry["peak_n"], force)
            peak = max(peak, force)
            if touching:
                entry["contact_steps"].append(steps)
            if tip_force > 0:
                entry["effective_steps"].append(steps)
            if tip_force > 0 and first_contact is None:
                first_contact = steps
            if force > FORCE_LIMIT_N:
                reason = "force_limit"
                break
            if forbidden:
                reason = "forbidden_collision"
                break
            if data.warning.number.any():
                reason = "nonfinite"
                break
            # mj_step leaves derived poses one step behind integrated qpos.
            mj.mj_kinematics(model, data)
            actual_tcp = (
                data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ model.site_pos[site]
            )
            if (
                not _bounded(actual_tcp)
                or abs(data.qpos[-1]) >= limit
                or (data.qpos[:7] < model.jnt_range[:7, 0]).any()
                or (data.qpos[:7] > model.jnt_range[:7, 1]).any()
            ):
                reason = "bounds"
                break
            good = (
                first_contact
                and not touching
                and abs(data.qpos[-1] - goal) <= tolerance
                and abs(data.qvel[-1]) <= tolerance
            )
            stable = stable + 1 if good else 0
            if stable >= STABLE_STEPS:
                reason = "success"
                break
        if reason != "timeout":
            break

    finite = lambda value: float(value) if math.isfinite(value) else None
    result = dict(
        safe_success=reason == "success",
        reason=reason,
        peak_n=peak,
        steps=steps,
        teacher_steps=steps if teacher or dagger else 0,
        contact=first_contact is not None,
        first_contact=first_contact,
        angle_deg=finite(math.degrees(data.qpos[-1])),
        velocity_deg_s=finite(math.degrees(data.qvel[-1])),
        error_deg=finite(math.degrees(abs(goal - data.qpos[-1]))),
        detached=not touching,
        stable_steps=stable,
        final_qpos=[finite(q) for q in data.qpos],
        trace=trace,
    )
    if linear:
        for k in ("angle_deg", "velocity_deg_s", "error_deg"):
            result.pop(k)
        result.update(
            position_m=finite(data.qpos[-1]),
            velocity_m_s=finite(data.qvel[-1]),
            error_m=finite(abs(goal - data.qpos[-1])),
        )
    return result
