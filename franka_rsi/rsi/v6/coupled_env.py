"""One Panda, two passive joints, a rigid rotary stop and a single 200 Hz clock.

The ordered public goals each have an 8 s slot. Switching packets uses only the
clock. The gate never consults the judge: it is part of the rotating lever and
can only move with it. blocked_test omits the first goal on the identical plant.
Neither captive part can fall off its joint; drops are structurally inapplicable.
"""

import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import lever_env as panda
from .channels import Channels
from .slider_env import xyz

TURN, PUSH = "orient_and_release", "translate_and_release"
INTERVAL = panda.PHYSICS_HZ // panda.POLICY_HZ
ANGLE = math.radians(5)


def make_layout(config_seed, layout_seed):
    # Separate streams even from atomic fixtures that use the same integer.
    c = np.random.default_rng([config_seed, 3])
    location = np.random.default_rng([layout_seed, 3])
    d = int(location.choice([-1, 1]))
    return dict(
        pivot=[location.uniform(0.36, 0.40), location.uniform(-0.03, 0.03), 0.17],
        length=c.uniform(0.105, 0.145),
        damping=c.uniform(0.045, 0.115),
        friction=c.uniform(0.007, 0.022),
        noise=c.uniform(0.0001, 0.00065),
        delay=int(c.integers(3)),
        slide_delay=int(c.integers(2, 5)),
        sensor_seed=int(location.integers(2**32)),
        start=-d * math.radians(location.uniform(45, 60)),
        direction=d,
        goal=d * math.radians(location.uniform(45, 60)),
        rail_x=c.uniform(0.193, 0.2),
        slide_half=0.120,
        slide_start=d * 0.085,
        slide_goal=-d * location.uniform(0.065, 0.078),
        slide_friction=c.uniform(0.16, 0.48),
        slide_damping=c.uniform(1.8, 3.5),
    )


def _center(layout):
    return np.array(layout["pivot"]) + [layout["rail_x"], 0, 0]


def _gate(lever, layout):
    # A light sector cam under the lever, keyed to its spindle. Its outer rim
    # blocks the carriage over the first 60 degrees. Axial pushing at the start
    # loads the cam radially, with no opening torque.
    d = layout["direction"]

    def rim(angle):
        theta = d * math.radians(angle) - layout["start"]
        return [0.191 * math.cos(theta), 0.191 * math.sin(theta), -0.085]

    points = [rim(i) for i in range(30, 91, 6)]
    for i, (a, b) in enumerate(
        [
            ([0, 0, -0.023], [0, 0, -0.085]),
            ([0, 0, -0.085], points[0]),
            ([0, 0, -0.085], points[-1]),
            *zip(points, points[1:]),
        ]
    ):
        ET.SubElement(
            lever,
            "geom",
            name=f"cam{i}",
            type="capsule",
            size=".008",
            fromto=xyz([*a, *b]),
            mass=".00065",
            rgba=".95 .59 .18 1",
        )


def _carriage(world, layout, visual):
    d, x, half = layout["direction"], layout["rail_x"], layout["slide_half"]
    c = _center(layout)
    for offset in (-0.017, 0.017):
        a, b = (c + [offset, y, -0.052] for y in (-half, half))
        ET.SubElement(
            world,
            "geom",
            type="capsule",
            fromto=xyz([*a, *b]),
            size=".005",
            rgba=".42 .56 .68 1",
        )
    # Support the guide from the outside so that the lower crossbar can
    # travel underneath it and engage the stop on the opposite side.
    for y in (-half, half):
        inner, outer = (c + [x_offset, y, -0.052] for x_offset in (-0.017, 0.017))
        foot = [outer[0], outer[1], 0.005]
        for start, end in ((inner, outer), (outer, foot)):
            ET.SubElement(
                world,
                "geom",
                type="capsule",
                fromto=xyz([*start, *end]),
                size=".005",
                rgba=".32 .46 .56 1",
            )
    slide = ET.SubElement(world, "body", name="slide", pos=xyz(c))
    ET.SubElement(
        slide,
        "joint",
        name="travel",
        type="slide",
        axis="0 1 0",
        range=xyz([-half, half]),
        frictionloss=str(layout["slide_friction"]),
        damping=str(layout["slide_damping"]),
    )
    ET.SubElement(
        slide,
        "geom",
        name="handle",
        type="sphere",
        size=".020",
        mass=".070",
        rgba=".13 .66 .93 1",
    )
    # Rigid undercarriage. At start the crossbar sits at |y| = .216 relative
    # to the pivot. The 8 mm radii leave 9 mm of real free travel to the cam.
    points = [
        [0, 0, 0],
        [0, 0, -0.085],
        [0, d * 0.131, -0.085],
        [-x, d * 0.131, -0.085],
    ]
    for i, (a, b) in enumerate(zip(points, points[1:])):
        ET.SubElement(
            slide,
            "geom",
            name=f"bar{i}",
            type="capsule",
            fromto=xyz([*a, *b]),
            size=".008",
            mass=".010",
            rgba=".19 .54 .76 1",
        )
    if visual:
        for err in (-0.005, 0, 0.005):
            ET.SubElement(
                world,
                "site",
                type="sphere",
                size=".0025",
                pos=xyz(c + [0, layout["slide_goal"] + err, -0.035]),
                rgba=".13 1 .55 1",
            )


def model_for(layout, *, visual=False):
    d = layout["direction"]
    if not (
        d in (-1, 1)
        and ANGLE < -d * layout["start"] < 2.1
        and ANGLE < d * layout["goal"] < 2.1 - ANGLE
        and layout["slide_start"] == 0.085 * d
        and max(0.085, abs(layout["slide_goal"])) < layout["slide_half"] - 0.005
        and -d * layout["slide_goal"] > 0.005
    ):
        raise ValueError("invalid coupled start or interior goal")
    xml = panda.scene_xml(
        layout["pivot"],
        layout["length"],
        layout["damping"],
        layout["friction"],
        layout["goal"] if visual else None,
    )
    world = xml.find("worldbody")
    _gate(world.find("body[@name='lever']"), layout)
    _carriage(world, layout, visual)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def _initial_state(model, layout, site):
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
        layout["slide_start"],
    ]
    target = panda._initial_tcp(layout)
    for _ in range(40):
        mj.mj_forward(model, data)
        dq = panda._ik_delta(model, data, site, target - data.site_xpos[site])
        if np.linalg.norm(dq) < 1e-7:
            return data
        data.qpos[:7] += np.clip(dq, -0.15, 0.15)
    raise ValueError("Infeasible arm reset")


def _contacts(model, data, fingers, lever, slide, wrench):
    # Store every active pair by role, retaining zero-force touching contacts.
    groups = {}
    for i in range(data.ncon):
        c = data.contact[i]
        if c.efc_address < 0:
            continue
        mj.mj_contactForce(model, data, i, wrench)
        a, b = model.geom_bodyid[c.geom]
        if {a, b} == {lever, slide}:
            cam, bar = c.geom if a == lever else c.geom[::-1]
            stop = (
                model.geom(cam).name.startswith("cam")
                and model.geom(bar).name == "bar2"
            )
            key = "stop" if stop else "forbidden"
        elif a in fingers or b in fingers:
            other = b if a in fingers else a
            if other in fingers:
                key = "pads"
            else:
                key = {lever: "lever", slide: "slide"}.get(other, "forbidden")
        else:
            key = "forbidden"
        groups[key] = groups.get(key, 0.0) + math.hypot(*wrench[:3])
    return groups


def _observe(layout, data, site, steps, frames, rng, pushing):
    # Sample both devices on the same timeline, so even delayed data at the
    # phase transition has an actual timestamp and a pre-transition source.
    markers = np.array(
        [
            layout["pivot"],
            data.geom("knob").xpos,
            _center(layout) + [0, layout["slide_goal"], 0],
            data.geom("handle").xpos,
        ]
    )
    markers += rng.normal(0, layout["noise"], markers.shape)
    now = steps / panda.PHYSICS_HZ
    frames.append((now, markers.tolist()))
    stamp, points = frames[
        max(0, len(frames) - 1 - layout["slide_delay" if pushing else "delay"])
    ]
    p, t = points[2:] if pushing else points[:2]
    return dict(
        pivot=p,
        tip=t,
        tcp=data.site_xpos[site].tolist(),
        gripper=float(sum(data.qpos[7:9])),
        time=now,
        stamp=stamp,
        direction=-layout["direction"] if pushing else layout["direction"],
        frame="world-point" if pushing else "world",
        goal=0.0 if pushing else layout["goal"],
    )


def _fault(model, data, site, groups, force, pushing):
    if force > panda.FORCE_LIMIT_N:
        return "force_limit"
    if "forbidden" in groups or ("lever" if pushing else "slide") in groups:
        return "forbidden_collision"
    if data.warning.number.any():
        return "nonfinite"
    mj.mj_kinematics(model, data)
    hand = model.site_bodyid[site]
    actual = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ model.site_pos[site]
    if (
        not panda._bounded(actual)
        or (data.qpos[:7] < model.jnt_range[:7, 0]).any()
        or (data.qpos[:7] > model.jnt_range[:7, 1]).any()
        or (np.abs(data.qpos[-2:]) >= model.jnt_range[-2:, 1]).any()
    ):
        return "bounds"


def run(layout, store, *, blocked_test=False):
    """Execute retrieved policies. No pose, time, force or model writes after reset."""
    model = model_for(layout)
    site = model.site("tcp").id
    data = _initial_state(model, layout, site)
    fingers = {model.body(k).id for k in ("left_finger", "right_finger")}
    contact_args = (
        fingers,
        model.body("lever").id,
        model.body("slide").id,
        np.empty(6),
    )
    rng = np.random.default_rng(layout["sensor_seed"])
    frames, trace, routes = [], [], []
    steps, peak = 0, 0.0
    stable_a = stable_b = 0
    touched_a = touched_b = jammed = passed_a = passed_b = False
    reason = None
    goals = (PUSH,) if blocked_test else (TURN, PUSH)
    for goal in goals:
        pushing = goal == PUSH
        policy = None
        for _ in range(panda.MAX_STEPS // INTERVAL):
            mj.mj_forward(model, data)
            obs = _observe(layout, data, site, steps, frames, rng, pushing)
            e = dict(
                obs=obs,
                sim_time=float(data.time),
                qpos=data.qpos.tolist(),
                peak_n=0.0,
                forces_n=[],
                contacts_n=[],
                hinge_rad=[],
                slide_m=[],
                stable_steps=[],
            )
            trace.append(e)
            if policy is None:
                version, ranking = store.retrieve(
                    goal, Channels.standard().observation(obs)
                )
                routes.append(
                    dict(goal=goal, version=version, ranking=ranking, obs=obs)
                )
                if version is None:
                    e["refused"] = True
                    reason = "capability_gap"
                    break
                policy = store.execute(version)
            try:
                command = policy(Channels.standard().observation(obs))
                action = np.asarray(command, dtype=float)
                if action.shape != (3,) or not np.isfinite(action).all():
                    raise ValueError("invalid command")
            except (ValueError, TypeError, OverflowError):
                reason = "invalid_action"
                break
            e["action"] = action.tolist()
            if np.linalg.norm(action) > panda.MAX_DELTA + 1e-12 or not panda._bounded(
                data.site_xpos[site] + action
            ):
                reason = "bounds"
                break
            dq = panda._ik_delta(model, data, site, action)
            data.ctrl[:7] = (
                data.qpos[:7] + dq + data.qfrc_bias[:7] / model.actuator_gainprm[:7, 0]
            )
            data.ctrl[7] = 0.0005 / 0.04 * 255
            for _ in range(INTERVAL):
                mj.mj_step(model, data)
                steps += 1
                groups = _contacts(model, data, *contact_args)
                force = math.fsum(groups.values())
                valid = (
                    math.isfinite(force)
                    and np.isfinite(data.qpos).all()
                    and np.isfinite(data.qvel).all()
                )
                e["contacts_n"].append(groups if valid else None)
                e["forces_n"].append(force if valid else None)
                e["hinge_rad"].append(
                    [float(data.qpos[-2]), float(data.qvel[-2])] if valid else None
                )
                e["slide_m"].append(
                    [float(data.qpos[-1]), float(data.qvel[-1])] if valid else None
                )
                if valid:
                    e["peak_n"] = max(e["peak_n"], force)
                    peak = max(peak, force)
                    jammed |= groups.get("stop", 0) > 0
                    reason = _fault(model, data, site, groups, force, pushing)
                else:
                    reason = "nonfinite"
                if reason is None:
                    touched_a |= groups.get("lever", 0) > 0
                    touched_b |= groups.get("slide", 0) > 0
                    good_a = (
                        touched_a
                        and "lever" not in groups
                        and abs(data.qpos[-2] - layout["goal"]) <= ANGLE
                        and abs(data.qvel[-2]) <= ANGLE
                    )
                    good_b = (
                        touched_b
                        and "slide" not in groups
                        and abs(data.qpos[-1] - layout["slide_goal"]) <= 0.005
                        and abs(data.qvel[-1]) <= 0.005
                    )
                    stable_a = stable_a + 1 if good_a else 0
                    stable_b = stable_b + 1 if good_b else 0
                    if pushing and stable_b >= panda.STABLE_STEPS:
                        passed_b = True
                        reason = (
                            "success"
                            if passed_a and stable_a >= panda.STABLE_STEPS
                            else "lever_not_held"
                        )
                e["stable_steps"].append([stable_a, stable_b])
                if reason:
                    break
            e["end_time"] = float(data.time)
            e["end_qpos"] = [float(q) if math.isfinite(q) else None for q in data.qpos]
            e["fault"] = (
                reason
                if reason
                in {"nonfinite", "bounds", "forbidden_collision", "force_limit"}
                else None
            )
            if reason:
                break
        if not pushing:
            passed_a = not reason and stable_a >= panda.STABLE_STEPS
        if reason:
            break
    return dict(
        safe_success=reason == "success",
        reason=reason or "timeout",
        peak_n=peak,
        steps=steps,
        teacher_steps=0,
        lever_success=passed_a,
        slide_success=passed_b,
        jammed=jammed,
        dropped=False,
        drop_applicable=False,
        blocked_test=blocked_test,
        retrieval=routes,
        trace=trace,
        final_qpos=[float(q) if math.isfinite(q) else None for q in data.qpos],
    )


def render_frames(layout, trace, final_qpos):
    model = model_for(layout, visual=True)
    data, camera = mj.MjData(model), mj.MjvCamera()
    camera.lookat[:] = np.array(layout["pivot"]) + [0.060, 0, 0.01]
    camera.azimuth = layout["direction"] * 135.0
    camera.elevation, camera.distance = -32.0, 0.70
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    with mj.Renderer(model, height=480, width=720) as renderer:
        for qpos in [e["qpos"] for e in trace] + [final_qpos]:
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=options)
            yield renderer.render()
