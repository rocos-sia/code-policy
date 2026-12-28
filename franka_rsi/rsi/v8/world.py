"""Trusted simulation loop. The controller receives copied instrument packets only."""

from collections import deque
from functools import lru_cache
import json
import math
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from ..v6 import lever_env as panda
from ..v7 import physics
from ..v7_1 import latch_env
from . import nonlinear_slot_env, ratchet_peg_env

TASKS = ("drawer_v8", "latch_v8", "nonlinear_slot", "ratchet_peg")


def scene(cfg, j):
    k = cfg["task"]
    seed = cfg["config"]
    rng = np.random.default_rng(seed)
    rand = rng.uniform
    d = rand(0.086, 0.098)
    if k == TASKS[0]:
        args = rand(0.22, 0.48), rand(0.24, 0.75), rand(2.3, 7.0)
    else:
        args = rand(0.26, 0.39), rand(0.055, 0.11), rand(1.5, 2.2)
    c = physics.layout(
        "drawer" if k == TASKS[0] else "slide",
        seed,
        seed * 100 + j,
        cfg["delay"],
        *args,
        d,
    )
    if k == TASKS[1]:
        c.update(kind="latch", crest=0.007)
    if k in TASKS[2:]:
        c.update(
            kind=k,
            crest=0.005 if k == TASKS[2] else 0.007,
            first=rand(0.014, 0.019),
            lift=rand(0.0032, 0.0039),
            spring=rand(1150.0, 1650.0),
            rear=rand(1850.0, 2500.0),
            drag=rand(1.6, 2.5),
            preload=rand(18.0, 23.0),
            center=rand(0.024, 0.028) if k == TASKS[2] else rand(0.028, 0.032),
        )
    return c


@lru_cache(maxsize=24)
def _model(s, visual):
    c = json.loads(s)
    xml = panda.scene_xml(c["start"], 0.115, 0.065, 0.01, 0.0 if visual else None)
    w = xml.find("worldbody")
    for n in ("mount", "lever"):
        w.remove(w.find(f"body[@name='{n}']"))
    xml.find("contact").remove(xml.find("contact/exclude[@body2='lever']"))
    if visual:
        for site in w.findall("site"):
            w.remove(site)
        xml.find("visual/global").attrib.update(offwidth="960", offheight="600")
        xml.find("visual/map").set("znear", ".025")
        x, y, z = c["pivot"]
        ET.SubElement(
            w,
            "site",
            type="capsule",
            fromto=physics._xyz([x, y - 0.065, z - 0.045, x, y + 0.065, z - 0.045]),
            size=".0015",
            rgba=".15 1 .55 .85",
        )
    (nonlinear_slot_env if c["kind"] == TASKS[2] else ratchet_peg_env).build(xml, c)
    w.find("body[@name='latch']/joint[@name='travel']").attrib.update(
        solreffriction=".010 1", solimpfriction=".98 .995 .0005"
    )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def model_for(c, visual=False):
    if c["kind"] == "drawer":
        return physics.model_for(c, visual)
    if c["kind"] == "latch":
        return latch_env.model_for(c, visual)
    if c["kind"] not in TASKS[2:]:
        raise ValueError("fixture")
    return _model(json.dumps(c, sort_keys=True), visual)


def roll(c, control, *, limit=1600, training=False, teacher=None, execute=False):
    m = model_for(c)
    site = m.site("tcp").id
    drawer = c["kind"] == "drawer"
    coupled = c["kind"] in TASKS[2:]
    obj = m.body("drawer" if drawer else "latch").id
    fingers = {m.body(name).id for name in ("left_finger", "right_finger")}
    rear = -1 if drawer else m.body("pin").id
    early = m.body("early").id if coupled else -1
    stop = m.geom("stop").id
    if coupled:
        m.dof_frictionloss[9] = c["friction"]
    compression = 0.0
    d = physics._reset(m, c["start"], site)
    noise = np.random.default_rng(c["sensor_seed"])
    marks = deque(maxlen=c["delay"] + 1)
    for _ in range(5):
        marks.append(
            np.array([c["pivot"], c["start"]]) + noise.normal(0, c["noise"], (2, 3))
        )
    steps = stable = 0
    peak = last = 0.0
    force = np.zeros(3)
    wrench = np.empty(6)
    actions = []
    states = []
    packets = []
    checks = []
    forces = []
    tool = []
    crossing = [None, None]
    reason = None
    hand = m.site_bodyid[site]
    while steps < limit:
        mj.mj_forward(m, d)
        tcp = d.site_xpos[site]
        marks.append(
            np.array([c["pivot"], d.xpos[obj]]) + noise.normal(0, c["noise"], (2, 3))
        )
        pivot, tip = marks[0]
        obs = dict(
            tcp=tcp.tolist(),
            tip=tip.tolist(),
            pivot=pivot.tolist(),
            force=last,
            vector=force.tolist(),
            time=steps / 200,
        )
        packets.append([*tcp, *tip, *pivot, last, *force])
        states.append(d.qpos.copy())
        act = control(obs)
        if training and teacher is not None and not execute and last >= 8.5:
            # Voluntary end of the supervision window at a 20 Hz boundary.
            packets.pop()
            states.pop()
            reason = "support_complete"
            break
        if teacher is not None:
            target = teacher(c, d, control)
            if execute:
                act = target
        act = physics._action(act)
        if (
            act is None
            or np.linalg.norm(act) > 0.008000001
            or not panda._bounded(tcp + act)
        ):
            raise ValueError("invalid controller command")
        actions.append(act)
        d.ctrl[:7] = (
            d.qpos[:7]
            + panda._ik_delta(m, d, site, act)
            + d.qfrc_bias[:7] / m.actuator_gainprm[:7, 0]
        )
        d.ctrl[7] = 0.0005 / 0.04 * 255
        last = 0.0
        force = np.zeros(3)
        for _ in range(10):
            if coupled:
                d.qfrc_applied[9] = nonlinear_slot_env.drag(
                    c, d.qpos[9], d.qvel[9], d.qpos[10]
                )
                compression += 0.12 * (d.qpos[10] - compression)
                m.dof_frictionloss[9] = nonlinear_slot_env.bearing(
                    c, d.qpos[9], d.qvel[9], compression
                )
            mj.mj_step(m, d)
            steps += 1
            total = push = pin = bump = impact = 0.0
            vector = np.zeros(3)
            forbidden = touch = False
            for i in range(d.ncon):
                contact = d.contact[i]
                if contact.efc_address < 0:
                    continue
                mj.mj_contactForce(m, d, i, wrench)
                f = math.hypot(*wrench[:3])
                total += f
                g, h = contact.geom
                a, b = m.geom_bodyid[g], m.geom_bodyid[h]
                if a in fingers and b in fingers:
                    continue
                if a != obj and b != obj:
                    forbidden = True
                    continue
                other = a if b == obj else b
                if other in fingers:
                    push += f
                    touch = True
                    vector += (1 if b == obj else -1) * (
                        wrench[:3] @ contact.frame.reshape(3, 3)
                    )
                elif other == rear:
                    pin += f
                elif other == early:
                    bump += f
                elif g == stop or h == stop:
                    impact += f
                else:
                    forbidden = True
            if push > last:
                last, force = push, vector
            peak = max(peak, total)
            forces.append(total)
            tool.append([push, *vector])
            q, v = d.qpos[9], d.qvel[9]
            err = q - c["distance"]
            speed = max(abs(d.qvel[9:]))
            if coupled and q > c["first"] and bump > 0 and crossing[0] is None:
                crossing[0] = steps
            if not drawer and err > -c["crest"] and pin > 0 and crossing[1] is None:
                crossing[1] = steps
            locked = drawer or (
                crossing[1] is not None
                and err > -c["crest"]
                and pin > 0
                and (not coupled or crossing[0] is not None)
            )
            checks.append([q, v, speed, impact, pin, bump, touch, locked])
            if total > 15:
                reason = "force_limit"
            elif forbidden:
                reason = "forbidden_collision"
            elif (
                not math.isfinite(total)
                or d.warning.number.any()
                or not np.isfinite(d.qvel).all()
                or not np.isfinite(d.qpos).all()
            ):
                raise ArithmeticError("invalid physics state")
            else:
                mj.mj_kinematics(m, d)
                actual = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ m.site_pos[site]
                if (
                    not panda._bounded(actual)
                    or (d.qpos[:7] < m.jnt_range[:7, 0]).any()
                    or (d.qpos[:7] > m.jnt_range[:7, 1]).any()
                    or q <= -0.025
                    or err >= 0.010
                ):
                    reason = "bounds"
                good = (
                    not touch
                    and impact == 0
                    and locked
                    and abs(err) <= 0.005
                    and speed <= 0.005
                )
                stable = stable + 1 if good else 0
                if stable >= 61:
                    reason = "success"
            if reason:
                break
        if reason:
            break
        if getattr(control, "finished", False):
            reason = "probe_complete"
            break
    states.append(d.qpos.copy())
    return dict(
        steps=steps,
        reason=reason
        or ("support_complete" if training and limit < 1600 else "timeout"),
        peak_n=peak,
        stable_steps=stable,
        error_m=float(err),
        crossing=crossing,
        teacher_steps=steps if teacher else 0,
    ), dict(
        qpos=states,
        obs=packets,
        action=actions,
        checks=checks,
        forces=forces,
        tool=tool,
    )
