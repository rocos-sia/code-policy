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

from . import deceptive_barrier_env as rail, deceptive_ratchet_env as ratchet

TASKS = ("drawer_v81", "slot_visible_v81", "deceptive_barrier", "deceptive_ratchet")


def scene(cfg, j):
    seed = cfg["config"]
    k = TASKS["ABCD".index(cfg["task"])]
    rand = np.random.default_rng(seed).uniform
    distance = rand(0.0785, 0.0795)
    c = physics.layout(
        "slide",
        seed,
        100 * seed + j,
        cfg["delay"],
        rand(0.28, 0.37),
        rand(0.118, 0.15),
        rand(2.0, 3.0),
        distance,
    )
    tooth = k == TASKS[3]
    first = (
        0.042 if tooth else rand(0.013, 0.016) if k == TASKS[1] else rand(0.049, 0.0515)
    )
    c.update(
        kind=k,
        crest=distance - 0.072 if tooth else 0.005,
        first=first,
        lift=rand(0.0032, 0.00375),
        spring=rand(1050, 1430),
        rear=rand(1700, 2130),
        drag=rand(0.55, 0.95),
        preload=rand(15.6, 18.6),
        lobes=[0.033, 0.060] if tooth else [rand(0.050, 0.054), rand(0.059, 0.061)],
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
    (ratchet if c["kind"] == TASKS[3] else rail).build(xml, c)
    w.find("body[@name='latch']/joint[@name='travel']").attrib.update(
        stiffness="1.15", solreffriction=".010 1", solimpfriction=".98 .995 .0005"
    )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def model_for(c, visual=False):
    return _model(json.dumps(c, sort_keys=True), visual)


def roll(c, control, *, limit=1600, training=False, teacher=None, execute=False):
    m = model_for(c)
    site = m.site("tcp").id
    drawer = c["kind"] == TASKS[0]
    coupled = not drawer
    obj = m.body("latch").id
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
            compression += 0.12 * (d.qpos[10] - compression)
            d.qfrc_applied[9], pressure = rail.resistance(
                c, d.qpos[9], d.qvel[9], compression
            )
            m.dof_frictionloss[9] += 0.085 * (pressure - m.dof_frictionloss[9])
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
            if total >= 15:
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
                    and impact <= 1e-7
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
        if getattr(control, "finished", False) and steps < 1600:
            reason = getattr(control, "termination", "probe_complete")
            break
    states.append(d.qpos.copy())
    return dict(
        abort_requested=bool(getattr(control, "abort_requested", False)),
        warnings=getattr(control, "warnings", 0),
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
