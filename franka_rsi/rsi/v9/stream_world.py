"""Trusted Panda host for the four continual fixtures. All lengths are metres.

As in V8.1, only two delayed noisy markers, current TCP, the preceding
50-ms interval's peak tool load and vector, and elapsed time cross the
policy boundary. 'pivot' is the target *point*, including on the arc.
"""

from collections import deque
from functools import lru_cache
from hashlib import sha256
import json
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..v6 import lever_env as panda
from ..v7 import physics
from ..v8_1 import deceptive_barrier_env as rail, world


def scene(seed, perturbation, index, layout):
    """Keep geometry and dynamics fixed within a task, randomize pose and noise."""
    if perturbation not in ("nominal", "drift") or index not in range(4):
        raise ValueError("unknown stream condition")
    drift = perturbation == "drift"
    delay = (1, 3, 3, 5)[index]
    cfg = dict(config=seed, delay=delay, task="A" if not index else "C")
    c = world.scene(cfg, layout)
    if drift:
        c.update(noise=c["noise"] * 1.1, damping=c["damping"] * 1.15)
    if index == 1:
        # A short symmetric arc around the bottom of a vertical-axis hinge.
        # Public endpoints on the same chord as the rails. The pivot mount,
        # centre of rotation and hinge angle are not visible to the student.
        r = np.random.default_rng(seed)
        length = r.uniform(0.125, 0.145)
        half = math.asin(c["distance"] / (2 * length))
        x, y, z = c["start"]
        c.update(
            kind="lever",
            hinge=[x + c["distance"] / 2, y + length * math.cos(half), z],
            length=length,
            damping=r.uniform(0.15, 0.22) * (1.15 if drift else 1),
            friction=r.uniform(0.011, 0.017),
            initial_angle=-math.pi / 2 - half,
            goal_angle=-math.pi / 2 + half,
        )
    if index == 3:
        # Opposite bearing orientation, stronger return spring and dry friction.
        c.update(
            kind="spring_latch",
            friction=c["friction"] * (2.5 if drift else 2.1),
            return_stiffness=16.0 if drift else 14.0,
            rear=c["rear"] * 1.1,
        )
    return c


@lru_cache(maxsize=12)
def _reverse_model(encoded):
    """Mirror the eccentric shoe, both rollers and flexure about the rail."""
    c = json.loads(encoded)
    xml = panda.scene_xml(c["start"], 0.115, 0.065, 0.01, None)
    w = xml.find("worldbody")
    for name in ("mount", "lever"):
        w.remove(w.find(f"body[@name='{name}']"))
    xml.find("contact").remove(xml.find("contact/exclude[@body2='lever']"))
    rail.build(xml, c)
    w.find("body[@name='latch']/joint[@name='travel']").attrib.update(
        stiffness="1.15", solreffriction=".010 1", solimpfriction=".98 .995 .0005"
    )

    def mirror(node, key="pos", origin=0.0):
        points = np.fromstring(node.get(key), sep=" ").reshape(-1, 3)
        points[:, 1] = 2 * origin - points[:, 1]
        node.set(key, physics._xyz(points.ravel()))

    mirror(xml.find("asset/mesh[@name='wedge']"), "vertex")
    for name in ("stem", "cam", "eye"):
        mirror(w.find(f".//*[@name='{name}']"))
    mirror(w.find(".//geom[@name='shaft']"), "fromto")
    for name in ("early", "pin", "left_anchor", "right_anchor"):
        mirror(w.find(f"./*[@name='{name}']"), origin=c["start"][1])
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def _reset(c):
    if c["kind"] == "lever":
        params = dict(c, pivot=c["hinge"], start=c["initial_angle"])
        m = panda.model_for(params)
        return m, panda._reset(m, params, m.site("tcp").id)
    m = (
        _reverse_model(json.dumps(c, sort_keys=True))
        if c["kind"] == "spring_latch"
        else world.model_for(c)
    )
    # The cached MuJoCo model's dynamic friction state must never cross episodes.
    m.dof_frictionloss[9] = c["friction"]
    return m, physics._reset(m, c["start"], m.site("tcp").id)


def roll(c, control, limit=1600):
    """Integrate the full 200 Hz safety and retention judge on a fresh reset."""
    lever = c["kind"] == "lever"
    reverse = c["kind"] == "spring_latch"
    coupled = not lever and c["kind"] != world.TASKS[0]
    m, d = _reset(c)
    site = m.site("tcp").id
    hand = m.site_bodyid[site]
    obj = m.body("lever" if lever else "latch").id
    fingers = {m.body(n).id for n in ("left_finger", "right_finger")}
    rear = m.body("pin").id if coupled else -1
    early = m.body("early").id if coupled else -1
    stop = m.geom("stop").id if not lever else -1
    noise = np.random.default_rng(c["sensor_seed"])
    marks = deque(maxlen=c["delay"] + 1)
    for _ in range(5):
        marks.append(
            np.array([c["pivot"], c["start"]]) + noise.normal(0, c["noise"], (2, 3))
        )
    steps = stable = 0
    peak = last = compression = 0.0
    force = np.zeros(3)
    wrench = np.empty(6)
    actions, packets = [], []
    crossing = [None, None]
    contacted = False
    reason = None
    while steps < limit:
        mj.mj_forward(m, d)
        tcp = d.site_xpos[site]
        position = d.geom("knob").xpos if lever else d.xpos[obj]
        marks.append(
            np.array([c["pivot"], position]) + noise.normal(0, c["noise"], (2, 3))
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
        act = physics._action(control(obs))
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
        last, force = 0.0, np.zeros(3)
        for _ in range(10):
            if coupled:
                compression += 0.12 * (d.qpos[10] - compression)
                q = d.qpos[9]
                drag, pressure = rail.resistance(
                    c, q, d.qvel[9], -compression if reverse else compression
                )
                if reverse:
                    # V8.1 supplies 10 N/m for the part beyond 22 mm.
                    drag -= (c["return_stiffness"] - 10) * max(0, q - 0.022)
                d.qfrc_applied[9] = drag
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
            contacted |= push > 0
            peak = max(peak, total)
            q = d.qpos[9]
            if lever:
                err = (q - c["goal_angle"]) * c["length"]
                speed = abs(d.qvel[9]) * c["length"]
                beyond = abs(q) >= 2.1
            else:
                err = q - c["distance"]
                speed = max(abs(d.qvel[9:]))
                beyond = q <= -0.025 or err >= 0.010
            if coupled and q > c["first"] and bump > 0 and crossing[0] is None:
                crossing[0] = steps
            if coupled and err > -c["crest"] and pin > 0 and crossing[1] is None:
                crossing[1] = steps
            locked = not coupled or (all(crossing) and err > -c["crest"] and pin > 0)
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
                    or beyond
                    or (d.qpos[:7] < m.jnt_range[:7, 0]).any()
                    or (d.qpos[:7] > m.jnt_range[:7, 1]).any()
                ):
                    reason = "bounds"
                elif (
                    contacted
                    and not touch
                    and impact <= 1e-7
                    and locked
                    and abs(err) <= 0.005
                    and speed <= 0.005
                ):
                    stable += 1
                    if stable >= 61:
                        reason = "success"
                else:
                    stable = 0
            if reason:
                break
        if reason:
            break
        if control.finished and steps < limit:
            reason = getattr(control, "termination", None) or "probe_complete"
            break
    obs = np.asarray(packets, dtype="<f8")
    digest = sha256(obs.tobytes() + np.asarray(actions, dtype="<f8").tobytes())
    return dict(
        steps=steps,
        reason=reason or ("support_complete" if limit < 1600 else "timeout"),
        teacher_steps=0,
        peak_n=peak,
        stable_steps=stable,
        error_m=float(err),
        crossing=crossing,
        warnings=control.warnings,
        trace_sha256=digest.hexdigest(),
    ), obs
