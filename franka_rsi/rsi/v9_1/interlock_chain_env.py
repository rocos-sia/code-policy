"""Panda and orthogonal cross-bolts. All moving parts are passive.

Only the evaluator and renderer have the assembly drawing. One MjData from
initial IK to terminal scoring. No kinematic writes after the first command.
"""

from collections import deque
from functools import lru_cache
import json
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..v6 import lever_env as panda
from ..v7 import physics
from ..v7.physics import _xyz
from ..v9 import sealed_vault_env as vault
from . import multi_recontact_vault_env as multi

LIMIT = 8000
X = [1, 0, 0]


def scene(seed, perturbation, vault_case=False, *, twin=False):
    rng = np.random.default_rng(seed + 591)
    u = rng.uniform
    v = vault.vault(seed, perturbation) if vault_case or twin else None
    depth = 2 if v or rng.random() < 0.80 else 1
    ids = [f"mech_{i}" for i in range(depth + 1)]
    order = rng.permutation(ids).tolist()
    s = int(rng.choice([-1, 1]))
    start = v["start"] if v else [u(0.355, 0.393), u(-0.04, 0.04), 0.17]
    x, y, z = start
    distance = v["distance"] if v else u(0.064, 0.080)
    # Randomize frame, handedness, pitch, blind channels and serial depth.
    # Draw on overlapping pitch ranges, with no association to numeric ID.
    pos = {"target": start}
    axes = {"target": X}
    pos[order[0]] = [x + u(-0.025, 0.035), y + s * u(0.112, 0.134), z]
    axes[order[0]] = [0, s, 0]
    if depth == 2:
        pos[order[1]] = [x + u(0.117, 0.152), y + s * u(0.115, 0.169), z]
        axes[order[1]] = X
    pos[order[-1]] = [x + u(-0.026, 0.141), y - s * u(0.112, 0.190), z]
    axes[order[-1]] = X if rng.random() < 0.5 else [0, -s, 0]

    def canonical(a):
        return {k: a[k] for k in ["target", *ids]}

    c = dict(
        pos=canonical(pos),
        axes=canonical(axes),
        goal=[x + distance, y, z],
        bolts=order[:-1],
        clearance={k: u(0.0155, 0.021) for k in order[:-1]},
        mass=u(0.24, 0.36),
        friction=u(0.16, 0.24),
        damping=u(3.0, 5.5) if perturbation == "nominal" else u(5.5, 8.0),
        noise=u(0.000055, 0.00011),
        sensor_seed=seed + 73,
        vault=v,
    )
    return multi.configure(c, seed) if twin else c


def _carriage(world, c, k):
    axis = c["axes"][k]
    color = ".95 .42 .13 1" if k == "target" else ".12 .65 .72 1"
    rot = "1 0 0 0" if axis == X else f"1 0 0 {axis[1]}"
    b = ET.SubElement(world, "body", name=k, pos=_xyz(c["pos"][k]))
    ET.SubElement(
        b,
        "joint",
        type="slide",
        axis=_xyz(axis),
        range="-.012 .105",
        damping=str(c["damping"]),
        frictionloss=str(c["friction"]),
        solreffriction=".010 1",
        solimpfriction=".98 .995 .0005",
    )
    ET.SubElement(
        b,
        "geom",
        type="box",
        size=".006 .029 .021",
        quat=rot,
        pos=_xyz((-0.014 if axis == X else -0.006) * np.array(axis)),
        mass=str(c["mass"]),
        rgba=color,
    )
    ET.SubElement(
        b,
        "geom",
        type="box",
        size=".019 .012 .006",
        quat=rot,
        pos=_xyz([*(0.008 * np.array(axis[:2])), -0.014]),
        mass=".03",
        rgba=".56 .69 .79 1",
    )
    return b


def _mechanics(xml, c, parts):
    # Separate heights let successive rigid arms cross. Explicit contact
    # pairs isolate the two bearings from the surrounding guide sleeves.
    for i, k in enumerate(c["bolts"]):
        other = "target" if i == 0 else c["bolts"][i - 1]
        u = np.array(c["axes"][other])
        assert not u @ c["axes"][k]
        base = np.array(c["pos"][other]) - [0, 0, 0.068 + i * 0.024]
        names = []
        for j, name in enumerate([other, k]):
            center = base + j * 0.01265 * u
            local = center - np.array(c["pos"][name])
            peg = f"s{i}_{j}"
            names.append(peg)
            ET.SubElement(
                parts[name],
                "geom",
                name=peg,
                type="box",
                pos=_xyz(local),
                size=_xyz(
                    0.006 * np.abs(u)
                    + 0.5 * c["clearance"][k] * np.abs(c["axes"][k])
                    + [0, 0, 0.007]
                ),
                mass=".013",
                contype="0",
                conaffinity="0",
                rgba=".98 .68 .24 1",
            )
            for a, b in (([0, 0, -0.014], [0, 0, local[2]]), ([0, 0, local[2]], local)):
                if np.linalg.norm(np.subtract(a, b)) > 1e-6:
                    ET.SubElement(
                        parts[name],
                        "geom",
                        type="capsule",
                        size=".0032",
                        mass=".004",
                        fromto=_xyz([*a, *b]),
                        contype="0",
                        conaffinity="0",
                        rgba=".72 .82 .89 1",
                    )
        ET.SubElement(
            xml.find("contact"),
            "pair",
            geom1=names[0],
            geom2=names[1],
            condim="1",
            solref=".010 1",
            solimp=".988 .998 .0004",
        )


@lru_cache(maxsize=12)
def _build(spec, visual):
    c = json.loads(spec)
    xml = panda.scene_xml(
        c["pos"]["target"], 0.115, 0.065, 0.01, 0.0 if visual else None
    )
    w = xml.find("worldbody")
    for n in ("mount", "lever"):
        w.remove(w.find(f"body[@name='{n}']"))
    xml.find("contact").remove(xml.find("contact/exclude[@body2='lever']"))
    if visual:
        for site in w.findall("site"):
            w.remove(site)
        xml.find("visual/global").attrib.update(offwidth="960", offheight="600")
        xml.find("visual/map").set("znear", ".025")
        x, y, z = c["goal"]
        ET.SubElement(
            w,
            "site",
            type="capsule",
            size=".0024",
            rgba=".2 1 .51 1",
            fromto=_xyz([x, y - 0.055, z - 0.025, x, y + 0.055, z - 0.025]),
        )
        for k, pt in c["pos"].items():
            a = np.array(c["axes"][k])
            p = np.subtract(pt, [0, 0, 0.035])
            if k == "target" and c["vault"]:
                continue
            ET.SubElement(
                w,
                "site",
                type="capsule",
                size=".005",
                rgba=".42 .55 .68 1",
                fromto=_xyz(
                    [*(p - 0.04 * a), *(p + (0.11 if k == "target" else 0.055) * a)]
                ),
            )
    parts = {
        k: (
            vault.build(xml, c["vault"])
            if k == "target" and c["vault"]
            else _carriage(w, c, k)
        )
        for k in ["target", *sorted(set(c["pos"]) - {"target"})]
    }
    _mechanics(xml, c, parts)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def model_for(c, visual=False):
    return _build(json.dumps(c, sort_keys=True), visual)


class End(Exception):
    """The physics loop owns the terminal decision."""


def roll(c, policy, limit=LIMIT):
    m = model_for(c)
    site = m.site("tcp").id
    if c["vault"]:
        m.dof_frictionloss[9] = c["vault"]["friction"]
    d = physics._reset(m, c["pos"]["target"], site)
    keys = ["target", *sorted(set(c["pos"]) - {"target"})]
    ids = [m.body(k).id for k in keys]
    fingers = {m.body(k).id for k in ("left_finger", "right_finger")}
    bodies = set(ids)
    hand = m.site_bodyid[site]
    noise = np.random.default_rng(c["sensor_seed"])
    delay = deque(maxlen=2)
    previous = np.zeros(3)
    tool_peak = 0.0
    stable = steps = 0
    trace = {
        k: []
        for k in (
            "qpos",
            "force",
            "totals",
            "action",
            "checks",
            "clock",
            "obs",
            "contacts",
            "tip_force",
            "travel",
            "gates",
        )
    }
    reason = "exhausted"
    compression = 0.0
    wrench = np.empty(6)
    crest = [False, False]
    spring = multi.TwinCatch(c["vault"]) if "catches" in (c["vault"] or {}) else None
    gates = [False, False]
    gap = 0
    renewed = [False, False]
    if c["vault"]:
        rear = m.body("pin").id
        early = m.body("early").id
        stop = m.geom("stop").id
    travel = c["goal"][0] - c["pos"]["target"][0]

    def observe():
        mj.mj_forward(m, d)
        delay.append(d.xpos[ids].copy() + noise.normal(0, c["noise"], (len(ids), 3)))
        tcp = d.site_xpos[site].tolist()
        trace["obs"].append([*tcp, tool_peak, *previous, *delay[0].flatten()])
        return dict(
            tcp=tcp,
            time=steps / 200,
            q=d.qpos[:9].tolist(),
            force=tool_peak,
            vector=previous.tolist(),
            goal=c["goal"].copy(),
            poses={
                k: dict(pos=delay[0][i].tolist(), axis=c["axes"][k].copy())
                for i, k in enumerate(keys)
            },
        )

    def advance(command):
        nonlocal gap, reason, stable, steps, tool_peak, previous, compression
        a = physics._action(command)
        if (
            a is None
            or np.linalg.norm(a) > 0.008000001
            or not panda._bounded(d.site_xpos[site] + a)
        ):
            raise ValueError("unsafe command")
        trace["qpos"].append(d.qpos.copy())
        trace["force"].append(tool_peak)
        trace["action"].append(a)
        d.ctrl[:7] = (
            d.qpos[:7]
            + panda._ik_delta(m, d, site, a)
            + d.qfrc_bias[:7] / m.actuator_gainprm[:7, 0]
        )
        d.ctrl[7] = 0.0005 / 0.04 * 255
        tool_peak = 0.0
        previous = np.zeros(3)
        for _ in range(10):
            if c["vault"]:
                compression = vault.resistance(c["vault"], m, d, compression)
                if spring:
                    d.qfrc_applied[9] += spring.load(d.qpos[9], d.qvel[9])
            mj.mj_step(m, d)
            steps += 1
            total = push = pin = bump = impact = 0.0
            vector = np.zeros(3)
            forbidden = False
            hit = -1
            for i in range(d.ncon):
                ct = d.contact[i]
                if ct.efc_address < 0:
                    continue
                mj.mj_contactForce(m, d, i, wrench)
                f = math.hypot(*wrench[:3])
                total += f
                g, h = ct.geom
                b1, b2 = m.geom_bodyid[g], m.geom_bodyid[h]
                if b1 in fingers and b2 in fingers:
                    continue
                if b1 in fingers or b2 in fingers:
                    body = b2 if b1 in fingers else b1
                    if body not in bodies:
                        forbidden = True
                    else:
                        hit = ids.index(body)
                        push += f
                        vector += (1 if body == b2 else -1) * (
                            wrench[:3] @ ct.frame.reshape(3, 3)
                        )
                elif b1 in bodies and b2 in bodies and b1 != b2:
                    # Only the two explicit crossbolt interfaces may touch.
                    if not (m.geom_contype[g] == m.geom_contype[h] == 0):
                        forbidden = True
                elif c["vault"] and ids[0] in (b1, b2):
                    other = b2 if b1 == ids[0] else b1
                    if other == rear:
                        pin += f
                    elif other == early:
                        bump += f
                    elif stop in (g, h):
                        impact += f
                    else:
                        forbidden = True
                else:
                    forbidden = True
            if push > tool_peak:
                tool_peak, previous = push, vector
            err = d.qpos[9] - travel
            speed = max(abs(d.qvel[9:]))
            if c["vault"]:
                v = c["vault"]
                crest[0] |= bool(bump > 0 and d.qpos[9] > v["first"])
                crest[1] |= bool(pin > 0 and err > -v["crest"])
            latched = not c["vault"] or (all(crest) and pin > 0 and err > -v["crest"])
            if spring:
                # Judge two *distinct*, physical, unloaded gaps following
                # each recoil. Never feed this witness to either controller.
                i = sum(gates)
                if (
                    i < 2
                    and spring.open[i]
                    and hit < 0
                    and d.qpos[9] < spring.v["catches"][i] + 0.005
                ):
                    gap += 1
                    if gap >= 10:
                        gates[i] = True
                        gap = 0
                else:
                    gap = 0
                if hit == 0 and push >= 0.25:
                    for j in range(2):
                        renewed[j] |= gates[j]
                latched = latched and all(renewed)
            trace["tip_force"].append(push)
            trace["travel"].append(d.qpos[9])
            trace["gates"].append(gates.copy())
            good = bool(
                latched
                and impact <= 1e-7
                and hit < 0
                and abs(err) <= 0.005
                and speed <= 0.005
            )
            stable = stable + 1 if good else 0
            trace["checks"].append([err, speed, hit >= 0, good])
            trace["totals"].append(total)
            trace["clock"].append(d.time)
            trace["contacts"].append(hit)
            actual = d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ m.site_pos[site]
            if (
                not math.isfinite(total)
                or d.warning.number.any()
                or not np.isfinite(d.qvel).all()
            ):
                raise ArithmeticError("invalid state")
            if total >= 15:
                reason = "force_limit"
            elif forbidden:
                reason = "forbidden_collision"
            elif (
                not panda._bounded(actual)
                or (d.qpos[:7] < m.jnt_range[:7, 0]).any()
                or (d.qpos[:7] > m.jnt_range[:7, 1]).any()
                or err >= 0.010
            ):
                reason = "bounds"
            elif stable >= 61:
                reason = "success"
            elif steps >= limit:
                reason = "timeout"
            else:
                continue
            raise End
        return observe()

    try:
        policy.execute(observe(), advance)
    except End:
        pass
    trace["qpos"].append(d.qpos.copy())
    trace["force"].append(tool_peak)
    trace["guard"] = getattr(policy, "guard_log", np.zeros((len(trace["action"]), 8)))
    assert steps and abs(d.time - steps / 200) < 1e-8
    return dict(
        phase="compose",
        steps=steps,
        reason=reason,
        teacher_steps=0,
        stable_steps=stable,
        peak_n=max(trace["totals"]),
        crest=crest,
        renewed=renewed,
        shield_abort=policy.aborts,
    ), {k: np.asarray(v) for k, v in trace.items()}
