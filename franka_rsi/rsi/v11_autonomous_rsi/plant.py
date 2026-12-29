"""Private fixtures and stepwise judges. Only numeric telemetry crosses to the toolbox."""

from functools import lru_cache
import json
import math
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from ..v7 import physics
from ..v6 import lever_env as panda
from ..v10_ruabench.vault import VaultPolicy, METHODS, env
from ..v10_ruabench import ABLATION


def stress(i):
    c = env.scene(111000 + i, "drift", True)
    a, b = c["bolts"]
    c["pos"][b][0] = c["pos"][a][0] + [0.071, 0.075, 0.078, 0.081][i % 4]
    c["pos"][b][1] = c["pos"][a][1] + 0.022 * c["axes"][a][1]
    return c


class Adapter(VaultPolicy):
    """Expose the same local translation parameter at every transit of a skill."""

    def __init__(self, p):
        super().__init__(METHODS[2], 0)
        self.program = p
        self.index = 0

    def attempt(self, k, **kw):
        if not kw.get("initial") and kw.get("weights") is None:
            self.index += 1
        return super().attempt(k, **kw)

    def local(self, k):
        o = super().local(k)
        if self.transit and self.index == self.program["stage"]:
            delta = np.array(self.program["offset"]) * 0.001
            o["tip"] = o["tip"] + delta
            o["pivot"] = o["pivot"] + delta
        return o


def assembly(c, p, limit, rep=0, ablate=False, probe=False):
    c = dict(c, sensor_seed=c["sensor_seed"] + rep * 100000)
    a = VaultPolicy(ABLATION, 0) if ablate else Adapter(p)
    result, t = env.roll(c, a, min(limit, 660 if probe else env.LIMIT))
    x = t["obs"]
    hist = np.column_stack((x[:, :3], x[:, 7] - x[0, 7], x[:, 3:7]))
    return (
        result,
        t,
        dict(
            samples=hist.tolist(),
            goal=c["goal"][0] - x[0, 7],
            stage=getattr(a, "index", 0),
            retreats=a.descent.retreats,
        ),
    )


def fixture(kind, seed):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    s = int(rng.choice([-1, 1]))
    c = dict(
        start=[u(0.376, 0.411), u(-0.05, 0.05), 0.17],
        distance=u(0.055, 0.079),
        mass=u(0.22, 0.38),
        drag=u(0.19, 0.34),
        damping=u(3.0, 6.0),
        delay=1,
        wave=0.0,
        spring=0.0,
        gates=[],
        seed=seed,
    )
    if kind in ("crowded", "combined", "double"):
        c["gates"].append([-0.052, s * u(0.008, 0.016), u(0.002, 0.009)])
    if kind in ("slot", "combined", "double"):
        c["gates"].append([-0.037, s * u(0.006, 0.015), u(0.002, 0.010)])
        c["gates"].append([-0.037, -s * u(0.033, 0.039), 0.009])
    if kind in ("lag", "combined"):
        c["delay"] = int(rng.integers(4, 9))
    if kind in ("ripple", "double"):
        c["wave"] = u(3.1, 6.7)
    if kind == "recoil":
        c["spring"] = u(38.0, 94.0)
    return c


@lru_cache(12)
def model(serial, visual=False):
    c = json.loads(serial)
    x, y, z = c["start"]
    xml = panda.scene_xml(c["start"], 0.115, 0.065, 0.01, 0.0 if visual else None)
    w = xml.find("worldbody")
    for n in ("mount", "lever"):
        w.remove(w.find(f"body[@name='{n}']"))
    xml.find("contact").remove(xml.find("contact/exclude[@body2='lever']"))
    if visual:
        for site in w.findall("site"):
            w.remove(site)
        xml.find("visual/global").attrib.update(offwidth="960", offheight="600")
    for dx, dy, h in c["gates"]:
        ET.SubElement(
            w,
            "geom",
            type="box",
            solref=".04 1",
            solimp=".6 .82 .002",
            priority="2",
            size=".005 .008 .014",
            pos=physics._xyz([x + dx, y + dy, z + h - 0.014]),
            rgba=".22 .62 .81 1",
        )
    b = ET.SubElement(w, "body", name="plate", pos=physics._xyz(c["start"]))
    ET.SubElement(
        b,
        "joint",
        type="slide",
        axis="1 0 0",
        damping=str(c["damping"]),
        frictionloss=str(c["drag"]),
        solreffriction=".010 1",
        solimpfriction=".985 .995 .0005",
    )
    ET.SubElement(
        b,
        "geom",
        type="box",
        size=".008 .034 .019",
        mass=str(c["mass"]),
        pos="-.012 0 0",
        rgba=".94 .41 .1 1",
    )
    ET.SubElement(
        w,
        "site",
        type="box",
        size=".002 .045 .002",
        pos=physics._xyz([x + c["distance"], y, z - 0.025]),
        rgba=".2 .95 .49 1",
    )
    ET.SubElement(
        w,
        "site",
        type="box",
        size=".06 .006 .004",
        pos=physics._xyz([x + 0.026, y, z - 0.023]),
        rgba=".42 .49 .57 1",
    )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def rail(c, p, limit, rep=0, teacher=False, probe=False):
    from .policy import Stroke

    m = model(json.dumps(c))
    site = m.site("tcp").id
    start = np.array(c["start"])
    d = physics._reset(m, start - [0.049, 0, 0], site)
    rng = np.random.default_rng(c["seed"] + rep * 100000)
    distance = c["distance"] + 0.0006 * rep
    ctrl = Stroke(p, start, distance)
    vec = np.zeros(3)
    f = 0.0
    w = np.empty(6)
    hist = []
    positions = []
    forces = []
    marks = []
    checks = []
    actions = []
    stable = 0
    reason = "timeout"
    steps = min(limit, 1800)
    fingers = {m.body(b).id for b in ("left_finger", "right_finger")}
    for i in range(steps):
        if i % 10 == 0:
            mj.mj_forward(m, d)
            positions.append(d.qpos.copy())
            marks.append(d.qpos[9] + rng.normal(0, 0.00008))
            lag = c["delay"] - 1 + int(c["delay"] > 1 and i > 360)
            measured = marks[max(0, len(marks) - 1 - lag)]
            tcp = d.site_xpos[site].copy()
            hist.append([*tcp, measured, f, *vec])
            a = ctrl.act(tcp, measured, f, d.qpos[9] if teacher else None, probe)
            if a is None:
                reason = "released"
                break
            if not panda._bounded(tcp + a) or np.linalg.norm(a) > 0.008001:
                raise ValueError("command envelope")
            actions.append(a)
            d.ctrl[:7] = (
                d.qpos[:7]
                + panda._ik_delta(m, d, site, a)
                + d.qfrc_bias[:7] / m.actuator_gainprm[:7, 0]
            )
            d.ctrl[7] = 0.0005 / 0.04 * 255
            f = 0.0
            vec = np.zeros(3)
        r = d.qpos[9] / distance
        m.dof_frictionloss[9] = c["drag"] + c["wave"] * sum(
            math.exp(-(((r - u) / 0.088) ** 2)) for u in (0.32, 0.66)
        )
        d.qfrc_applied[9] = -c["spring"] * d.qpos[9] if r < 0.96 else 0.0
        mj.mj_step(m, d)
        total = 0.0
        direction = np.zeros(3)
        forbidden = False
        for k in range(d.ncon):
            ct = d.contact[k]
            if ct.efc_address < 0:
                continue
            mj.mj_contactForce(m, d, k, w)
            total += math.hypot(*w[:3])
            b, h = m.geom_bodyid[ct.geom]
            if b not in fingers and h not in fingers:
                forbidden = True
            direction += (1 if b in fingers else -1) * (w[:3] @ ct.frame.reshape(3, 3))
        if total > f:
            f, vec = total, direction
        forces.append(total)
        err = d.qpos[9] - distance
        checks.append([err, d.qvel[9], total])
        stable = (
            stable + 1
            if total < 0.01 and abs(err) < 0.004 and abs(d.qvel[9]) < 0.005
            else 0
        )
        if d.warning.number.any() or not np.isfinite([total, err]).all():
            raise ArithmeticError
        if total >= 15:
            reason = "force_limit"
        elif (
            forbidden
            or err > 0.014
            or not panda._bounded(d.site_xpos[site])
            or np.any(
                (d.qpos[:7] < m.jnt_range[:7, 0]) | (d.qpos[:7] > m.jnt_range[:7, 1])
            )
        ):
            reason = "bounds"
        elif stable >= 61:
            reason = "success"
        elif probe and (measured > 0.004 or i >= 659):
            reason = "probe"
        else:
            continue
        break
    if reason == "force_limit":
        hist.append([*tcp, measured, f, *vec])
    t = dict(
        qpos=np.array(positions),
        totals=np.array(forces),
        checks=np.array(checks),
        action=np.array(actions),
    )
    return (
        dict(reason=reason, steps=len(forces), peak_n=max(forces), stable_steps=stable),
        t,
        dict(
            samples=np.array(hist).tolist(),
            goal=distance,
            retreats=ctrl.retreats,
            stage=1,
        ),
    )
