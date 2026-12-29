"""Force-driven conveyor, Cartesian parallel jaws and translation-guided parcels."""

import numpy as np
from .clock import Mailbox
import mujoco as mj
from . import METHODS

AXES = ("1 0 0", "0 1 0", "0 0 1")
BUDGET = 1600
BIN = np.array([0.015, -0.133])
SPEED = 0.008


def build(c):
    jaws = ""
    for sign, name in [(-1, "left"), (1, "right")]:
        jaws += f'''<body name="{name}" gravcomp="1"><joint name="jaw{int(sign > 0)}" type="slide" axis="{sign} 0 0"/>
        <geom name="{name}" type="box" size=".004 .015 .017" mass=".03" friction="1.8 .001 .001" rgba=".10 .24 .38 1"/></body>'''
    parcels = ""
    joints = "".join(f'<joint type="slide" axis="{a}"/>' for a in AXES)
    for j, x in enumerate(c["x"]):
        color = ".98 .49 .10" if not j else ".23 .61 .98"
        parcels += f'''<body name="p{j}" pos="{x} {c["y"]} .019">{joints}
        <geom name="p{j}" type="box" size=".016 .016 .019" mass=".042" rgba="{color} 1"/>
        <site type="box" size=".007 .005 .0003" pos="0 0 .019" rgba="1 1 .92 1"/></body>'''
    xyz = "".join(f'<position joint="{k}" kp="500" kv="18"/>' for k in "xyz")
    model = mj.MjModel.from_xml_string(f"""<mujoco>
      <option timestep=".005" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <visual><global offwidth="800" offheight="600"/></visual>
      <default><geom solref=".01 1" solimp=".94 .99 .002"/></default>
      <worldbody><light pos="0 -.3 .7" dir="0 .4 -1"/>
      <geom name="bin" type="box" size=".065 .058 .01" pos=".015 -.133 -.01" rgba=".09 .65 .44 1"/>
      <body name="belt"><joint name="drive" type="slide" axis="1 0 0"/>
      <geom type="box" size=".7 .066 .01" pos="0 .055 -.01" mass="3" rgba=".29 .38 .50 1"/>
      {"".join(f'<site type="box" size=".001 .065 .0001" pos="{k * 0.04} .055 0" rgba=".46 .57 .68 1"/>' for k in range(-15, 10))}</body>
      <body name="tool" gravcomp="1">
      {"".join(f'<joint name="{k}" type="slide" axis="{a}"/>' for k, a in zip("xyz", AXES))}
      <geom type="box" pos="0 0 .051" size=".048 .017 .012" mass=".12" rgba=".88 .91 .97 1"/>
      {jaws}</body>{parcels}</worldbody>
      <actuator>{xyz}<position joint="jaw0" kp="310" kv="4"/><position joint="jaw1" kp="310" kv="4"/>
      <velocity joint="drive" kv="180"/></actuator></mujoco>""")
    return model


def layout(task, i):
    rng = np.random.default_rng(10110000 + i)
    x = rng.uniform(-0.115, -0.076)
    return dict(
        x=[x, x + 0.156 if task == "M2" else x - 0.123],
        y=rng.uniform(0.039, 0.070),
        switch=int(rng.integers(11, 16)) if task == "M2" else None,
        first=i % 2 if task == "M2" else 0,
        speed=0.022 + 0.018 * i / 11 if task == "M1" else 0.0,
        wave=task == "M1" and i % 2 == 1,
    )


def speed(c, t):
    return (
        np.clip(c["speed"] + 0.007 * np.sin(t * 3), 0.022, 0.040)
        if c["wave"]
        else c["speed"]
    )


class Pick:
    """One observation per tick. Timed async mailbox is serviced in simulation ticks."""

    def __init__(self, method, delay):
        self.sync = method == METHODS[0]
        self.evolved = method in METHODS[2:]
        self.online = method != METHODS[3]
        self.mail = Mailbox(method, delay)
        self.phase = self.calls = self.cancel = 0
        self.order = self.prev = None
        self.cmd = np.array([0.0, -0.02, 0.122, 0.039])
        self.velocity = 0.0

    def step(self, tick, order, xy, tcp):
        if order != self.order and (
            not self.sync
            or self.order is None
            or self.phase >= 7
            or (self.phase == 1 and tick == self.ready)
        ):
            self.calls += int(self.online)
            self.cancel += int(self.order is not None)
            self.phase = 0
            self.order = order
            self.mail.submit(tick, "pick", order)
            self.ready = self.mail.ready
            self.snapshot = xy[order].copy()
            self.prev = None
        target = xy[self.order]
        if self.prev is not None:
            self.velocity = 0.45 * self.velocity + 0.55 * (target[0] - self.prev) / 0.05
        self.prev = target[0]
        goal_plan = self.mail.poll(tick)
        if goal_plan is None:
            # Do not commit a grasp until the order is authorized. Stage above the belt.
            if not self.sync:
                self.cmd[:3] += np.clip(
                    np.array([0.0, target[1], 0.107]) - self.cmd[:3], -SPEED, SPEED
                )
            return self.cmd
        target = xy[goal_plan["target"]]
        if self.phase == 0:
            p = self.snapshot if self.sync else target
            self.pick = p.copy()
            if self.evolved:
                self.pick[0] += self.velocity * 0.22
        if self.evolved and self.phase in (1, 2):
            self.pick = target.copy()
            self.pick[0] += self.velocity * goal_plan["lead_s"]
        z = goal_plan["height"]
        path = [
            [*self.pick, 0.103, goal_plan["gap"]],
            [*self.pick, z, goal_plan["gap"]],
            [*self.pick, z, 0.015],
            [*self.pick, 0.107, 0.015],
            [*BIN, 0.107, 0.015],
            [*BIN, 0.022, 0.015],
            [*BIN, 0.022, 0.039],
            [*BIN, 0.112, 0.039],
        ]
        goal = np.array(path[self.phase])
        self.cmd += np.clip(
            goal - self.cmd, [-SPEED] * 3 + [-0.005], [SPEED] * 3 + [0.005]
        )
        measured = self.cmd[:3] if self.sync else tcp
        if (
            np.max(abs(measured - goal[:3])) < 0.004
            and abs(self.cmd[3] - goal[3]) < 0.0002
        ):
            if self.sync and self.phase == 0:
                self.snapshot = target.copy()
                self.pick = self.snapshot.copy()
                self.calls += 1
                self.mail.submit(tick + 1, "pick", order)
                self.ready = self.mail.ready
            self.phase = min(7, self.phase + 1)
        return self.cmd


class Delivery:
    def __init__(self):
        self.events = [[0, 0]]
        self.stable = 0

    def check(self, step, p, v, other, grips, support, final):
        inside = bool(np.all(abs(p[:2] - BIN) < [0.049, 0.042])) and support
        settled = inside and not grips and np.linalg.norm(v) < 0.01
        retained = (
            abs(other[1] - 0.055) < 0.05
            and abs(other[2] - 0.019) < 0.006
            and abs(other[0]) < 0.55
        )
        self.stable = self.stable + 1 if final and settled and retained else 0
        if not final:
            return False
        score = self.events[-1][1]
        if score == 0 and grips == 2 and p[2] > 0.031:
            score = 35
        elif score == 35 and inside:
            score = 60
        elif score == 60 and settled:
            score = 75
        elif score == 75 and settled and retained:
            score = 90
        elif score == 90 and self.stable >= 61:
            score = 100
        if score != self.events[-1][1]:
            self.events.append([step, score])
        return score == 100


def run(task, i, method, delay, *, demo=False):
    c = layout(task, i)
    if demo:
        c["x"][1] = c["x"][0] - 0.25
    m = build(c)
    d = mj.MjData(m)
    agent = Pick(method, delay)
    d.qpos[1:6] = agent.cmd[[0, 1, 2, 3, 3]]
    d.qvel[0] = c["speed"]
    d.qvel[6::3] = c["speed"]
    mj.mj_forward(m, d)
    judge = Delivery()
    wrench = np.empty(6)
    parcels = [m.geom(f"p{j}").id for j in (0, 1)]
    jaws = {m.geom(j).id for j in ("left", "right")}
    bin_id = m.geom("bin").id
    trace = []
    forces = []
    orders = []
    commands = []
    reason = "timeout"
    for s in range(BUDGET):
        final = c["switch"] is None or s >= 10 * c["switch"]
        order = c["first"] ^ int(c["switch"] is not None and final)
        if s % 10 == 0:
            trace.append(d.qpos.copy())
            orders.append(order)
            cmd = agent.step(s // 10, order, d.xpos[-2:, :2].copy(), d.qpos[1:4])
            d.ctrl[:5] = cmd[[0, 1, 2, 3, 3]]
            commands.append(d.ctrl[:5].copy())
        d.ctrl[5] = speed(c, s / 200)
        mj.mj_step(m, d)
        grip = set()
        support = False
        total = 0.0
        for j in range(d.ncon):
            ct = d.contact[j]
            mj.mj_contactForce(m, d, j, wrench)
            f = float(np.linalg.norm(wrench[:3]))
            total += f
            if f > 0.005 and parcels[order] in ct.geom:
                grip.update(jaws.intersection(ct.geom))
                support |= bin_id in ct.geom
        forces.append(total)
        if total >= 15:
            reason = "force_limit"
            break
        if judge.check(
            s + 1,
            d.xpos[-2 + order],
            d.qvel[6 + 3 * order : 9 + 3 * order],
            d.xpos[-1 - order],
            len(grip),
            support,
            final,
        ):
            reason = "success"
            break
    trace.append(d.qpos.copy())
    return (
        dict(
            seed=10110000 + i,
            events=judge.events,
            steps=s + 1,
            budget=BUDGET,
            peak_n=max(forces),
            reason=reason,
            brain_calls=agent.calls,
            cancel=agent.cancel,
            plans=agent.mail.events,
        ),
        dict(
            qpos=np.array(trace),
            totals=np.array(forces),
            order=np.array(orders),
            action=np.array(commands),
        ),
        c,
    )
