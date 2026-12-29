"""Guided insertion with eccentric drag, lateral impulse and a load-dependent detent."""

import numpy as np
from .clock import Mailbox
import mujoco as mj
from . import METHODS
from .guards import Feed

BUDGET = 1300


def build(c):
    return mj.MjModel.from_xml_string(f'''<mujoco>
    <option timestep=".005" integrator="implicitfast" cone="elliptic"/>
    <worldbody><light pos=".03 -.1 .4"/>
    <body name="stylus"><joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
    <geom type="box" size=".005 .003 .012" mass=".09" friction=".05 .001 .001" rgba=".9 .5 .1 1"/></body>
    <body name="plug"><joint type="slide" axis="1 0 0" damping="{c["drag"]}" frictionloss=".25"/>
    <joint type="slide" axis="0 1 0" damping="3" frictionloss=".12"/>
    <geom type="box" mass=".14" size=".006 .011 .012" friction=".05 .001 .001" rgba=".1 .6 .7 1"/>
    <geom type="box" mass=".03" pos=".017 0 0" size=".011 .004 .005"/></body>
    <geom type="box" size=".012 .004 .01" pos="{c["goal"] + 0.022} .010 0"/>
    <geom type="box" size=".012 .004 .01" pos="{c["goal"] + 0.022} -.010 0"/>
    </worldbody><actuator><position joint="x" kp="2000" kv="25"/><position joint="y" kp="600" kv="14"/></actuator>
    </mujoco>''')


class Press:
    def __init__(self, method, delay):
        self.evolved = method in METHODS[2:]
        self.sync = method == METHODS[0]
        self.mail = Mailbox(method, delay)
        self.online = method != METHODS[3]
        self.feed = Feed()
        self.bias = self.abort = self.residual = self.release = 0
        self.end = None

    def command(self, tick, q, goal, f):
        x, y, plug, lateral = q
        if tick == 0:
            self.mail.submit(0, "insert", goal)
        job = self.mail.poll(tick)
        if job is None:
            return [x if self.sync else min(-0.018, x + 0.002), 0.0]
        goal = job["target"]
        if self.sync:
            return [
                min(
                    goal - job["stand_off"], -0.034 + 0.0022 * (tick - self.mail.ready)
                ),
                0.0,
            ]
        if plug > goal - 0.001 or self.release:
            self.release += 1
            return [x - 0.002, y]
        # Proportional centering. A transiently displaced rail is allowed to settle.
        request = min(0.0035, goal - 0.010 - x)
        if not self.evolved:
            return [x + min(0.002, request), lateral]
        if abs(lateral) > 0.004:
            return [min(x, plug - 0.016), lateral]
        dx = self.feed.step(x, request, f, tick * 0.05)
        if self.feed.shield.finished:
            self.abort += 1
            self.feed = Feed()
            # Zero-teacher residual search. Reverse the offset and expand after a failed stroke.
            self.residual += 1
            self.bias = (-1) ** self.residual * min(
                0.008, job["offset_step"] * self.residual
            )
        return [x + dx, lateral + self.bias]


def run(task, i, method, delay):
    seed = 10120000 + 100 * i + int(task[-1])
    rng = np.random.default_rng(seed)
    c = dict(
        goal=rng.uniform(0.053, 0.060),
        drag=rng.uniform(5, 14),
        offset=rng.uniform(-0.002, 0.002),
        side=rng.choice([-1, 1]).item(),
        disturb=task == "M4",
        detent=rng.uniform(0.022, 0.031),
    )
    m = build(c)
    d = mj.MjData(m)
    d.qpos[:] = [-0.034, 0, 0, c["offset"]]
    policy = Press(method, delay)
    events = [[0, 0]]
    stable = 0
    window = 0.0
    disturbance = None
    trace = []
    forces = []
    actions = []
    reason = "timeout"
    wrench = np.empty(6)
    for s in range(BUDGET):
        if s % 10 == 0:
            trace.append(d.qpos.copy())
            d.ctrl[:] = policy.command(s // 10, d.qpos.copy(), c["goal"], window)
            actions.append(d.ctrl.copy())
            window = 0.0
        x, y, p, l = d.qpos
        # Rail centering and eccentric damping are physical loads independent of the controller.
        d.qfrc_applied[3] = -175 * l
        d.qfrc_applied[2] = -min(32, 6000 * abs(y - l - c["offset"])) * d.qvel[2]
        if c["disturb"]:
            if p > 0.010 and disturbance is None:
                disturbance = s
            if disturbance is not None and s - disturbance < 10:
                d.qfrc_applied[3] += c["side"] * 2.8
            if c["detent"] < p < c["detent"] + 0.006:
                # One-sided cam unloads on an eccentric push, either side of its center.
                stiffness = max(0.0, 1 - abs(y - l) / 0.006)
                d.qfrc_applied[2] -= stiffness * min(10.0, 3500 * (p - c["detent"]))
        mj.mj_step(m, d)
        force = 0.0
        for j in range(d.ncon):
            mj.mj_contactForce(m, d, j, wrench)
            force += float(np.linalg.norm(wrench[:3]))
        window = max(window, force)
        forces.append(force)
        if force >= 15:
            reason = "force_limit"
            break
        # Independent pin witness, including alignment, final depth and settling.
        p, l = d.qpos[2:]
        good = abs(p - c["goal"]) < 0.002 and abs(l) < 0.002 and abs(d.qvel[2]) < 0.005
        stable = stable + 1 if good else 0
        score = (
            100
            if stable >= 60
            else 85
            if good
            else 65
            if p > 0.04
            else 40
            if p > 0.015
            else 20
            if p > 0.002
            else 0
        )
        if score > events[-1][1]:
            events.append([s + 1, score])
        if score == 100:
            reason = "success"
            break
    trace.append(d.qpos.copy())
    return (
        dict(
            seed=seed,
            events=events,
            steps=s + 1,
            budget=BUDGET,
            peak_n=max(forces),
            reason=reason,
            brain_calls=int(policy.online),
            shield=policy.abort,
            residual=policy.residual,
            disturbance=disturbance,
            plans=policy.mail.events,
        ),
        dict(qpos=np.array(trace), totals=np.array(forces), action=np.array(actions)),
        c,
    )
