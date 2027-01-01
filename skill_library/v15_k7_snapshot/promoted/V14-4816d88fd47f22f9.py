import math

import cv2
import numpy as np

from franka_rsi.rsi.v13_ruabench_multitask.camera import project, unproject
from franka_rsi.rsi.v13_ruabench_multitask.kinematics import (
    Q_LO_SAFE, Q_HI_SAFE, fk,
)


_TABLE = -0.052
_HEIGHT = 0.150
_TOP = _TABLE + _HEIGHT
_HALF = 0.007
_DEPTH = 0.130


def _spine(rgb, near=None):
    """Measure the front end of the pale page block where it meets the gold spine."""
    left, right, top, bottom = 240, 400, 282, 347
    if near is not None:
        u, v = project(near[0] + _DEPTH/2, near[1], _TOP)
        left, right = int(u)-19, int(u)+20
        top, bottom = int(v)-6, int(v)+23
    r, g, b = rgb[top:bottom, left:right].astype(np.int16).transpose(2, 0, 1)
    gold = ((r-b > 37) & (g-b > 24) & (r >= g-4) & (5*r < 8*g)
            & (b < 80) & (r < 180)).astype(np.float32)
    # Prefer a narrow vertical strip with clean flanks over other yellow objects.
    band = cv2.boxFilter(gold, -1, (7, 14), anchor=(3, 0), normalize=False,
                         borderType=cv2.BORDER_CONSTANT)
    contrast = band[:, 7:-7] - 0.45*(band[:, :-14] + band[:, 14:])
    contrast = contrast[:-13]
    v, u = np.unravel_index(contrast.argmax(), contrast.shape)
    if contrast[v, u] < 34:
        return None
    u += 7
    strip = gold[:, u-4:u+5]
    rows = np.flatnonzero((strip.sum(axis=1) >= 4) & (band[:, u] >= 0.67*band[v, u]))
    if not len(rows):
        return None
    v = int(rows[0])
    col = left + u - 3.5 + float(np.nonzero(strip[v:v+14])[1].mean())
    return col, top + v - 1


def _center(edge, side):
    u, v = edge
    x, y = unproject(u + side*0.32, v, _TOP)
    return np.array([x - _DEPTH/2, y])


def _initial_wrist_edge(rgb):
    """Find the bright yellow end of the page block in the initial wrist view."""
    r, g, b = rgb[275:365, 226:414].astype(np.int16).transpose(2, 0, 1)
    rim = (g > 208) & (r > 214) & (g-b > 36) & (r-g < 19)
    counts = cv2.boxFilter(rim.astype(np.float32), -1, (7, 2), anchor=(3, 0),
                           normalize=False, borderType=cv2.BORDER_CONSTANT)
    v, u = np.unravel_index(counts.argmax(), counts.shape)
    if counts[v, u] < 6 or u < 5 or u+5 >= rim.shape[1]:
        return None
    col = u + 226 + float(np.nonzero(rim[v:v+2, u-5:u+6])[1].mean()) - 4.5
    # Local image-to-table calibration at the home pose, on the top plane.
    du, dv = col - 320, v + 275 - 314
    x = 0.53569 + 0.000079*du - 0.002264*dv
    y = -0.00617 - 0.002236*du - 0.000163*dv
    return project(x + _DEPTH/2, y, _TOP)


def _layout(rgb, wrist):
    edge = _spine(rgb)
    if edge is None:
        edge = _initial_wrist_edge(wrist)
    if edge is None:
        return None
    u, v = int(round(edge[0])), int(round(edge[1]))
    # The short spines and the foot of the black bookend form a dark block
    # on the side opposite the overhanging book.
    row = rgb[v+14:v+55, u-34:u+34].mean(axis=2)
    dark = np.maximum(0., 100. - row)
    side = 1 if dark[:, :30].sum() > dark[:, 38:].sum() else -1
    x, y = _center(edge, side)
    # In the two views the inclined front edge extends 10 cm beyond yellow.
    # Its lowest corner usually lies about 68 mm out from the yellow spine.
    front, pivot = x + 0.165, y + side*0.068
    cu, cv = project(front, pivot + side*0.0045, _TABLE)
    u, v = int(round(cu)), int(round(cv))
    patch = rgb[v-9:v+8, u-10:u+11]
    vs, us = np.nonzero(patch.mean(axis=2) < 85)
    if len(vs) >= 12:
        bottom = vs.max()+1
        col = u-9.5 + float(us[vs >= bottom-3].mean())
        bx, by = unproject(col, float(v-9+bottom), _TABLE)
        by -= side*0.0045
        if abs(bx-front) < 0.012 and abs(by-pivot) < 0.007:
            front = 0.75*bx + 0.25*front
            pivot = 0.75*by + 0.25*pivot
    lean = math.asin((side*(pivot-y) - _HALF) / _HEIGHT)
    return x, y, side, front - 0.038, pivot, lean


def _wrist_offset(rgb):
    """Estimate lateral displacement from the two yellow cover edges at pinch height."""
    r, g, b = rgb[224:307, 262:378].astype(np.int16).transpose(2, 0, 1)
    mask = (r-b > 40) & (g-b > 24) & (r >= g-4) & (r > 130)
    first = mask.argmax(axis=1)
    last = mask.shape[1]-1 - mask[:, ::-1].argmax(axis=1)
    good = (last-first >= 25) & (last-first <= 40)
    if good.sum() < 30:
        return None
    center = (first[good] + last[good] + 1)*0.5
    return float(np.median((58-center)*0.0145/(last[good]-first[good]+1)))


def _ik(seed, xyz, roll, iterations=4):
    s, c = math.sin(roll), math.cos(roll)
    target = np.array([[1., 0., 0.], [0., -c, s], [0., -s, -c]])
    q = seed.copy()
    for _ in range(iterations):
        pos, rot, jac = fk(q)
        d = target @ rot.T
        err = np.empty(6)
        err[:3] = xyz - pos
        err[3:] = (d[2, 1]-d[1, 2], d[0, 2]-d[2, 0], d[1, 0]-d[0, 1])
        err[3:] *= 0.5
        if np.max(np.abs(err)) < 0.000015:
            break
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.0001*np.eye(6), err)
        q = np.clip(q + np.clip(dq, -0.12, 0.12), Q_LO_SAFE, Q_HI_SAFE)
    return q


def _ramp(ticks):
    for i in range(1, ticks+1):
        t = i / ticks
        yield t*t*(3 - 2*t)


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.program = None
        self.goal = None
        self.pose = None
        self.rgb = None
        self.wrist = None
        self.width = 0.08
        self.grip = 0.08
        self.phase = "observe"
        self.delay = 0
        self.last_trace = {"phase": self.phase, "tcp": [0., 0., 0.]}

    def _sample(self, phase, pose):
        self.pose = pose
        self.goal = _ik(self.goal, pose[:3], pose[3])
        self.grip = float(pose[4])
        self.phase = phase

    def _move(self, phase, ticks, x, y, z, roll, width):
        start = self.pose.copy()
        delta = np.array([x, y, z, roll, width]) - start
        for f in _ramp(ticks):
            self._sample(phase, start + f*delta)
            yield

    def _fingers(self, phase, ticks, width, settle=0):
        yield from self._move(phase, ticks, *self.pose[:4], width)
        for _ in range(settle):
            yield

    def _straighten(self, side, x, pivot, lean):
        # Lesson: Guide a leaning book around its planted lower edge before removing its support.
        def on_arc(a, length, gap):
            s, c = math.sin(a), math.cos(a)
            return np.array([x, pivot + side*(_HALF*c - length*s),
                             _TABLE + length*c + _HALF*s, side*a, gap])

        self.pose = on_arc(lean, 0.235, 0.044)
        seed = np.array([-0.25*side, 0.53, 0.22*side, -1.80, 0.41*side,
                         2.25, math.pi/4 + side*(0.45-math.pi/4)])
        above = _ik(seed, self.pose[:3], side*lean, 18)
        initial = self.goal.copy()
        self.phase = "approach overhang"
        for f in _ramp(42):
            self.goal = initial + f*(above-initial)
            self.grip = 0.08 - 0.036*f
            yield
        yield from self._move("straddle", 22, *on_arc(lean, 0.131, 0.044))
        yield from self._fingers("guide loosely", 8, 0.025, 3)
        for f in _ramp(47):
            self._sample("straighten", on_arc(lean*(1-f), 0.131, 0.025-0.004*f))
            yield
        for _ in range(9):
            yield
        yield from self._fingers("free upright book", 10, 0.044, 4)
        yield from self._move("clear row", 16, x, pivot+side*_HALF, 0.168, 0., 0.044)

    def _pick(self, x, y, side, depth):
        z = _TOP - depth
        yield from self._move("above yellow", 21, x, y, 0.164, 0., 0.044)
        yield from self._move("enter exposed edge", 19, x, y, z, 0., 0.044)
        offset = _wrist_offset(self.wrist)
        if offset is not None and abs(offset) > 0.005:
            y += float(np.clip(offset, -0.008, 0.008))
            yield from self._move("center pinch", 6, x, y, z, 0., 0.044)
        yield from self._fingers("pinch yellow", 8, 0., 7)
        if self.width < 0.005:
            return
        yield from self._move("unseat", 8, x, y+side*0.005, z+0.022, 0., 0.)
        yield from self._move("lift", 8, x, y+side*0.018, z+0.054, 0., 0.)
        for _ in range(3):
            yield

    def _lay(self, x, side, depth):
        length = _HEIGHT - depth
        # Draw along the gap until both bottom corners have cleared the row.
        y = float(np.clip(side*self.pose[1]+0.002, 0.042, 0.080))*side
        z = _TABLE + length + 0.054
        if abs(self.pose[1]-y) > 0.012:
            yield from self._move("draw out", 32, x, self.pose[1], z, 0., 0.)
            yield from self._move("center above table", 21, x, y, z, 0., 0.)
        else:
            yield from self._move("draw out", 30, x, y, z, 0., 0.)
        for f in _ramp(44):
            a = 0.92*f
            s, c = math.sin(a), math.cos(a)
            gap = 0.010 + 0.044*(1-f)**2
            pose = np.array([x, y - side*length*s, _TABLE + length*c + _HALF*s + gap,
                             side*a, 0.])
            self._sample("lay over", pose)
            yield
        yield from self._fingers("release", 6, 0.048, 2)
        yield from self._move("withdraw", 13, x, self.pose[1]-side*0.069,
                              self.pose[2]+0.067, side*0.92, 0.048)
        yield from self._move("clear table", 23, x+0.025, -side*0.155,
                              0.225, side*0.25, 0.05)

    def _run(self):
        layout = _layout(self.rgb, self.wrist)
        while layout is None:
            yield
            layout = _layout(self.rgb, self.wrist)
        x, y, side, overhang, pivot, lean = layout
        yield from self._straighten(side, overhang, pivot, lean)
        for depth in (0.019, 0.022):
            edge = _spine(self.rgb, (x, y))
            if edge is not None:
                mx, my = _center(edge, side)
                if abs(mx-x) < 0.012 and abs(my-y) < 0.015:
                    x, y = 0.5*(x+mx), 0.5*(y+my)
            yield from self._pick(x, y + side*0.0008, side, depth)
            if self.width >= 0.005:
                yield from self._lay(min(0.350, x-0.158), side, depth)
                break
            yield from self._fingers("reopen", 7, 0.044, 2)
            yield from self._move("inspect row", 18, x, y, 0.18, 0., 0.044)
        self.phase = "settled"
        while True:
            yield

    def __call__(self, obs):
        if obs.get("first", False):
            self.reset()
        state = np.asarray(obs["state"], dtype=float)
        q = state[:7]
        self.width = float(state[7])
        self.rgb = obs["main_rgb"]
        self.wrist = obs["wrist_rgb"]
        tcp = fk(q)[0]
        if self.program is None:
            self.goal = q.copy()
            self.program = self._run()

        if np.max(np.abs(q-self.goal)) < 0.105 or self.delay >= 8:
            next(self.program)
            self.delay = 0
        else:
            self.delay += 1
        arm = np.clip(q + np.clip(self.goal-q, -0.115, 0.115), Q_LO_SAFE, Q_HI_SAFE)
        self.last_trace = {"phase": self.phase, "tcp": [float(v) for v in tcp]}
        return {"actions": [arm.tolist() + [float(np.clip(self.grip, 0., 0.08))]],
                "model_inference_s": 0.0}
