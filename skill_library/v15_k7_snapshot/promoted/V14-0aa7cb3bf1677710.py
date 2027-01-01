"""Side grasp of a drink through a hinged refrigerator door."""
import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from franka_rsi.rsi.v13_ruabench_multitask.kinematics import (
    Q_INIT, Q_LO_SAFE, Q_HI_SAFE, fk,
)


def horizontal(deg):
    a = math.radians(deg)
    return np.array([math.cos(a), math.sin(a), 0.])


UP = np.array([0., 0., 1.])
ACROSS, OUT = horizontal(25), horizontal(-65)
SHELF = np.column_stack((ACROSS, OUT, UP))
PIVOT = SHELF @ [.287, .031, 0.]
LOW, HIGH = np.asarray(Q_LO_SAFE), np.asarray(Q_HI_SAFE)

PULL = np.array([-.31, .78, .51, -1.4, .42, 1.8, -1.25])
OVER = np.array([-.89, -.25, .27, -2.35, .25, 2., -1.32])
REACH = np.array([-.09, .63, .26, -2., .68, 1.76, -1.8])
CARRY = np.array([-1.52, .54, .38, -1.92, .77, 1.87, -1.73])


def facing(azimuth, depression):
    d = math.radians(depression)
    z = math.cos(d)*horizontal(azimuth) - math.sin(d)*UP
    y = horizontal(azimuth-90)
    return np.column_stack((np.cross(y, z), y, z))


VERTICAL = facing(74, 90)


def door_point(a, radius, offset, height):
    return (PIVOT + radius*horizontal(25-a) + offset*horizontal(-65-a)
            + height*UP)


def find_mat(rgb):
    # Recover the table coordinates of the dark rectangular pad.
    mask = cv2.inRange(rgb, (0, 0, 0), (48, 48, 48))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 5), np.uint8))
    _, _, bounds, centers = cv2.connectedComponentsWithStats(mask)
    best, mat = -1., np.array([.356, -.38, -.050])
    for (_, _, w, h, area), (x, y) in zip(bounds[1:], centers[1:]):
        if not (85 < x < 238 and 296 < y < 362 and
                39 <= w <= 75 and 11 <= h <= 32 and area > 410):
            continue
        fit = area / (w*h) - .012*abs(w-53) - .026*abs(h-16)
        if fit > best:
            best = fit
            a = (y-1.-239.5)/625.22
            px = 1.91 - .748*(3-a)/(1+3*a)
            py = (x-319.5)*(3*(1.91-px)+.748)/1977.14
            mat = np.array([px, py, -.050])
    return mat


def wrist_camera(p, r):
    eye = p + r @ [.058, 0., -.078]
    axes = np.array([r[:, 1], -r[:, 0], r[:, 2]])
    return eye, axes, 168.05


def silhouette(rgb, camera, t, n):
    # Sample the projected two sides of an upright bottle. The lower
    # shelf is white, but the back wall behind the neck is in shadow.
    eye, axes, focal = camera
    x = float(ACROSS[0])*t + float(OUT[0])*n
    y = float(ACROSS[1])*t + float(OUT[1])*n
    dx = x-float(eye[0])
    dy = y-float(eye[1])
    distance = np.hypot(dx, dy)
    right = -dy/distance
    forward = dx/distance
    levels = np.array([.032, .049, .066, .084, .098, .113, .123,
                       .139, .155, .161], np.float32)
    radius = np.array([.017, .016, .016, .019, .020, .020, .018,
                       .012, .010, .010], np.float32)
    offsets = np.array([0., -.70, .70, -1.42, 1.42], np.float32)
    across = (radius[:, None]*offsets).reshape(-1, 1)
    dz = np.repeat(levels, len(offsets))[:, None] - float(eye[2])

    def row(v):
        return ((v[0]*dx + v[1]*dy) + v[2]*dz +
                (v[0]*right + v[1]*forward)*across)

    a, b, c = axes.astype(np.float32)
    scale = float(focal)/np.maximum(.03, row(c))
    colors = cv2.remap(rgb, 319.5+row(a)*scale, 239.5+row(b)*scale,
                       cv2.INTER_LINEAR, borderValue=(160, 160, 160))
    lo = colors.min(axis=2).astype(np.float32)
    hi = colors.max(axis=2).astype(np.float32)
    dark = np.clip((63.-lo)/48., 0., 1.)
    vivid = np.clip((hi-lo-12.)/40., 0., 1.)
    feature = np.maximum(dark, vivid) + .13*vivid
    f = feature.reshape(len(levels), 5, -1)
    inner = .40*f[:, 0] + .30*(f[:, 1]+f[:, 2])
    outer = .5*(f[:, 3]+f[:, 4])
    score = inner - .67*outer
    return (.43*score[:3].mean(0) + .26*score[3:7].mean(0)
            + .31*score[7:].mean(0))


def locate(views):
    # t runs along the shelf, n points from the fridge toward the room.
    t, n = np.meshgrid(np.arange(.359, .642, .002, dtype=np.float32),
                       np.arange(-.065, .012, .002, dtype=np.float32))
    t, n = t.ravel(), n.ravel()
    values = [silhouette(im, cam, t, n) for im, cam in views]
    scores = np.mean(values, axis=0) - .115*((n+.016)/.024)**2
    k = scores.argmax()
    near = (np.abs(t-t[k]) < .012) & (np.abs(n-n[k]) < .014)
    weights = np.exp(34.*(scores[near]-scores[k]))
    return (float(np.average(t[near], weights=weights)),
            float(np.average(n[near], weights=weights)), float(scores[k]))


def progress(steps):
    ramp = min(.30, 4./steps)
    for i in range(1, steps+1):
        u = i/steps
        if u < ramp:
            yield u*u/(2*ramp*(1-ramp))
        elif u > 1.-ramp:
            yield 1.-(1.-u)**2/(2*ramp*(1-ramp))
        else:
            yield (u-.5*ramp)/(1-ramp)


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.program = None
        self.phase = 'start'
        self.last_trace = {}
        self.ref = self.sent = self.q = None
        self.p = self.r = self.obs = self.mat = None
        self.tip = 0.
        self.rest = PULL
        self.width = self.gap = .08

    def pose(self, q):
        p, r, j = fk(q)
        if abs(self.tip) > 1.e-6:
            shift = self.tip*r[:, 2]
            p = p + shift
            j = j.copy()
            j[:3] += np.cross(j[3:].T, shift).T
        return p, r, j

    def solve(self, pos, rot, seed, iterations=9):
        q = seed.copy()
        for i in range(iterations):
            p, r, j = self.pose(q)
            w = Rotation.from_matrix(rot @ r.T).as_rotvec()
            error = np.concatenate((pos-p, w))
            if i and error @ error < 1.e-8:
                break
            # Project the elbow preference into the redundant direction.
            bias = np.clip(.084*(self.rest-q), -.048, .048) if i == 0 else np.zeros(7)
            step = bias + j.T @ np.linalg.solve(
                j @ j.T + .00018*np.eye(6), error-j@bias)
            q = np.clip(q+step/max(1., np.max(abs(step))/.17), LOW, HIGH)
        return q

    def dwell(self, ticks, width=None):
        if width is not None:
            self.width = width
        for _ in range(ticks):
            yield self.ref

    def settle(self, minimum, tolerance, limit=16):
        p, _, _ = self.pose(self.ref)
        for i in range(limit):
            if i >= minimum and np.linalg.norm(self.p-p) < tolerance:
                break
            yield self.ref

    def track(self, goal, lead=.213):
        # Keep a bounded lead over the measured joints, scaling the whole
        # increment together so that a slow joint doesn't skew the path.
        for _ in range(5):
            diff = goal-self.q
            scale = max(1., np.max(abs(diff))/lead)
            self.ref = self.q+diff/scale
            yield self.ref
            if scale == 1. or np.max(abs(self.q-goal)) < .84*lead:
                break

    def move(self, pos, rot, steps):
        p, r, _ = self.pose(self.ref)
        delta = Rotation.from_matrix(rot @ r.T).as_rotvec()
        for s in progress(steps):
            ri = Rotation.from_rotvec(s*delta).as_matrix() @ r
            yield from self.track(self.solve(p+s*(pos-p), ri, self.ref))

    def open_door(self):
        self.phase = 'reach handle'
        self.rest = PULL
        self.width = .073
        rot = facing(115, 43)
        pos = door_point(0., .3895, .057, .204)
        pre = pos-.105*rot[:, 2]
        start = self.ref
        dest = self.solve(pre, rot, PULL, 32)
        for s in progress(33):
            yield from self.track(start+s*(dest-start))
        yield from self.move(pos, rot, 14)
        yield from self.settle(4, .0025)
        radius, angle = .3895, 0.
        for attempt in range(3):
            pitch, h = (43, .204) if attempt < 2 else (35, .183)
            if attempt:
                self.phase = 'recapture handle'
                yield from self.dwell(4, .068)
                pos = door_point(angle, radius, .054, h)
                yield from self.move(pos, facing(115-angle, pitch), 7)
                yield from self.settle(3, .003)
            self.phase = 'pinch handle'
            yield from self.dwell(6, 0.)
            self.phase = 'swing door open'
            # Lesson: Follow the hinge arc while grasping the handle to limit sideways slip.
            for i in range(60):
                if self.gap < .003 or angle >= 105.:
                    break
                angle = min(105., angle+min(.45+.23*i, 2.35, .55+.23*(105-angle)))
                radial = math.sqrt(max(0., np.sum((self.p-PIVOT)[:2]**2)-.057**2))
                radius += .26*(np.clip(radial, .366, .409)-radius)
                pos = door_point(angle, radius, .057, h)
                q = self.solve(pos, facing(115-angle, pitch), self.ref)
                yield from self.track(q, .149)
            if angle >= 105.:
                yield from self.settle(2, .009, 6)
                break
            x, y = (self.p-PIVOT)[:2]
            angle = float(np.clip(16.7-math.degrees(math.atan2(y, x)), 0., 104.))
            if angle > 86.:
                break
        self.phase = 'release handle'
        yield from self.dwell(4, .078)
        self.ref = self.q.copy()
        yield from self.move(self.p-.079*self.r[:, 2], self.r, 7)
        return angle

    def cross(self, angle):
        self.phase = 'rise above door'
        self.rest = OVER
        self.width = 0.
        p, _, _ = self.pose(self.ref)
        yield from self.move(p+(.482-p[2])*UP, facing(68, 72), 13)
        if angle < 88.:
            # If the bar escaped, finish by pushing the inner panel.
            self.phase = 'push inside door'
            start = max(15., angle-9.)

            def inside(a, z):
                return door_point(a, .338, -.032, z)

            yield from self.move(inside(start, .482), VERTICAL, 18)
            yield from self.move(inside(start, .350), VERTICAL, 9)
            for s in progress(24):
                dest = inside(start+s*(109.-start), .350)
                yield from self.track(self.solve(dest, VERTICAL, self.ref))
            self.ref = self.q.copy()
            yield from self.move(self.p+.134*UP, VERTICAL, 9)
        self.phase = 'cross top edge'
        self.rest = REACH
        yield from self.move(np.array([.475, -.037, .484]), facing(116, 39), 14)

    def inspect(self, retry):
        self.phase = 'locate drink'
        self.rest = REACH
        self.width = .08
        t = .491 if not retry else .551
        rot = facing(127 if not retry else 117, 22)
        yield from self.move(SHELF @ [t, .140, .142], rot, 16 if not retry else 9)
        yield from self.settle(6, .0025)
        views = [(self.obs['wrist_rgb'], wrist_camera(self.p, self.r))]
        x, n, quality = locate(views)
        if quality < .67 or abs(x-t) > .093:
            side = .585 if x > t else .420
            yield from self.move(SHELF @ [side, .14, .142],
                                 facing(116 if x > t else 135, 22), 8)
            yield from self.settle(5, .0025)
            views.append((self.obs['wrist_rgb'], wrist_camera(self.p, self.r)))
            x, n, quality = locate(views)
        return (x, n) if quality > .28 else None

    def pick(self, target, retry):
        t, n = target
        az = float(np.clip(136.-231*(t-.485), 101., 148.))
        pitch = 26. if not retry else 22.
        rot = facing(az, pitch)
        direction = horizontal(az)
        height = .096
        depth = .002 if not retry else .006
        centre = SHELF @ [t, n, height]
        pre = centre-.089*direction
        self.phase = 'line up fingers'
        self.rest = REACH + .29*np.array([-.54, .17, .64, 0., -.34, .29, .20])
        yield from self.move(pre, rot, 9)
        self.phase = 'straddle drink'
        yield from self.move(centre+depth*direction, rot, 11)
        yield from self.settle(4, .0025)
        self.phase = 'pinch body'
        yield from self.dwell(6, 0.)
        self.ref = self.q.copy()
        if self.gap > .012:
            self.phase = 'lift from shelf'
            yield from self.move(self.p+.031*UP, rot, 7)
            yield from self.settle(1, .006, 7)
        self.phase = 'withdraw'
        if self.gap <= .012:
            yield from self.dwell(4, .08)
        self.rest = REACH
        p, _, _ = self.pose(self.ref)
        clear = p + (.152-p@OUT)*OUT
        yield from self.move(clear, rot, 12)
        yield from self.settle(0, .025, 8)
        if self.gap > .012 and self.width == 0.:
            return pitch, depth, height-.019
        return None

    def deliver(self, grasp):
        self.phase = 'lift above door'
        pitch, depth, above_base = grasp
        high = .515
        yield from self.move(SHELF @ [.504, .178, high], facing(114, pitch), 18)
        self.phase = 'carry across door'
        self.rest = CARRY
        rot = facing(47, pitch)
        # Keep the grasp height above the support plane and allow the
        # door-side finger to spread without touching the open panel.
        goal = self.mat + above_base*UP + depth*horizontal(47)
        goal[1] -= np.clip(goal[1]+.390, 0., .022)
        yield from self.move(goal+(high-goal[2])*UP, rot, 24)
        yield from self.settle(0, .037, 8)
        self.phase = 'lower to mat'
        yield from self.move(goal+.058*UP, rot, 19)
        yield from self.move(goal, rot, 10)
        yield from self.settle(4, .003, 13)
        self.phase = 'release drink'
        yield from self.dwell(4, .08)
        self.ref = self.q.copy()
        yield from self.move(self.p-.090*rot[:, 2], rot, 8)
        yield from self.settle(0, .028, 7)
        self.width = 0.
        self.rest = OVER
        self.phase = 'clear drink'
        yield from self.move(np.array([.170, -.364, .340]), VERTICAL, 16)

    def shut(self, start):
        self.phase = 'reach outside door'
        self.rest = OVER
        self.width = 0.

        def point(a):
            return door_point(a, .329, .046, .348)

        yield from self.move(point(start), VERTICAL, 11)
        self.phase = 'close door'
        for s in progress(31):
            yield from self.track(self.solve(point(start*(1.-s)), VERTICAL, self.ref), .166)
        yield from self.move(door_point(0., .329, .033, .348), VERTICAL, 6)
        yield from self.dwell(5)
        self.phase = 'back away'
        self.ref = self.q.copy()
        yield from self.move(SHELF @ [.561, .167, .385], VERTICAL, 10)

    def sequence(self):
        angle = yield from self.open_door()
        if angle > 18.:
            yield from self.cross(angle)
            for retry in range(2):
                target = yield from self.inspect(retry)
                if target is None:
                    continue
                grasp = yield from self.pick(target, retry)
                if grasp is not None:
                    yield from self.deliver(grasp)
                    break
            else:
                self.phase = 'clear shelf'
                yield from self.move(SHELF @ [.48, .168, .473], VERTICAL, 20)
                yield from self.move(door_point(119., .329, .046, .479), VERTICAL, 24)
            yield from self.shut(119.)
        elif angle > 1.:
            yield from self.shut(angle+11.)
        self.phase = 'rest'
        while True:
            yield self.ref

    def __call__(self, obs):
        if obs.get('first', False):
            self.reset()
        self.obs = obs
        state = np.asarray(obs['state'], dtype=float)
        self.q, self.gap = state[:7].copy(), float(state[7])
        if self.program is None:
            p, r, _ = fk(np.asarray(Q_INIT, dtype=float))
            self.tip = float((np.array([.46333, 0., .38549])-p) @ r[:, 2])
            self.ref = self.sent = self.q.copy()
            self.mat = find_mat(obs['main_rgb'])
            self.program = self.sequence()
        self.p, self.r, _ = self.pose(self.q)
        target = next(self.program)
        arm = self.q + np.clip(target-self.q, -.239, .239)
        self.sent = np.clip(self.sent+np.clip(arm-self.sent, -.239, .239), LOW, HIGH)
        self.last_trace = {'phase': self.phase, 'tcp': self.p.tolist()}
        return {'actions': [self.sent.tolist()+[float(self.width)]], 'model_inference_s': 0.0}
