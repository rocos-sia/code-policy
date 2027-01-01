"""Track the rotating cups, transfer the sphere and aim a freestanding board."""

import math
from collections import deque

import cv2
import numpy as np

from franka_rsi.rsi.v13_ruabench_multitask.kinematics import (
    Q_LO_SAFE, Q_HI_SAFE, fk
)


PI = math.pi
ACROSS = PI / 2
# Reference centre at the silhouette measurement height.
CENTER = np.array([.500, .403])
DISK = np.array([.510, .400])
PADS = (np.array([.246, .259]), np.array([.246, .529]))
DECK = -.005
BALL_RADIUS = .0175
CAM_FORWARD = .055
CAM_HEIGHT = .0784
WRIST_F = 168.05
F = 240 / math.tan(math.radians(21))


def unproject(u, v, z):
    t = (v - 240) / F
    depth = (.698 - z) / (1 + 3*t)
    return np.array([1.91 - depth*(3-t), (u-320)*depth*math.sqrt(10)/F])


def orbit(which, t):
    # Opposite points on the accelerating platter, fitted to the cup silhouettes.
    angle = max(0., (.05941 + .0004863*t)*t - .028)
    return CENTER + (.121 if which == 0 else -.121)*np.array(
        [math.sin(angle), -math.cos(angle)])


def vertical(p, yaw):
    # Planar elbow solution with joints 3 and 5 straight. Aim the finger
    # pads, 103.4 mm from the flange, independently of the reported TCP.
    x, y, z = p
    az = math.atan2(y, x)
    r = math.hypot(x, y) - .088
    h = z + .2104 - .333
    a = math.hypot(.316, .0825)
    b = math.hypot(.384, .0825)
    bend = math.acos(max(-1., min(1., (r*r+h*h-a*a-b*b)/(2*a*b))))
    shoulder = (math.atan2(r, h) - math.atan2(b*math.sin(bend), a+b*math.cos(bend))
                - math.atan2(.0825, .316))
    elbow = -bend - math.atan2(.0825, .316) - math.atan2(.0825, .384)
    return np.array([az, shoulder, 0., elbow, 0., shoulder-elbow, az+PI/4-yaw])


def xyz(xy, height):
    return np.array([xy[0], xy[1], height])


def components(mask):
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, len(stats)):
        x, y, w, h, size = stats[i]
        yield x, y, w, h, size, centers[i] + .5


def blue(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    return (g-r > 18) & (b > g) & (b > 39)


def board_pose(rgb):
    """Use the top edge, where all the pixels have the same height."""
    crop = rgb[235:332, 39:178]
    mask = blue(crop)
    candidates = [c for c in components(mask)
                  if 30 <= c[2] <= 85 and 29 <= c[3] <= 58 and c[4] > 750]
    if not candidates:
        return np.array([.269, -.578]), 0., .070
    x, y, w, h, _, _ = max(candidates, key=lambda c: c[4])
    col = np.arange(x+6, x+w-6)
    top = y + np.argmax(mask[y:y+h, col], axis=0)
    # Interpolate across the fractional coverage pixels on the bevel.
    chroma = np.clip(crop[:, :, 1].astype(float)-crop[:, :, 0], 0, 80)
    below = np.minimum(top+1, len(chroma)-1)
    row = 235 + top + 2 - (chroma[top, col]+chroma[below, col])/80
    X, Y = unproject(col+39.5, row, .067)
    keep = np.ones(len(X), dtype=bool)
    for _ in range(2):
        m, b = np.polyfit(Y[keep], X[keep], 1)
        residual = X-m*Y-b
        keep = np.abs(residual) < .004
        if keep.sum() < len(X)*.6:
            break
    angle = float(np.clip(-math.atan(m), -.36, .36))
    center = unproject(39+x+w/2, np.median(row), .067) + [.0035, -.003]
    span = (w-3)*.00283 / (math.cos(angle)+.31*math.sin(angle))
    return center, angle, .5*span


def refine_board(rgb, pad, base, angle, half):
    # The wrist sees both ends of the blue ridge around the metal handle.
    # Columns run along hand Y and rows along negative hand X.
    depth = pad[2]+CAM_HEIGHT-.067
    if not .155 < depth < .23:
        return base, angle
    scale = depth/WRIST_F
    mask = blue(rgb[252:329, 206:434])
    cols = np.arange(mask.shape[1])
    u = (cols+206.5-320)*scale
    v = (88.5-np.argmax(mask[::-1], axis=0))*scale
    valid = (mask.sum(axis=0) >= 5) & (np.abs(v-.067) < .014)
    edge = valid & (abs(u) > half*.42) & (abs(u) < half*.84)
    if (edge & (u < 0)).sum() < 7 or (edge & (u > 0)).sum() < 7:
        return base, angle
    slope, intercept = np.polyfit(u[edge], v[edge], 1)
    if abs(slope) > .085 or np.std(v[edge]-slope*u[edge]) > .0022:
        return base, angle
    valid &= (abs(u) < half+.009) & (abs(v-slope*u-intercept) < .006)
    center = .5*(u[valid].min()+u[valid].max()) if valid.any() else 0.
    normal = np.array([math.cos(angle), math.sin(angle)])
    tangent = np.array([-normal[1], normal[0]])
    estimate = pad[:2] + (.066-intercept)*normal - center*tangent
    base = base + np.clip(estimate-base, -.004, .004)*.6
    return base, angle-.8*math.atan(slope)


def layout(rgb):
    # Locate the front edge of the high ramp support on the tabletop.
    ramp_x, exit_y = .400, -.354
    for x, y, w, h, n, uv in components(rgb[310:352, 270:351, 0] < 82):
        if 9 <= w <= 20 and 17 < h < 38 and n > 120:
            edge = unproject(270+x+w*.5, 310+y+h, -.052)
            ramp_x = float(np.clip(edge[0]-.054, .375, .435))
            exit_y = float(np.clip(edge[1]-.316, -.383, -.324))
            break
    basket = blue(rgb[356:451, :211])
    y, x = np.nonzero(basket)
    goal = np.array([.655, -.444])
    if len(x) > 2000:
        X, Y = unproject(x+.5, y+356.5, -.048)
        goal = np.array([np.percentile(X, 2), np.median(Y)])
    return ramp_x, exit_y, goal


def deflector_pose(ramp_x, exit_y, goal, half, radius):
    # Leave room for the outgoing sphere to clear the low rail. Set the
    # interception plane while the centre is still above the board feet.
    impact = np.array([ramp_x, exit_y - .061])
    dx, dy = goal - impact
    slope = float(np.clip(dy / max(.18, dx + .030), -.29, .08))

    # Model the outgoing velocity in tangent/normal coordinates. The
    # effective ratio includes spin transfer in the subsequent table impact.
    ratio = .66
    b = slope * (1. + ratio)
    turn = math.atan((b + math.sqrt(b*b + 4.*ratio)) / (2.*ratio))
    normal = np.array([math.cos(turn), math.sin(turn)])
    along = np.array([normal[1], -normal[0]])
    # Lesson: Offset the board from the impact line by its half-thickness plus the ball radius.
    shift = float(np.clip(half - .043, .012, .035))
    place = impact - (.009 + radius)*normal + shift*along
    return place, turn


def cup_offset(rgb, pad):
    """Estimate residual tracking error from the top of an inverted cup."""
    crop = rgb[215:386, 227:413]
    r, g, b = crop.astype(np.int16).transpose(2, 0, 1)
    warm = ((r-g > 37) & (r > 1.7*g) & (r > 1.5*b) & (r > 73))
    warm |= (r-b > 119) & (r > 1.35*g)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.), 22, 65)
    for mask in (warm.astype(np.uint8), edges):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if not (36 <= w <= 83 and .91*w <= h <= 1.47*w and
                    cv2.contourArea(c) > .54*w*h and y+h < 170):
                continue
            depth = pad[2]+CAM_HEIGHT-(.055 if w > 54 else .050)
            dx = (x+w*.5-93)*depth/WRIST_F
            dy = .058-(y+h-w*.5-25)*depth/WRIST_F
            if abs(dx) < .041 and abs(dy) < .034:
                return np.array([dx, dy])
    return None


def main_ball(rgb, expected):
    # Search near the just-uncovered part of the disk. The foreground
    # bottle and cups have much taller silhouettes than the sphere.
    crop = rgb[284:368, 404:558]
    hi, lo = crop.max(2), crop.min(2)
    best, result = 2.3, None
    for k, mask in enumerate((hi < 52, lo > 166, hi-lo > 35)):
        for x, y, w, h, n, uv in components(mask):
            if not (10 <= w <= 19 and 4 <= h <= 20 and n > .43*w*h):
                continue
            # Even on a pale ball the lower cap casts a dark silhouette.
            # The bottom also includes a small strip of contact shadow.
            if k == 0:
                if n < 48 or h > 1.46*w or h < .31*w:
                    continue
                u, v = x + w*.5, y + h - .65*w
            else:
                if not .70 < h/w < 1.36:
                    continue
                u, v = uv
            pos = unproject(u+404, v+284, DECK+BALL_RADIUS)
            d = np.linalg.norm(pos-expected)
            if np.linalg.norm(pos-DISK) > .169 or d > .052:
                continue
            cost = d/.058 + abs(w-h)/22 + abs(w-14)/10 + k*.19
            if cost < best:
                best, result = cost, pos
    return result


def wrist_ball(rgb, pad, expected, locked):
    """Locate a sphere using the projected contour at the exposure time."""
    depth = pad[2] + CAM_HEIGHT - (DECK + BALL_RADIUS)
    if not .069 < depth < .235:
        return None
    # Perspective displaces the centre of the apparent ellipse away
    # from the optical axis. Its major axis is radial in the image.
    denom = depth*depth - BALL_RADIUS**2
    scale = denom / (WRIST_F * depth)
    radius = WRIST_F * BALL_RADIUS / math.sqrt(denom)
    forward = np.array([0., CAM_FORWARD])
    prior = (expected - pad[:2] - forward) * np.array([1., -1.]) / scale
    left, top, right, bottom = 188, 145, 452, 404
    if locked:
        margin = int(1.65*radius + 14)
        x0, y0 = np.rint(prior).astype(int) + [320, 240]
        left, right = max(left, x0-margin), min(right, x0+margin)
        top, bottom = max(top, y0-margin), min(bottom, y0+margin)
        if right-left < 20 or bottom-top < 20:
            return None
    origin = np.array([320.-left, 240.-top])
    crop = rgb[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.), 21, 53)
    colored = ((crop.max(2) - crop.min(2)) > 32).astype(np.uint8)
    best, center = 2.6, None
    for kind, mask in enumerate((edges, colored)):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if not (1.42*radius < w < 2.72*radius and
                    1.36*radius < h < 2.96*radius and .67 < w/h < 1.40):
                continue
            area = cv2.contourArea(c) / (w*h)
            if area < .50 or (top+y+h > 330 and (left+x < 249 or left+x+w > 391)):
                continue
            uv = np.array([x+w*.5, y+h*.5]) - origin
            dist = np.linalg.norm(uv-prior)*scale
            if dist > (.019 if locked else .067):
                continue
            diam = 2*radius*np.sqrt(1.+(uv/WRIST_F)**2)
            err = np.abs(np.array([w,h])/diam-1.).sum()
            cost = dist/.039 + 1.7*err + abs(area-.77) + .29*kind
            if cost < best:
                best, center = cost, uv

    if center is None:
        if not locked:
            return None
        center = prior.copy()
    # Fit the rim, including partial arcs as the hand occludes the lower
    # part of the ball. A colour threshold alone can trim off dark shading.
    y, x = np.nonzero(edges)
    points = np.column_stack((x+.5, y+.5)) - origin
    close = np.max(np.abs(points-center), axis=1) < radius*1.65
    points = points[close]
    for band in (.32, .24, .17, .115):
        delta = points-center
        direction = center * (scale / math.sqrt(denom))
        radial = delta @ direction
        factor = 1. + direction @ direction
        dist = np.sqrt(np.maximum(.01, (delta*delta).sum(1) - radial**2/factor))
        use = np.abs(dist-radius) < max(2.1, band*radius)
        if use.sum() < radius*1.8:
            break
        jac = (delta[use] - (radial[use]/factor)[:, None]*direction) / dist[use,None]
        gram = jac.T @ jac
        if np.linalg.det(gram) < .08 * use.sum()**2:
            break
        correction = np.linalg.solve(gram, jac.T @ (dist[use]-radius))
        center += np.clip(correction, -5., 5.)
    else:
        if np.linalg.norm(center-prior)*scale < (.016 if locked else .070):
            return pad[:2] + forward + center * np.array([scale, -scale])
    return None


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.plan = None
        self.last_trace = {"phase": "start", "tcp": [0., 0., 0.]}
        self.history = deque(maxlen=12)
        self.previous = None
        self.correction = np.zeros((2, 2))
        self.removed = [False, False]
        self.loaded = False
        self.now = self.image_t = self.ball_t = 0.
        self.wrist_seen = -100.
        self.rim_history = deque(maxlen=16)
        self.source = 0
        self.pos = self.pad = self.q = self.image_pad = None
        self.yaw = self.width = 0.
        self.main = self.wrist = None
        self.ball = None
        self.ball_v = np.zeros(2)
        self.held_radius = BALL_RADIUS
        self.tracking = False
        self.watch_cup = -1
        self.pad_bias = None
        self.ramp_x, self.exit_y, self.goal = .400, -.354, None
        self.board = None
        self.grasp_z = .025

    def __call__(self, obs):
        if obs.get("first", False):
            self.reset()
        self.now = float(obs["state_sim_time_s"])
        self.image_t = float(obs["image_sim_time_s"])
        state = np.asarray(obs["state"], dtype=float)
        self.q = state[:7]
        self.width = state[7]
        tcp, _, _ = fk(self.q)
        if self.pad_bias is None:
            # Measure the API's TCP convention at a known arm configuration.
            ref, rot, _ = fk(vertical([.50, .30, .15], ACROSS))
            self.pad_bias = np.dot(np.asarray(ref)-[.50, .30, .15], rot[:, 2])
        self.pad = np.array(tcp, dtype=float)
        self.pad[2] += self.pad_bias
        self.history.append((self.now, self.pad.copy()))
        # Interpolate the camera pose at exposure, including when the image
        # and joint samples are separated by half a control interval.
        self.image_pad = self.pad
        later, p1 = self.history[-1]
        for earlier, p0 in reversed(self.history):
            if earlier <= self.image_t and earlier < later:
                f = min(1., (self.image_t-earlier)/(later-earlier))
                self.image_pad = p0 + f*(p1-p0)
                break
            self.image_pad = p0
            later, p1 = earlier, p0
        self.main = np.asarray(obs["main_rgb"])
        self.wrist = np.asarray(obs["wrist_rgb"])
        if self.board is None:
            self.board = board_pose(self.main)
            self.ramp_x, self.exit_y, self.goal = layout(self.main)
        if self.watch_cup >= 0:
            self._observe_cup(self.watch_cup)
        if self.tracking:
            self._observe_ball()
        if self.plan is None:
            self.plan = self._sequence()
        name, goal, grip = next(self.plan)
        if self.previous is None:
            self.previous = self.q.copy()
        step = goal - self.q
        cmd = self.q + step / max(1., np.max(np.abs(step))/.145)
        cmd = self.previous + np.clip(cmd-self.previous, -.135, .135)
        cmd = np.clip(cmd, self.q-.24, self.q+.24)
        cmd = np.clip(cmd, Q_LO_SAFE, Q_HI_SAFE)
        self.previous = cmd
        self.last_trace = {"phase": name, "tcp": [float(x) for x in tcp]}
        return {"actions": [cmd.tolist()+[float(np.clip(grip, 0., .08))]],
                "model_inference_s": 0.0}

    def _observe_cup(self, which):
        predicted = orbit(which, self.image_t)
        crop = self.main[280:368, 405:555]
        if which:
            r, g, b = crop.astype(np.int16).transpose(2, 0, 1)
            mask = (r > 2*g) & (r > 2*b) & (r > 80)
        else:
            mask = crop.min(2) > 201
        for x, y, w, h, n, uv in components(mask):
            if which:
                if not (22 <= w <= 32 and 26 <= h <= 37 and n > 430):
                    continue
                z = .017
            else:
                if not (13 <= w <= 22 and 5 <= h <= 11 and n >= 59):
                    continue
                z = .0497
            delta = unproject(uv[0]+405, uv[1]+280, z)-predicted
            if np.linalg.norm(delta-self.correction[which]) < .014:
                self.correction[which] += .15*(delta-self.correction[which])
                break

    def _cup(self, which, t):
        return orbit(which, t) + self.correction[which]

    def _update_ball(self, pos, stamp, weight):
        if self.ball is not None:
            dt = stamp-self.ball_t
            if dt <= 0:
                return
            diff = pos-self._predict(stamp)
            if np.linalg.norm(diff) > .038:
                return
            pos = self._predict(stamp) + weight*diff
            self.ball_v += .10*weight*diff/max(.08, dt)
            self.ball_v *= min(1., .032/max(1e-6, np.linalg.norm(self.ball_v)))
        self.ball = pos
        self.ball_t = stamp

    def _predict(self, t):
        return self.ball + self.ball_v * min(2.5, t-self.ball_t)

    def _observe_ball(self):
        if self.ball is None:
            expect = self._cup(self.source, self.image_t)
        else:
            expect = self._predict(self.image_t)
        if np.linalg.norm(self.image_pad[:2]-expect) < .064 and self.width > .069:
            locked = self.image_t-self.wrist_seen < 1.5
            pos = wrist_ball(self.wrist, self.image_pad, expect, locked)
            if pos is not None and np.linalg.norm(pos-DISK) < .174:
                if self.image_t - self.wrist_seen > 2.:
                    self.rim_history.clear()
                if not locked:
                    self.ball, self.ball_t = pos, self.image_t
                else:
                    weight = .56 if self.image_t-self.wrist_seen < .3 else .86
                    self._update_ball(pos, self.image_t, weight)
                if self.image_t > self.wrist_seen:
                    self.rim_history.append((self.image_t, pos))
                    # Estimate rolling velocity over a longer baseline than
                    # one exposure, even when some contours were missing.
                    t0, p0 = self.rim_history[0]
                    dt = self.image_t - t0
                    if dt > .6:
                        v = (pos-p0)/dt
                        if np.linalg.norm(v) < .024:
                            self.ball_v += .35*(v-self.ball_v)
                self.wrist_seen = self.image_t
                return
        if (self.image_t-self.wrist_seen > .3 and self.image_pad[2] > .09
                and np.linalg.norm(self.image_pad[:2]-expect) > .08):
            found = main_ball(self.main, expect)
            if found is not None:
                self._update_ball(found, self.image_t, .22)

    def _move(self, name, target, grip, speed=.35, yaw=ACROSS, dwell=0,
              tolerance=.003, duration=0., dynamic=False):
        start = self.pos.copy()
        old_yaw = self.yaw
        dest = target() if dynamic else np.array(target, dtype=float)
        travel = max(np.linalg.norm(dest-start)/speed, abs(yaw-old_yaw)/1.45, duration)
        steps = max(1, math.ceil((travel+min(.19, travel))/.05))
        ramp = min(4, steps//2)
        weights = np.minimum(np.arange(steps)+.5, steps-.5-np.arange(steps))
        weights = np.minimum(weights, max(1, ramp))
        for progress in np.cumsum(weights)/np.sum(weights):
            if dynamic:
                dest = target()
            self.pos = start + progress*(dest-start)
            self.yaw = old_yaw + progress*(yaw-old_yaw)
            yield name, vertical(self.pos, self.yaw), grip
        for i in range(10 if dynamic else 13):
            if dynamic:
                self.pos = target()
            q = vertical(self.pos, yaw)
            if np.linalg.norm(self.pos-self.pad) < tolerance and np.max(abs(self.q-q)) < .035:
                break
            yield name, q, grip
        for i in range(dwell):
            if dynamic:
                self.pos = target()
            yield name, vertical(self.pos, yaw), grip

    def _hold(self, name, grip, ticks, target=None):
        for i in range(ticks):
            if target is not None:
                self.pos = target()
            yield name, vertical(self.pos, self.yaw), grip

    def _uncover(self, which, attempt):
        self.watch_cup = which
        def follow(z):
            return lambda: xyz(self._cup(which, self.now+.18), z)
        yield from self._move("approach cup", follow(.131), .08, .46,
                              tolerance=.005, dynamic=True)
        self.watch_cup = -1
        residuals = []
        for _ in range(3):
            yield from self._hold("measure cup rim", .08, 1, follow(.131))
            delta = cup_offset(self.wrist, self.image_pad)
            if delta is not None:
                residuals.append(self.image_pad[:2] + delta - self._cup(which, self.image_t))
        if residuals:
            self.correction[which] += np.clip(np.median(residuals, axis=0), -.025, .025)
        elif self.correction[which, 0] < .004:
            self.correction[which, 0] = .009
        height = .025 if not attempt else .021
        yield from self._move("straddle cup", follow(height), .08, .18, dwell=2,
                              tolerance=.004, dynamic=True)
        yield from self._hold("grasp cup", 0., 6, follow(height))
        self.grasp_z = min(.035, self.pad[2])
        self.source = which
        self.ball = None
        self.ball_v = (self._cup(which, self.now+.5)-self._cup(which, self.now)) * 1.4
        self.wrist_seen = -100.
        pick = self.pos[:2].copy()
        yield from self._move("clear rim", xyz(pick, .105), 0., .17)
        if self.width < .019:
            yield from self._hold("open for retry", .08, 5)
            return
        self.tracking = not self.loaded
        pad = PADS[which]
        yield from self._move("carry cup", xyz(pad, .110), 0., .32)
        if self.width < .017:
            self.tracking = False
            yield from self._hold("release empty grasp", .08, 5)
            return
        yield from self._move("lower to pad", xyz(pad, max(height, self.grasp_z)-.033), 0., .17, dwell=2)
        yield from self._hold("release cup", .08, 5)
        self.removed[which] = True
        yield from self._move("leave pad", xyz(pad, .132), .08, .28)

    def _retrieve(self, which, force=False):
        self.source = which
        self.tracking = True
        def aim(z):
            def target():
                xy = (self._predict(self.now+.26) if self.ball is not None
                      else self._cup(which, self.now+.26))
                return xyz(xy, z)
            return target
        yield from self._move("inspect exposed disk", aim(.110), .08, .42, dwell=5, dynamic=True)
        if self.now-self.wrist_seen > .35 and not force and self.ball is None:
            self.tracking = False
            return False
        yield from self._move("centre ball", aim(.069), .08, .16, dwell=3, dynamic=True)
        if self.ball is None:
            self.ball = self._cup(which, self.now)
            self.ball_t = self.now
        z = .007
        yield from self._move("lower beside ball", aim(z), .08, .145, dwell=1, dynamic=True)
        self.tracking = False
        yield from self._hold("capture ball", 0., 2, aim(z))
        yield from self._hold("secure ball", 0., 4)
        lift = self.pos[:2].copy()
        yield from self._move("lift ball", xyz(lift, .088), 0., .145)
        if self.width < .011 or self.width > .051:
            yield from self._hold("clear fingers", .08, 5)
            retry = self.now-self.wrist_seen < 7.
            if retry:
                self.ball = lift
                self.ball_t = self.now
                self.wrist_seen = -100.
            else:
                self.ball = None
            return retry
        yield from self._move("clear platter", xyz(lift, .177), 0., .26)
        load_xy = np.array([self.ramp_x, self.exit_y+.300])
        yield from self._move("carry to ramp", xyz(load_xy, .177), 0., .35)
        if self.width < .010:
            yield from self._hold("open fingers", .08, 5)
            self.ball = None
            return
        yield from self._move("load behind gate", xyz(load_xy, .108), 0., .13, dwell=3)
        self.held_radius = float(np.clip(.5*self.width + .0004, .015, .021))
        yield from self._hold("release on ramp", .08, 8)
        self.loaded = True
        yield from self._move("clear ramp", xyz(load_xy, .265), .08, .28)

    def _board(self):
        base, angle, half = self.board
        place, turn = deflector_pose(self.ramp_x, self.exit_y, self.goal,
                                     half, self.held_radius)
        yield from self._move("pass over gate", [.46, -.21, .272], .08, .48,
                              angle, tolerance=.008)
        yield from self._move("approach board", xyz(base, .18), .08, .48,
                              angle, dwell=2)
        base, angle = refine_board(self.wrist, self.image_pad, base, angle, half)
        for attempt in range(2):
            if self.now > (78. if attempt else 80.):
                break
            # Pinch the two handle posts together, or the crossbar on retry.
            y0 = angle-attempt*ACROSS
            y1 = turn-attempt*ACROSS
            h = .086
            if attempt:
                yield from self._move("turn above handle", xyz(base, .168), .08, .3, y0)
            yield from self._move("align board grasp", xyz(base, h), .08, .14, y0, 3)
            if self.pad[2] > h+.011:
                yield from self._move("back off handle", xyz(base, .18), .08, .21, y0)
                continue
            yield from self._hold("grasp board", 0., 6)
            yield from self._move("lift board", xyz(base, h+.037), 0., .12, y0,
                                  tolerance=.005)
            if self.width < .005:
                yield from self._hold("free board grasp", .08, 5)
                yield from self._move("clear handle", xyz(base, .18), .08, .21, y0)
                continue
            yield from self._move("turn deflector", xyz(place, h+.037), 0., .204, y1,
                                  duration=max(.96, abs(y1-y0)/.90), tolerance=.004)
            yield from self._move("seat board feet", xyz(place, h+.0015), 0., .077, y1, 4)
            yield from self._hold("release board", .08, 6)
            yield from self._move("clear board", xyz(place, .208), .08, .23, y1)
            break
        yield from self._move("withdraw", [.47, -.26, .278], .08, .40, .38)
        yield from self._move("observe gate", [.46, .04, .32], .08, .40, 0.)

    def _sequence(self):
        self.watch_cup = 0
        start = self.q.copy()
        self.yaw = ACROSS
        for i in range(1, 28):
            t = i/27
            self.pos = xyz(self._cup(0, self.now+.08), .145)
            goal = vertical(self.pos, ACROSS)
            yield "turn toward platter", start+(goal-start)*t*t*(3-2*t), .08
        for which in (0, 1):
            for attempt in range(2):
                yield from self._uncover(which, attempt)
                if self.removed[which]:
                    break
            if self.removed[which] and not self.loaded:
                for attempt in range(2):
                    retry = yield from self._retrieve(which, force=(which == 1 and attempt == 0))
                    if not retry or self.now > 54.:
                        break
        if not self.loaded:
            for which in (0, 1):
                if not self.removed[which]:
                    continue
                self.ball = None
                self.wrist_seen = -100.
                self.ball_v = orbit(which, self.now+1)-orbit(which, self.now)
                yield from self._retrieve(which)
                if self.loaded:
                    break
        self.tracking = False
        yield from self._board()
        while True:
            yield "wait for ball to settle", vertical(self.pos, self.yaw), .08
