"""Visual interception of rolling balls with a downward-facing Panda hand."""

import math

import cv2
import numpy as np

from franka_rsi.rsi.v13_ruabench_multitask.kinematics import (
    Q_HI_SAFE, Q_LO_SAFE, fk,
)


# All positions are in the base frame. The gripper reference is between pads.
OPEN = .080
BALL_Z = -.034
RAD = .018
WATCH = .030
PICK = -.038
STATION = -.329
BRAKE = .234
LIFT = .264
MAIN_F = 240. / math.tan(math.radians(21.))
WRIST_F = 240. / math.tan(math.radians(55.))
EYE = np.array([.058, 0., -.0794])
SERVO = np.array([.326, .324, .318, .321, .326, .322, .324])


def _ease(s, edge=.20):
    """Integrated trapezoidal speed profile with unit displacement."""
    s = min(1., max(0., s))
    if s < edge:
        return s*s / (2.*edge*(1.-edge))
    if s > 1.-edge:
        return 1. - (1.-s)**2 / (2.*edge*(1.-edge))
    return (s - .5*edge)/(1.-edge)


def _down(x, y, z, yaw):
    """Closed-form IK for the radial elbow plane and a vertical tool axis."""
    r = math.hypot(x, y) - .088
    h = z + .2104 - .333
    a, b = math.hypot(.316, .0825), math.hypot(.384, .0825)
    bend = math.acos(max(-1., min(1., (r*r + h*h - a*a - b*b)/(2.*a*b))))
    shoulder = (math.atan2(r, h) - math.atan2(b*math.sin(bend), a+b*math.cos(bend))
                - math.atan2(.0825, .316))
    elbow = -bend - math.atan2(.0825, .316) - math.atan2(.0825, .384)
    base = math.atan2(y, x)
    return np.array([base, shoulder, 0., elbow, 0., shoulder-elbow,
                     base + math.pi/4 - yaw])


def _plane(u, v, height=BALL_Z):
    k = (v-239.5)/MAIN_F
    d = (.698-height)/(1. + 3.*k)
    return np.array([1.91 - d*(3.-k), (u-319.5)*d*math.sqrt(10.)/MAIN_F])


def _basket(rgb):
    """Locate both long rims before the arm crosses the view."""
    strip = rgb[249:292, 127:278].astype(np.int16)
    edge = np.max(np.abs(np.diff(strip, axis=0)), axis=2) > 20
    counts = edge.sum(axis=1)
    rear = np.arange(250, 266)
    gap = np.arange(21, 27)
    front = rear[:, None] + gap
    support = np.minimum(counts[rear-250, None], counts[front-250])
    score = support - 3.*np.abs(gap-24)
    i, j = np.unravel_index(score.argmax(), score.shape)
    nominal = np.array([.252, -.308])
    if support[i, j] < 62:
        return nominal
    pts = []
    for v in (rear[i], front[i, j]):
        u = 127 + np.median(np.flatnonzero(edge[v-250]))
        pts.append(_plane(u, v-.5, .063))
    # Rim height differs slightly between baskets, so use a conservative
    # depth correction. The lateral coordinate is better constrained.
    center = .5*(pts[0]+pts[1])
    return nominal + np.clip((center-nominal)*[.50, .85], -.028, .028)


def _launcher(rgb):
    """Fit the transverse lip of the rotating launcher, in the table plane."""
    # The white top ends at a darker bevel. Fit the edge robustly since the
    # hand can appear just to its right and the two corners are rounded.
    roi = rgb[310:365, 38:150, 1]
    j = np.argmax(roi < 205, axis=1)
    i = np.flatnonzero((j > 1) & (j < 110))
    if i.size < 20:
        return None
    dark = roi[i, j[i]].astype(float)
    light = roi[i, j[i]-1].astype(float)
    u = 38. + j[i] - (205. - dark)/(light - dark)
    v = i.astype(float) - 20.
    dv = v[:, None] - v
    du = u[:, None] - u
    use = np.abs(dv) >= 12
    slope = np.median(du[use] / dv[use])
    intercept = np.median(u - slope*v)
    for tol in (3., 1.45):
        good = np.abs(u - intercept - slope*v) < tol
        if good.sum() < 18:
            return None
        x, y = v[good], u[good]
        dx = x - x.mean()
        slope = (dx @ y) / (dx @ dx)
        intercept = y.mean() - slope*x.mean()
    p = _plane(intercept - 10*slope, 320., .020)
    q = _plane(intercept + 10*slope, 340., .020)
    m = -(q[1]-p[1])/(q[0]-p[0])
    if abs(m) > .42 or not -.635 < p[1] < -.42:
        return None
    # Roll direction (m,1) is normal to the lip. Estimate the pivot from
    # the front end of the lip and its measured offset from the launch line.
    end = _plane(0., 330.+x[-1], .020)[0]
    pivot = end - (.101 + .045*m) / math.hypot(1., m)
    if not .435 < pivot < .675:
        return None
    y0 = p[1] + m*(p[0]-pivot) - .125
    return np.array([pivot, y0, m])


def _main_balls(rgb, background, recovery):
    """Small moving components on the table. Color is independent of order."""
    left, right = (162, 543) if recovery else (76, 264)
    top, bottom = 296, 405
    rgb = rgb[top:bottom, left:right].astype(np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    bg = background[top:bottom, left:right]
    green = (g-b > 22) & (r < g+9) & (b < bg[:, :, 2]-18)
    changed = g < bg[:, :, 1]-23
    masks = (green, (g < 139) & changed, (g < 193) & changed, (g < 218) & changed)
    for level, mask in enumerate(masks):
        color = min(level, 2)
        n, labels, boxes, centers = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8))
        for i in range(1, n):
            x, y, w, h, a = boxes[i]
            if (x <= 0 or y <= 0 or x+w >= right-left or y+h >= bottom-top
                    or not (10 <= w <= 23 and 10 <= h <= 23 and 83 < a < 362)
                    or min(w, h) < .67*max(w, h) or a < .50*w*h):
                continue
            if color:
                cut = np.s_[y:y+h, x:x+w]
                blob = labels[cut] == i
                brown = np.count_nonzero((r[cut]-g[cut] > 6) & blob)
                if color == 1 and brown < .24*a:
                    continue
                if color == 2 and (brown >= .32*a or np.sum(green[cut]) > 24):
                    continue
            u, v = centers[i]
            if level == 3:
                # A pale ball can partly disappear behind the tall can.
                # In this case use the box midpoint with lower confidence.
                xy = _plane(left+x+.5*(w-1), top+y+.5*(h-1)-.42)
                yield xy, color, (.006, .004), .27
            else:
                xy = _plane(u+left, v+top+(.04, -.10, -.80)[color])
                yield xy, color, (.0044, .0025), .12


def _wrist_balls(rgb, pose, predicted, uncertainty):
    """Locate balls by comparing contours to the projected sphere ellipse."""
    p, rot = pose
    eye = p + rot @ EYE
    depth = eye[2] - BALL_Z
    if not .087 < depth < .218 or rot[2, 2] > -.992:
        return
    rel = rot.T @ (np.array([*predicted, BALL_Z]) - eye)
    if rel[2] < .06:
        return
    scale = WRIST_F*rel[2]/(rel[2]**2-RAD**2)
    center = 319.5 + scale*rel[1]
    half = min(320., (uncertainty + .055)*scale)
    left, right = max(8, int(center-half)), min(632, int(center+half))
    if right-left < 40:
        return
    top, bottom = 66, 403
    roi = rgb[top:bottom, left:right]
    r, g, b = roi.transpose(2, 0, 1)
    green = g.astype(np.int16)-b > 32
    red = r.astype(np.int16)-g > 4
    # White balls move in and out of the shadow of the palm.
    level = int(min(181., max(97., 126.+p[2]*1090.)))
    masks = (green, (g < 142) & red, g < level, g < level-20,
             g < level+16, g < level+31)
    diam = 2.*RAD*WRIST_F / math.sqrt(depth**2-RAD**2)
    for k, mask in enumerate(masks):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if (x <= 0 or y <= 0 or x+w >= right-left or y+h >= bottom-top
                    or min(w, h) < .71*diam or max(w, h) > 2.12*diam):
                continue
            a = cv2.contourArea(c)
            if a < .55*w*h or len(c) < 16:
                continue
            (cx, cy), axes, _ = cv2.fitEllipse(c)
            u, v = cx+left, cy+top
            lo, hi = sorted(axes)
            major = diam*math.sqrt(1. + ((u-319.5)**2+(v-239.5)**2)/WRIST_F**2)
            shape = abs(lo/diam-1.) + abs(hi/major-1.)
            if shape > .33 or abs(a/(lo*hi) - math.pi/4) > .13:
                continue
            color = min(k, 2)
            if k >= 2:
                cy, cx = int(cy), int(cx)
                core = np.s_[cy-5:cy+6, cx-5:cx+6]
                if np.mean(green[core]) > .30:
                    continue
                if np.mean(red[core]) > .46 or np.mean(g[core]) < 32:
                    color = 1
            # Invert perspective at ball centre height, correcting the
            # offset between the centre of a sphere and that of its ellipse.
            f = (1. - (RAD/depth)**2)/WRIST_F
            ray = rot @ np.array([(239.5-v)*f, (u-319.5)*f, 1.])
            xy = eye[:2] - (depth/ray[2])*ray[:2]
            noise = (.0022, .0019) if color == 2 else (.00165, .0015)
            if math.hypot(*(xy-p[:2])) > .082:
                noise = (.0032, .0035)
            yield xy, color, noise, shape


def _line(t, z, sd, offset, offset_sd, vel, vel_sd):
    """Fit offset and speed with independent priors and robust weights."""
    w = 1./(sd*sd)
    for iteration in range(2):
        aa = w.sum() + 1./offset_sd**2
        ab = w @ t
        bb = w @ (t*t) + 1./vel_sd**2
        f = w @ z + offset/offset_sd**2
        g = w @ (z*t) + vel/vel_sd**2
        b = (aa*g - ab*f)/(aa*bb - ab*ab)
        a = (f - ab*b)/aa
        if iteration == 0:
            w *= np.minimum(1., 2.2*sd/np.maximum(.0001, np.abs(z-a-b*t)))
    return a, b


class _Track:
    """Estimate the rolling path from the launcher, then from the ball itself."""

    def __init__(self, epoch, aim):
        self.epoch = epoch
        self.pivot, self.origin, self.slope = aim
        self.m0 = self.slope
        self.yaw = -math.atan(self.slope)
        self.samples = []
        self.votes = np.zeros(3)
        self.wrists = 0
        self.retry = False
        self.accel = -.0065
        self.speed = .282
        self.y = self.origin+self.speed+.00325
        self.x = self.pivot+.8*self.speed*self.slope
        self.station = STATION
        self.close_y = -.165

    def point(self, stamp):
        dt = stamp - self.epoch
        dy = dt*(self.speed+.5*self.accel*dt)
        return np.array([self.x+self.slope*dy, self.y+dy])

    def _fit(self):
        data = np.array(self.samples[-22:])
        t = data[:, 0]-self.epoch
        x, y, sx, sy = data[:, 1:].T
        if self.retry:
            a, speed = _line(t, y, sy, self.origin, .070, self.v0, .18)
            self.speed = min(.43, max(.025, speed))
            self.y = a
            xref, xsd, slope_sd = self.pivot, .070, .52
        else:
            # Near t=-1 the ball starts rolling inside the launcher. At
            # t=-.8 it passes close to the measured rotation centre.
            a, speed = _line(t+1., y-.5*self.accel*t*t, sy,
                             self.origin-.5*self.accel, .016, .282, .064)
            self.speed = min(.437, max(.152, speed))
            self.y = a+self.speed
            xref, xsd, slope_sd = self.pivot, .012, .043
        anchor_y = self.y if self.retry else self.y-.8*self.speed+.32*self.accel
        a, m = _line(y-anchor_y, x, np.hypot(sx, self.slope*sy),
                     xref, xsd, self.m0, slope_sd)
        limit = 1.6 if self.retry else .45
        self.slope = max(-limit, min(limit, m))
        self.x = a + self.slope*(self.y-anchor_y)
        if not self.retry:
            # Leave enough runway to match speed before lowering the pads.
            # Take steep outward trajectories earlier to keep the stop near
            # the centre of the arm's reachable region.
            span = .54 + .105*max(0., 1.-abs(self.slope)/.24)
            target = self.station + span*self.speed
            self.close_y = min(-.100, max(-.227, target))

    def observe(self, obs, stamp, pose, background):
        pred = self.point(stamp)
        if self.samples:
            age = stamp-self.samples[-1][0]
            gate = np.array([.012, .015] if self.wrists >= 3 else [.022, .030])
            gate += min(.064, age*(.057 if self.wrists >= 3 else .116))
            if self.retry and len(self.samples) < 4:
                gate += .04
        else:
            gate = np.array([.135, .155] if self.retry else [.085, .166])
        best, cost = None, 1.e6
        for wrist in (True, False):
            if wrist:
                if pose is None:
                    continue
                candidates = _wrist_balls(obs['wrist_rgb'], pose, pred, gate[1])
            else:
                if not self.retry and self.wrists >= 3 and pred[1] > -.262:
                    continue
                candidates = _main_balls(obs['main_rgb'], background, self.retry)
            for xy, color, sd, shape in candidates:
                if not self.retry:
                    if not (-.511 < xy[1] < -.059 and .334 < xy[0] < .763):
                        continue
                    if not self.samples:
                        elapsed = stamp-self.epoch+1.
                        if not (self.origin+.148*elapsed-.036 < xy[1]
                                < self.origin+.446*elapsed+.032):
                            continue
                        if abs(xy[0]-pred[0]-self.slope*(xy[1]-pred[1])) > .054:
                            continue
                err = np.abs(xy-pred)/gate
                if max(err) > 1.:
                    continue
                if self.samples and len(self.samples) < 3 and not self.retry:
                    dt = stamp-self.samples[-1][0]
                    dy = xy[1]-self.samples[-1][2]
                    if not .135*dt-.006 < dy < .455*dt+.006:
                        continue
                mismatch = self.votes[color] < .5*self.votes.max()
                score = .42*(err @ err) + shape + .22*mismatch + (.0 if wrist else .112)
                if score < cost:
                    cost = score
                    best = xy, color, sd, wrist
        if best is None:
            if len(self.samples) == 1 and stamp-self.samples[0][0] > .24:
                self.samples.clear()
                self.votes[:] = 0.
                self.wrists = 0
                self.slope = self.m0
                if self.retry:
                    self.speed = self.v0
                    self.x, self.y = self.pivot, self.origin
                else:
                    self.speed = .282
                    self.y = self.origin+self.speed+.00325
                    self.x = self.pivot+.8*self.speed*self.slope
            return
        xy, color, sd, wrist = best
        self.samples.append((stamp, *xy, *sd))
        self.wrists += int(wrist)
        self.votes[color] += 1.
        self._fit()

    def follow(self, stamp):
        x, y = self.point(stamp)
        delta = y-self.station
        span = .205*self.speed
        if delta < span:
            motion = max(0., delta+span)**2/(4.*span)
            x += self.slope*(motion-delta)
            y = self.station+motion
        remaining = (self.close_y-y)/self.speed
        down = _ease(1. - (remaining+.10)/.61, .29)
        z = WATCH + (PICK-WATCH)*down
        return _down(x, y, z, self.yaw)


class _Recovery(_Track):
    """A short re-acquisition window after a ball slips past the fingers."""

    def __init__(self, track, stamp, p):
        super().__init__(stamp, (*track.point(stamp), track.slope))
        self.retry = True
        self.x, self.y = self.pivot, self.origin
        self.accel = 0.
        self.speed = self.v0 = track.speed
        self.yaw = track.yaw
        self.votes = track.votes.copy()
        self.start = p.copy()
        self.pursue = None
        self.lower = None
        self.duration = .50

    def reachable(self, t):
        x, y = self.point(t)
        return (.31 < x < .72 and -.17 < y < .37 and math.hypot(x, y) < .733
                and (x > .418 or y > -.042) and (x < .680 or y > .086))

    def update(self, t, p):
        visible = len(self.samples) >= 3 and t-self.samples[-1][0] < .20
        if self.pursue is None:
            if visible and .04 < self.speed < .36 and self.reachable(t+.82):
                distance = np.linalg.norm(self.point(t+.40) - self.start[:2])
                if distance < .265:
                    self.pursue = t
                    self.duration = min(.65, max(.32, 2.45*distance))
            if self.pursue is None and t-self.epoch > .65:
                return 'skip'
        if self.pursue is not None:
            if not self.reachable(t+.30):
                return 'skip'
            error = np.linalg.norm(self.point(t)-p[:2])
            if (self.lower is None and visible and self.reachable(t+.80)
                    and error < .023 and t-self.pursue > self.duration-.09):
                self.lower = t
            if (self.lower is not None and t-self.lower >= .39
                    and error < .012 and p[2] < PICK+.009):
                return 'close'
        if t-self.epoch > 1.60:
            return 'skip'
        return 'seek'

    def follow(self, stamp):
        xy = self.start[:2]
        z = self.start[2] + (WATCH-self.start[2])*_ease((stamp-self.epoch)/.36)
        if self.pursue is not None:
            xy = xy + (self.point(stamp)-xy)*_ease((stamp-self.pursue)/self.duration)
        if self.lower is not None:
            z += (PICK-WATCH)*_ease((stamp-self.lower)/.46)
        return _down(*xy, z, self.yaw)


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.phase = 'approach'
        self.last_trace = {'phase': self.phase, 'tcp': [0., 0., 0.]}
        self.start = None
        self.now = 0.
        self.tick = .05
        self.last_image = -1.
        self.history = []
        self.commands = []
        self.lag = SERVO.copy()
        self.lag_num = np.zeros(7)
        self.lag_den = np.zeros(7)
        self.path = []
        self.background = None
        self.basket = None
        self.aim = np.array([.55, -.65, 0.])
        self.aim_history = []
        self.epoch = 4.
        self.track = None
        self.close_at = None
        self.release_at = None
        self.rise = 1.1
        self.drop = None
        self.slots = [(-.013, -.042), (-.013, .041), (.032, 0.)]
        self.delivered = 0

    def _calibrate(self, q):
        t, old = self.history[-1]
        dt = self.now-t
        if not .039 < dt < .116:
            return
        self.tick = dt
        if not .6 < self.now < 2.38:
            return
        # Measure the effective joint response on the initial free motion.
        stamp, u = min(self.commands, key=lambda item: abs(item[0] - t + .10))
        if abs(stamp - t + .10) > .011:
            return
        v = (q-old)/dt
        self.lag_num += v*(u-old+.10*v)
        self.lag_den += v*v
        prior = SERVO + .58*(dt-.10)
        estimate = (self.lag_num+.08*prior)/(self.lag_den+.08)
        self.lag = np.clip(estimate, prior-.044, prior+.043)

    def _pose_at(self, stamp):
        for i in range(len(self.history)-1, -1, -1):
            t, q = self.history[i]
            if abs(t-stamp) < .0001:
                return fk(q)[:2]
            if t < stamp and i+1 < len(self.history):
                t1, q1 = self.history[i+1]
                if t1-t < .16:
                    return fk(q + ((stamp-t)/(t1-t))*(q1-q))[:2]
        return None

    def _watch(self, z=WATCH):
        x, origin, slope = self.aim
        x += slope*(STATION-origin-.055)
        x = min(.672, max(.412, x))
        return _down(x, STATION, z, -math.atan(slope))

    def _aim_at_lane(self, rgb):
        a = _launcher(rgb)
        if a is None:
            return
        self.aim_history.append(a)
        self.aim_history = self.aim_history[-5:]
        pivot, origin = np.median(np.array(self.aim_history)[:, :2], axis=0)
        slope = np.median(np.array(self.aim_history)[-3:, 2])
        target = np.array([pivot, origin, slope])
        if len(self.aim_history) == 1:
            self.aim = target
        else:
            self.aim += np.clip(.70*(target-self.aim), [-.008, -.010, -.036],
                                 [.008, .010, .036])

    def _path_at(self, t):
        start, q = self.path[0]
        for end, goal in self.path[1:]:
            if t <= end:
                return q + _ease((t-start)/(end-start))*(goal-q)
            start, q = end, goal
        return q

    def _grasp_at(self, t):
        r = self.track
        d = t-self.close_at
        if d <= BRAKE:
            return r.follow(t)
        # Continue rolling with the ball through actual pad contact. Brake
        # tangentially before the free-space traverse begins.
        s = min(.24, d-BRAKE)
        xy = r.point(self.close_at + BRAKE + s*(1.-s/.48))
        z = PICK + (.150-PICK)*_ease((d-LIFT)/self.rise, .18)
        return _down(*xy, z, r.yaw)

    def _reference(self, t):
        if self.phase in ('follow', 'recover'):
            return self.track.follow(t)
        if self.phase in ('close', 'lift'):
            return self._grasp_at(t)
        return self._path_at(t)

    def _command(self, q):
        # Invert the sampled position servo with a delayed command onset.
        h = self.tick
        a = self._reference(self.now+.10)
        b = self._reference(self.now+.10+h)
        u = a + ((self.lag-.10)/h)*(b-a)
        u += .32*np.clip(self._reference(self.now)-q, -.038, .038)
        if self.commands:
            last = self.commands[-1][1]
            u = np.clip(u, last-.215, last+.215)
        u = np.clip(u, q-.244, q+.244)
        return np.clip(u, Q_LO_SAFE, Q_HI_SAFE)

    def _carry(self):
        q = self._grasp_at(self.now)
        # Separate the landing spots inside the basket so a falling ball
        # does not bounce off the one just delivered.
        if self.delivered == 1 and q[3] > -1.95:
            # With the elbow extended, save time for the next launch by
            # using the landing spot requiring less elbow flexion first.
            self.slots[1:] = [(.032, 0.), (-.013, .041)]
        slot = self.basket + self.slots[self.delivered]
        self.drop = np.array([*slot, .102])
        goal = _down(*self.drop, self.track.yaw)
        duration = max(1.08, 1.88*np.max(np.abs(goal-q)))
        self.phase = 'carry'
        self.path = [(self.now, q), (self.now+duration, goal)]

    def _return(self, q, p):
        yaw = self.track.yaw if self.track is not None else -math.atan(self.aim[2])
        high = _down(p[0], p[1], .163, yaw)
        up = max(.52, 1.95*np.max(np.abs(high-q)))
        t = self.now+up
        self.path = [(self.now, q), (t, high)]
        self.track = None
        self.close_at = None
        if self.delivered >= 3:
            self.phase = 'clear'
            self.path.append((t+1.82, _down(.465, -.065, .238, 0.)))
            return
        self.phase = 'return'
        self.epoch += 10.
        self.aim_history = []
        self.aim[2] = 0.
        goal = self._watch(.145)
        cross = max(1.30, 1.91*np.max(np.abs(goal-high)))
        self.path.extend([(t+cross, goal), (t+cross+1.11, self._watch())])

    def _intercept(self, obs, stamp, fresh, q, p):
        r, t = self.track, self.now
        if fresh:
            r.observe(obs, stamp, self._pose_at(stamp), self.background)
        if r.retry:
            decision = r.update(t, p)
            if decision == 'skip':
                self._return(q, p)
                return
            ready = decision == 'close'
        else:
            if self.phase == 'acquire':
                if len(r.samples) >= 2:
                    self.phase = 'follow'
                elif t > self.epoch+1.32:
                    self._return(q, p)
                    return
                else:
                    return
            xy = r.point(t)
            if (xy[1] > r.close_y+.083 or t > self.epoch+2.55
                    or (xy[1] >= r.station and math.hypot(*r.point(t+.32)) > .764)):
                self._return(q, p)
                return
            due = xy[1] >= r.close_y-.5*self.tick*r.speed
            ready = (due and p[2] < PICK+.011 and np.linalg.norm(xy-p[:2]) < .013
                     and len(r.samples) >= 3)
        if ready:
            self.phase = 'close'
            self.close_at = t
            radius = math.hypot(*r.point(t+.354))
            self.rise = min(1.28, max(.96, 1.64-1.03*radius))

    def _plan(self, obs, q, p, width):
        t = self.now
        stamp = float(obs['image_sim_time_s'])-self.start
        fresh = stamp > self.last_image+.0001
        if fresh:
            self.last_image = stamp
        if self.phase in ('approach', 'return', 'watch'):
            if fresh and stamp <= self.epoch-.80:
                self._aim_at_lane(obs['main_rgb'])
            end = self.path[-1][0]
            self.path[-1] = (end, self._watch())
            if self.phase == 'return':
                self.path[-2] = (self.path[-2][0], self._watch(.145))
            if t >= end:
                self.phase = 'watch'
                if stamp >= self.epoch-.799:
                    self.track = _Track(self.epoch, self.aim)
                    self.phase = 'acquire'
        if self.phase in ('acquire', 'follow', 'recover'):
            self._intercept(obs, stamp, fresh, q, p)
        if self.phase in ('close', 'lift'):
            d = t-self.close_at
            if d < .09:
                return .023
            if d > BRAKE:
                self.phase = 'lift'
            if d >= .39 and width < .010:
                if d < .77 and not self.track.retry:
                    self.track = _Recovery(self.track, t, p)
                    self.phase = 'recover'
                    self.close_at = None
                else:
                    self._return(q, p)
                return OPEN
            if d >= LIFT+self.rise-.024:
                if .019 < width < .051 and p[2] > .119:
                    self._carry()
                elif d > LIFT+self.rise+.32:
                    self._return(q, p)
                    return OPEN
            return 0.
        if self.phase == 'carry':
            elapsed = t-self.path[-1][0]
            if width < .011:
                self._return(q, p)
                return OPEN
            inside = (abs(p[0]-self.basket[0]) < .049 and abs(p[1]-self.basket[1]) < .072
                      and .089 < p[2] < .16)
            if (elapsed > .065 and inside
                    and (np.linalg.norm(p-self.drop) < .013 or elapsed > .40)):
                self.release_at = t
                self.phase = 'release'
                return OPEN
            return 0.
        if self.phase == 'release' and t-self.release_at > .38 and width > .065:
            self.delivered += 1
            self._return(q, p)
        return OPEN

    def __call__(self, obs):
        if obs.get('first', False):
            self.reset()
        state = np.asarray(obs['state'], dtype=float)
        q = state[:7].copy()
        stamp = float(obs['state_sim_time_s'])
        if self.start is None:
            self.start = stamp
            self.basket = _basket(obs['main_rgb'])
            self.background = obs['main_rgb'][:405, :543].astype(np.int16)
            self.path = [(0., q.copy()), (2.88, self._watch())]
        self.now = stamp-self.start
        if self.history:
            self._calibrate(q)
        self.history.append((self.now, q))
        self.history = self.history[-8:]
        p = np.asarray(fk(q)[0])
        width = self._plan(obs, q, p, float(state[7]))
        arm = self._command(q)
        self.commands.append((self.now, arm))
        self.commands = self.commands[-8:]
        self.last_trace = {'phase': self.phase, 'tcp': [float(v) for v in p]}
        return {'actions': [arm.tolist()+[float(width)]], 'model_inference_s': 0.0}
