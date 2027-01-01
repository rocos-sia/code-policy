"""Visual turntable servo with separate rigid cup and free ball trackers."""

import math

import cv2
import numpy as np
from franka_rsi.rsi.v13_ruabench_multitask.kinematics import (
    Q_LO_SAFE, Q_HI_SAFE, fk
)


CENTER = np.array([.590, 0.])
DECK = -.008
PAD = -.050
TABLE = -.054
F = 240 / math.tan(math.radians(21))
WF = 168.05
RADIUS = .018
BALL_Z = DECK + RADIUS


def norm(v):
    return np.linalg.norm(v)


def limited(v, bound):
    return v * min(1., bound / max(1.e-9, norm(v)))


def xyz(p, h):
    return np.array([p[0], p[1], h])


def back(u, v, z):
    a = (v - 239.5) / F
    d = (.698 - z) / (1 + 3*a)
    return np.array([1.91 - d*(3-a), (u-319.5)*math.sqrt(10)*d/F])


def vertical(p):
    # Planar arm branch, with the wrist counter-rotated to close along base Y.
    x, y, z = p
    r, h = math.hypot(x, y)-.088, z-.1226
    a, b = math.hypot(.316, .0825), math.hypot(.384, .0825)
    beta = math.acos(np.clip((r*r+h*h-a*a-b*b)/(2*a*b), -1, 1))
    shoulder = (math.atan2(r, h) - math.atan2(b*math.sin(beta), a+b*math.cos(beta))
                - math.atan2(.0825, .316))
    elbow = -beta-math.atan2(.0825, .316)-math.atan2(.0825, .384)
    base = math.atan2(y, x)
    return np.array([base, shoulder, 0., elbow, 0., shoulder-elbow, base+math.pi/4])


def turn(p, t0, t1):
    # Integrated rotation fitted to the cup tips in the stationary probe.
    def angle(t):
        return max(0., (.0004777*t + .05916)*t - .02462)
    a = angle(t1)-angle(t0)
    c, s = math.cos(a), math.sin(a)
    x, y = p-CENTER
    return CENTER + [c*x-s*y, s*x+c*y]


def blobs(mask, minimum):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w*h < minimum:
            continue
        m = cv2.moments(contour)
        area = m["m00"]
        if area > 0 and area+w+h-1 >= minimum:
            yield (x, y, w, h, area+w+h-1), (m["m10"]/area, m["m01"]/area)


def channels(im):
    return im.astype(np.int16).transpose(2, 0, 1)


def sand(im):
    r, g, b = channels(im)
    return (r > 182) & (r < 235) & (r-b > 42) & (r-b < 64) & (r-g > 10) & (r-g < 22)


def locate_pads(im):
    # Perspective skews the two ellipses in opposite directions. Match their
    # visible edges even when a small object covers the middle of a pad.
    mask = sand(im[275:400]).astype(np.float32)
    pads, blocked = [], []
    dy, dx = np.mgrid[-17:18, -37:38]
    for side in (1, -1):
        l, r = (370, 600) if side == 1 else (40, 270)
        best = -1.e8
        for w, h in [(23, 9.5), (24.5, 10.5), (26, 11.5), (28, 13)]:
            d = ((dx-side*.52*dy)/w)**2 + (dy/h)**2
            kernel = np.where(d < .7, .32, np.where(d < 1., 1., np.where(d < 1.4, -1.2, 0.)))
            corr = cv2.matchTemplate(mask[:, l:r], kernel.astype(np.float32), cv2.TM_CCORR)
            _, value, _, (x, y) = cv2.minMaxLoc(corr)
            if value > best:
                best, u, v = value, l+x+37, y+17
        pads.append(back(u, v+274.6, PAD))
        blocked.append(mask[v-5:v+5, u-9:u+10].mean() < .68)
    return np.array(pads), blocked


def locate_bowl(im):
    # Use the colored interior for a glazed bowl and the flared white rim
    # over a dark foot for the shallow ceramic bowl.
    crop = im[255:401, 70:570]
    r, g, b = channels(crop)
    teal = (g-r > 20) & (b-r > 18) & (g > 40) & (abs(b-g) < 15)
    best = 0
    center = None
    for (x, y, w, h, a), (u, v) in blobs(teal, 60):
        if 21 <= w <= 55 and 5 <= h <= 22 and a > best:
            best = a
            center = back(u+70.65, v+254.25, .005)
    if center is not None:
        return center
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    template = np.float32([
        [10, 11, 13, 14, 13, 14, 13, 14, 13, 14, 12, 11, 10],
        [10, 12, 13, 14, 13, 14, 13, 14, 14, 14, 13, 12, 11],
        [11, 13, 13, 13, 13, 14, 13, 14, 14, 13, 13, 13, 11],
        [11, 13, 13, 13, 14, 14, 13, 14, 14, 13, 13, 13, 11],
        [10, 10, 12, 13, 14, 14, 14, 14, 14, 14, 13, 10, 10],
        [10,  7,  4,  6,  9, 11, 11, 11, 10,  7,  4,  6, 10],
        [10,  7,  3,  1,  1,  2,  2,  2,  2,  1,  3,  5, 10],
        [10,  8,  5,  2,  1,  1,  1,  1,  1,  1,  2,  4, 10],
        [10,  9,  7,  5,  5,  4,  4,  4,  4,  4,  5,  6, 10]])
    best = -1.
    for w in (46, 52, 58, 64):
        h = round(.56*w)
        sim = cv2.matchTemplate(gray, cv2.resize(template, (w, h)), cv2.TM_CCOEFF_NORMED)
        _, val, _, (x, y) = cv2.minMaxLoc(sim)
        if val > best:
            best = val
            center = back(x+69.5+w/2, y+254.5+.255*h, -.007)
    return center


def yellow(r, g, b):
    return (r > 39) & (g > .775*r) & (g < 1.13*r) & (b < .57*g)


class Cup:
    def __init__(self, image, side):
        u = 371 if side == 1 else 268
        patch = image[331:345, u-6:u+7].reshape(-1, 3)
        r, g, b = np.median(patch, axis=0)
        if max(r, g, b)-min(r, g, b) < 24:
            self.kind, self.height, self.radius = 'ivory', .062, .023
        elif g > .73*r and g > 1.45*b:
            self.kind, self.height, self.radius = 'yellow', .068, .026
        elif r > 1.45*g and r > 1.45*b:
            if g > .13*r:
                self.kind, self.height, self.radius = 'orange', .073, .027
            else:
                self.kind, self.height, self.radius = 'red', .060, .026
        else:
            self.kind, self.height, self.radius = 'colored', .064, .026
        self.hue = float(cv2.cvtColor(image[331:345, u-6:u+7], cv2.COLOR_RGB2HSV)[:, :, 0].mean())
        self.p = CENTER + [0., .120*side]
        self.t = 0.
        self.parked = False
        self.searched = False
        self.held = self.done = False
        self.surface = DECK
        self.slip = None
        self.z = DECK + (.062 if self.kind == 'ivory' else self.height*.5)
        self.full_area = None
        loc = self.external(image, self.p, .04)
        if loc is not None:
            self.z += (self.p[0]-loc[0])*.51

    def mask(self, im, wrist):
        r, g, b = channels(im)
        if self.kind == 'ivory':
            return ((r > (198 if wrist else 210)) & (g > 189) & (r-b >= 9) &
                    (r-b <= 36) & (g-b >= 5) & (r-g <= 15))
        if self.kind == 'yellow':
            return yellow(r, g, b) | ((r > 185) & (g > .88*r) & (b < .72*g))
        if self.kind in ('red', 'orange'):
            return (r > 50) & (r > 1.48*g) & (r > 1.33*b)
        hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
        dh = abs(hsv[:, :, 0].astype(float)-self.hue)
        return (np.minimum(dh, 180-dh) < 13) & (hsv[:, :, 1] > 85)

    def external(self, im, guess, gate):
        ivory = self.kind == 'ivory'
        result = None
        for (x, y, w, h, a), (u, v) in blobs(self.mask(im[275:405, 216:424], False),
                                             38 if ivory else 340):
            if ivory:
                if not (11 <= w <= 26 and 4 <= h <= 14 and a < 225):
                    continue
            elif not (19 <= w <= 39 and 24 <= h <= 49 and a < 1420):
                continue
            if self.parked and self.full_area and a < self.full_area * .92:
                # The other cup may cut off the bottom of this silhouette.
                continue
            p = back(u+216, v+275, self.z)
            delta = norm(p-guess)
            radius = norm(p-CENTER)
            if not self.parked and .1 < norm(guess-CENTER) and abs(radius-.12) > .014:
                continue
            if delta < gate:
                gate, result = delta, p
                if self.full_area is None:
                    self.full_area = a
        return result

    def predict(self, t):
        return turn(self.p, self.t, t) if self.surface == DECK else self.p

    def update(self, im, t):
        if self.surface != DECK:
            return
        pred = self.predict(t)
        gate = min(.105, .025+.008*abs(t-self.t))
        if self.parked:
            gate = min(gate, .011+.006*abs(t-self.t))
        p = self.external(im, pred, gate)
        if p is None:
            return
        if not self.parked:
            p = CENTER + (p-CENTER)*(.12/max(norm(p-CENTER), .08))
        gain = .46 if t-self.t < .8 else .85
        if self.parked and t-self.t < .4:
            gain = .16
        self.p = pred + gain*(p-pred)
        self.t = t


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_trace = {"phase": "start", "tcp": [0., 0., 0.]}
        self.program = None
        self.q = self.pos = self.rot = self.eye = None
        self.main = self.wrist = None
        self.previous = self.point = None
        self.now = self.it = self.width = 0.
        self.interval = .1
        self.cups = []
        self.pads = self.blocked = self.bowl = None
        self.delivered = self.tracking = self.follow = False
        self.history = []
        self.ball = self.velocity = self.source = None
        self.ball_time = self.source_time = 0.
        self.hue = None
        self.wrist_time = -10.
        self.grasp_z = .028

    def __call__(self, obs):
        if obs.get("first", False) and self.program is not None:
            self.reset()
        state = np.asarray(obs["state"], dtype=float)
        t = float(obs["state_sim_time_s"])
        self.it = float(obs["image_sim_time_s"])
        self.main, self.wrist = obs["main_rgb"], obs["wrist_rgb"]
        q = state[:7]
        self.pos, rot, _ = fk(q)
        self.pos = np.asarray(self.pos)
        if self.q is None:
            self.previous = q.copy()
            self.rot = rot
            p = self.pos
            self.cups = [Cup(self.main, side) for side in (1, -1)]
            self.pads, self.blocked = locate_pads(self.main)
            self.bowl = locate_bowl(self.main)
            self.program = self.run()
        else:
            dt = max(.001, t-self.now)
            self.interval = .8*self.interval+.2*min(.12, dt)
            alpha = np.clip((t-self.it)/dt, 0., 1.)
            p, self.rot, _ = fk(q + alpha*(self.q-q))
        self.eye = p + self.rot @ np.array([.055, 0., -.0784])
        self.now, self.q, self.width = t, q, state[7]
        for cup in self.cups:
            if not cup.held and not cup.done and self.pos[2] > .096:
                cup.update(self.main, self.it)
        if self.tracking:
            self.observe_ball()
        phase, arm, width = next(self.program)
        low = np.maximum(Q_LO_SAFE, np.maximum(q-.235, self.previous-.235))
        high = np.minimum(Q_HI_SAFE, np.minimum(q+.235, self.previous+.235))
        self.previous = np.clip(arm, low, high)
        self.last_trace = {"phase": phase, "tcp": self.pos.tolist()}
        return {"actions": [self.previous.tolist()+[float(np.clip(width, 0., .08))]],
                "model_inference_s": 0.0}

    def drive(self, name, target, grip, speed=.21):
        # Compensate the lag to the arm setpoint while damping the arrival.
        if self.point is None:
            self.point = self.pos.copy()
        ahead = self.point-self.pos
        delta = 1.46*(target-self.pos) - .29*ahead
        request = self.pos + limited(delta, speed*.335)
        step = max(.009, speed*min(.16, self.interval*1.65))
        self.point = self.point + limited(request-self.point, step)
        self.point = self.pos + limited(self.point-self.pos, .127)
        arm = vertical(self.point)
        # Near full extension the elbow changes rapidly. Scale the whole
        # reach so that joint limiting doesn't tip the wrist into the cup.
        peak = np.max(np.abs(arm-self.q))
        if peak > .235:
            self.point = self.pos + (.222/peak)*(self.point-self.pos)
            arm = vertical(self.point)
        return name, arm, grip

    def move(self, name, goal, grip, speed=.22, tol=.005, wait=0., timeout=5.):
        start = self.now
        reached = None
        while self.now-start < timeout:
            target = goal() if callable(goal) else goal
            if norm(target-self.pos) <= tol:
                if reached is None:
                    reached = self.now
                if self.now-reached >= wait:
                    return
            else:
                reached = None
            yield self.drive(name, target, grip, speed)

    def hold(self, name, target, grip, duration):
        start = self.now
        while self.now < start+duration-.001:
            goal = target() if callable(target) else target
            yield self.drive(name, goal, grip, .15)

    def ray(self, u, v, z):
        d = self.rot @ np.array([(239.5-v)/WF, (u-319.5)/WF, 1.])
        return (self.eye + (z-self.eye[2])/min(-.1, d[2])*d)[:2]

    def center_cup(self, cup):
        top = cup.surface+cup.height
        depth = self.eye[2]-top
        if self.rot[2, 2] > -.998 or not .095 < depth < .206:
            return
        mask = cup.mask(self.wrist[178:405, 180:460], True)
        scale = depth/WF
        for (x, y, w, h, a), (u, v) in blobs(mask, 420):
            if not .033 < w*scale < .067 or y+h >= 226:
                continue
            if cup.kind != 'ivory':
                u, v = x+(w-1)*.5, y+h-.5-cup.radius/scale
            p = self.ray(u+180, v+178, top)
            pred = cup.predict(self.it)
            if norm(p-pred) < .022:
                cup.p = pred + .48*limited(p-pred, .009)
                cup.t = self.it
                break

    def pickup(self, cup):
        def aim(height):
            self.center_cup(cup)
            return xyz(cup.predict(self.now+.30), height)

        for trial in range(3):
            clearance = .027 if cup.kind == 'orange' else .030
            self.grasp_z = cup.surface+cup.height-clearance - .002*trial
            yield from self.move("approach cup", lambda: aim(.128), .08, .32, .012)
            yield from self.move("align with cup", lambda: aim(cup.surface+.092),
                                 .08, .165, .007, 0., 1.5)
            yield from self.move("straddle cup", lambda: aim(self.grasp_z), .08,
                                 .124, .005, 0., 1.05)
            yield from self.hold("close on cup", lambda: xyz(cup.predict(self.now+.30),
                                                            self.grasp_z), .013, .36)
            cup.held = True
            self.source_time = self.now
            self.source = self.pos[:2].copy()
            above = xyz(cup.predict(self.now+.21), .112)
            if not (self.delivered or cup.searched):
                # Start braking the lift as soon as the rim clears the ball.
                lift = xyz(above[:2], self.grasp_z+.070)
                for command in self.move("uncover", lift, .013, .242, .009, 0., .95):
                    if self.pos[2] >= self.grasp_z+.032:
                        break
                    yield command
            else:
                yield from self.move("uncover", above, .013, .19, .009, 0., 1.35)
            if self.width > .032:
                return True
            cup.held = False
            yield from self.hold("open and reacquire", above, .08, .29)
        return False

    def park(self, cup):
        # Follow an arc to a low release near the spindle. Once the rim is
        # clear, opening the fingers and withdrawing can happen together.
        site = CENTER + .095*(self.source-CENTER)
        start = self.now
        urgent = None
        while self.now-start < 1.:
            dist = norm(self.pos[:2]-site)
            if dist < .050 and urgent is None:
                # Spend the extra settling time only if the ball stayed
                # well inside the edge during the transfer.
                urgent = not self.history or norm(self.forecast(self.now+.24)-CENTER) > .129
                if not urgent:
                    site = CENTER.copy()
                    break
            if dist < .014 and self.pos[2] < self.grasp_z+.045:
                break
            z = max(.052, self.grasp_z+.023) + np.clip((dist-.044)*.57, 0., .030)
            yield self.drive("move cup inward", xyz(site, z), .013, .335)
        retreat = xyz(site, .095)
        if not urgent:
            land = xyz(site, self.grasp_z+.006)
            yield from self.move("set cup down", land, .013, .20, .006, timeout=.75)
            yield from self.hold("free cup", land, .08, .18)
        else:
            start = self.now
            while self.now-start < .17:
                yield self.drive("free cup", retreat, .08, .29)
        cup.parked, cup.held = True, False
        cup.p, cup.t = self.pos[:2].copy(), self.now
        yield from self.move("clear rim", retreat, .08, .31, .029 if urgent else .015,
                             timeout=.60)

    def check_pad(self, i):
        target = xyz(self.pads[i]-[.049, 0.], .154)
        yield from self.move("inspect pad", target, .035, .31, .005, .12)
        scale = (self.eye[2]-PAD)/WF
        region = self.wrist[170:321, 240:400]
        mask = sand(region).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # The table texture can include small disconnected sand-colored flecks.
        u, v = 79.5, 73.
        if contours:
            rim = max(contours, key=cv2.contourArea)
            (x, y), radius = cv2.minEnclosingCircle(rim)
            p = self.ray(x+240, y+170, PAD)
            if (.052 < radius*scale < .077 and cv2.contourArea(rim) > 1500
                    and norm(p-self.pads[i]) < .029):
                self.pads[i], u, v = p, x, y
        return self.pad_obstructed(region, u, v)

    @staticmethod
    def pad_obstructed(region, u, v):
        # A yellow obstruction can have only a thin dark border.
        y, x = np.ogrid[:region.shape[0], :region.shape[1]]
        disk = region[(x-u)**2 + (y-v)**2 < 22**2].astype(np.int16)
        if len(disk) < 800:
            return False
        dark = disk.max(axis=1) < 120
        saturated = disk.max(axis=1)-disk.min(axis=1) > 79
        return np.mean(dark | saturated) > .08

    def clear_pad(self, i):
        if not self.blocked[i]:
            return
        if not (yield from self.check_pad(i)):
            self.blocked[i] = False
            return
        pad = self.pads[i]
        for offset in (0., .014 if pad[1] < 0 else -.014):
            start = pad+[.079, offset]
            finish = pad+[-.108, offset]
            yield from self.move("approach pad edge", xyz(start, .128), .012, .26)
            yield from self.move("lower beside obstruction", xyz(start, PAD+.015),
                                 .012, .16, .004, .1, 2.4)
            yield from self.move("push obstruction off pad", xyz(finish, PAD+.014),
                                 .012, .112, .006, .1, 3.)
            yield from self.move("lift clear of pad", xyz(self.pos[:2], .143), .02, .21)
            if not (yield from self.check_pad(i)):
                self.blocked[i] = False
                return

    def place(self, i):
        cup, pad = self.cups[i], self.pads[i]
        hover = xyz(pad, .154)
        yield from self.move("raise cup", xyz(self.pos[:2], .155), .013, .195, .01)
        for command in self.move("carry cup to pad", hover, .013, .225, .005, .12, 6.):
            if self.width < .028:
                cup.slip = self.pos[:2].copy()
                cup.held = False
                yield from self.hold("observe dropped cup", self.pos.copy(), .08, .48)
                return
            yield command
        if norm(self.pos[:2]-pad) > .012:
            yield from self.move("realign over pad", hover, .013, .13, .005, .12)
        land = xyz(pad, PAD+self.grasp_z-cup.surface+.006)
        yield from self.move("lower cup onto pad", land, .013, .142, .004, .13, 2.7)
        yield from self.hold("release cup", land, .08, .44)
        cup.done, cup.held = True, False
        yield from self.move("withdraw from pad", hover, .08, .225, .007)

    def relocate(self, cup):
        # A dropped cup may come to rest on the disk or on the lower table.
        hint = cup.slip
        cost = .205
        found = None
        for (x, y, w, h, a), (u, v) in blobs(cup.mask(self.main[280:419, 65:575], False), 40):
            if cup.kind == "ivory":
                if not (12 <= w <= 26 and 4 <= h <= 14 and a < 225):
                    continue
            elif not (19 <= w <= 39 and 24 <= h <= 49 and a > 350):
                continue
            for surface in (DECK, TABLE):
                p = back(u+65, v+280, cup.z+surface-DECK)
                if (norm(p-CENTER) < .17) != (surface == DECK):
                    continue
                if norm(p-hint) < cost and .33 < norm(p) < .775:
                    found = (p, surface)
                    cost = norm(p-hint)
        if found is None:
            return False
        cup.p, cup.surface = found
        cup.t, cup.parked, cup.slip = self.it, True, None
        return True

    def begin_search(self):
        self.ball, self.ball_time = self.source.copy(), self.source_time
        self.velocity = (turn(self.source, self.source_time, self.source_time+.5)
                         - self.source)*2
        self.tracking, self.follow = True, False
        self.hue = None
        self.wrist_time = -10.
        self.history = []
        self.observe_ball()

    def forecast(self, t):
        if not self.history:
            return turn(self.source, self.source_time, t)
        # A brief occlusion preserves the fitted rolling velocity. For a longer
        # gap, continue rotating the last extrapolation with the disk.
        dt = np.clip(t-self.ball_time, -.15, .85)
        p = self.ball + self.velocity*dt
        if dt > .10:
            # Rolling speed relative to the surface decays after release.
            carried = turn(self.ball, self.ball_time, self.ball_time+dt)
            p += min(.43, .72*(dt-.10))*(carried-p)
        if t > self.ball_time+.85:
            p = turn(p, self.ball_time+.85, t)
        return p

    def ball_mask(self, image):
        if self.hue is not None:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            diff = abs(hsv[:, :, 0].astype(np.int16)-self.hue)
            return (np.minimum(diff, 180-diff) < 14) & (hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 39)
        return yellow(*channels(image))

    def external_ball(self):
        image = self.main[290:391, 229:411]
        if self.hue is None:
            r, g, b = channels(image)
            mask = yellow(r, g, b) | ((g > .88*r) & (r > 163) & (g <= 1.065*r) & (b < .72*g))
        else:
            mask = self.ball_mask(image)
        pred = self.forecast(self.it)
        elapsed = max(0., self.it-self.ball_time)
        best = min(.165, .066+.105*elapsed)
        if self.history:
            best = min(best, .023+.14*elapsed)
        point = None
        for (x, y, w, h, a), (u, v) in blobs(mask, 48):
            if not (9 <= w <= 21 and 8 <= h <= 21 and a <= 324):
                continue
            if min(w, h) < .56*max(w, h) or a < .46*w*h:
                continue
            # Shadow hides a thin strip under the sphere.
            u = x+229+(w-1)*.5
            v = y+290+(h-1)*.5 + np.clip((w-h)*.27+.32, .1, 1.15)
            p = back(u, v, BALL_Z)
            if norm(p-CENTER) > .184:
                continue
            cost = norm(p-pred)+.001*abs(w-15)
            if cost < best:
                point, best = p, cost
        if point is None and not self.history and self.hue is None:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            mask = (hsv[:, :, 1] > 92) & (hsv[:, :, 2] > 50)
            for (x, y, w, h, a), (u, v) in blobs(mask, 78):
                if not 11 <= min(w, h) <= max(w, h) <= 19 or min(w, h) < .76*max(w, h):
                    continue
                p = back(u+229, v+290.5, BALL_Z)
                if norm(p-pred) < .064 and norm(p-CENTER) < .17 and a > .59*w*h:
                    point = p
                    self.hue = int(hsv[round(v), round(u), 0])
                    break
        return point

    def wrist_ball(self):
        depth = self.eye[2]-BALL_Z
        if self.rot[2, 2] > -.996 or not .055 < depth < .206:
            return None
        mask = self.ball_mask(self.wrist[151:405, 158:482])
        expected = WF*RADIUS/depth
        pred = self.forecast(self.it)
        best, point = .044, None
        for (x, y, w, h, a), _ in blobs(mask, 180):
            if not (1.34*expected < w < 2.63*expected and 1.12*expected < h < 3.*expected):
                continue
            if a < .46*w*h:
                continue
            # The lower arc can disappear behind the palm. The upper tangent
            # and the two side tangents still determine the sphere center.
            u = x+158+(w-1)*.5
            v = y+151-.5
            slope = (239.5-v)/WF
            v += expected*math.sqrt(1+slope*slope)
            u = 319.5 + (u-319.5)*(1-(RADIUS/depth)**2)
            p = self.ray(u, v, BALL_Z)
            cost = norm(p-pred)
            if cost < best:
                best, point = cost, p
        return point

    def observe_ball(self):
        if self.history and self.it <= self.history[-1][0]+.001:
            return
        p = self.wrist_ball() if self.follow else None
        wrist = p is not None
        if not wrist and self.it-self.wrist_time > .18:
            p = self.external_ball()
        if p is None:
            return
        if wrist:
            self.wrist_time = self.it
        self.history = [(t, x, w) for t, x, w in self.history if self.it-t < .76]
        self.history.append((self.it, p, wrist))
        points = [(t, x) for t, x, w in self.history if w == wrist]
        if len(points) >= 4 and points[-1][0]-points[0][0] >= .25:
            ts = np.array([t for t, x in points])
            ts -= ts.mean()
            v = ts @ np.array([x for t, x in points])/(ts @ ts)
            self.velocity += (.30 if wrist else .43)*limited(v-self.velocity, .033)
            self.velocity = limited(self.velocity, .075)
        alpha = .78 if wrist else .48
        if len(self.history) == 1 or (wrist and len(points) == 1):
            alpha = 1.
        self.ball = (1-alpha)*self.forecast(self.it)+alpha*p
        self.ball_time = self.it

    def deliver(self):
        yield from self.move("carry ball to bowl", xyz(self.bowl, .14), 0., .235, .005, .13)
        drop = xyz(self.bowl, .046)
        yield from self.move("center ball in bowl", drop, 0., .14, .004, .19, 2.)
        if self.width > .016:
            yield from self.hold("release ball", drop, .08, .56)
            self.delivered = True
        yield from self.move("withdraw from bowl", xyz(self.bowl, .155), .08, .21)

    def catch(self):
        self.follow = True

        def intercept(z, lead=.30):
            return xyz(self.forecast(self.now+lead), z)

        for attempt in range(4):
            for command in self.move("intercept ball", lambda: intercept(.078, .34),
                                     .08, .41, .014, 0., 1.6):
                future = self.pos[:2]+.34*(self.point[:2]-self.pos[:2])
                if norm(intercept(.078, .30)[:2]-future) < .039:
                    break
                yield command
            z = BALL_Z-.0027
            yield from self.move("descend around ball", lambda: intercept(z, .27),
                                 .065, .262, .013, 0., .95)
            self.tracking = False
            start = self.now
            # Lesson: Aim for the ball's predicted position when the fingers make contact.
            while self.now-start < .39:
                yield self.drive("capture ball", xyz(self.forecast(start+.22), z), 0., .11)
            held = self.pos[:2].copy()
            if self.width > .015:
                yield from self.move("lift ball", xyz(held, .123), 0., .162, .008, 0., 1.4)
                if .015 < self.width < .05:
                    yield from self.deliver()
                    break
            # Empty fingers can reopen just above the ball. Resume tracking
            # as they rise so a retry costs less than a full transport lift.
            self.tracking = True
            yield from self.move("reacquire ball", xyz(held, .077), .08, .24, .011, .06, .85)
            if self.now-self.ball_time > 1.1 or attempt == 3:
                yield from self.move("clear grasp area", xyz(held, .128), .08, .21)
                break
        self.tracking = self.follow = False

    def prepare_second(self, cup):
        # Clear the landing site while the ball is still confined. At the
        # front of the disk an escaping ball can reach the limit of the arm
        # or pass behind clutter. Approach on the returning arc instead.
        yield from self.clear_pad(1)
        if cup.predict(self.now+3.)[0] < CENTER[0]+.080:
            return
        staging = xyz(CENTER+[.051, .101], .188)
        while self.now < 33. and cup.predict(self.now+2.)[1] < .083:
            yield self.drive("wait for clear view", staging, .08, .29)

    def search_under_cup(self, i):
        self.cups[i].searched = True
        last = all(c.searched for c in self.cups)
        self.begin_search()
        if not self.history and not last and not self.blocked[i]:
            view = .24*self.source+.76*CENTER
            for command in self.move("look beneath cup", xyz(view, self.grasp_z+.055),
                                     .013, .335, .009, .11, .85):
                if self.history:
                    break
                yield command
        park = bool(self.history or self.blocked[i] or last)
        if park:
            yield from self.park(self.cups[i])
            if self.history or last:
                yield from self.catch()
        self.tracking = False
        return park

    def handle_cup(self, i):
        cup = self.cups[i]
        if self.delivered or cup.searched:
            yield from self.clear_pad(i)
        elif i == 1 and self.cups[0].done:
            yield from self.prepare_second(cup)
        if cup.slip is not None and not self.relocate(cup):
            return
        if not (yield from self.pickup(cup)):
            return
        if not self.delivered and not cup.searched:
            parked = yield from self.search_under_cup(i)
            if parked:
                yield from self.clear_pad(i)
                if not (yield from self.pickup(cup)):
                    return
        yield from self.place(i)

    def run(self):
        ready = vertical(xyz(self.cups[0].predict(self.now+2.4), .157))
        for _ in range(50):
            d = ready-self.q
            if np.max(abs(d)) < .026:
                break
            yield "orient gripper", self.q + d*min(1., .146/np.max(abs(d))), .08
        for _ in range(2):
            for i, cup in enumerate(self.cups):
                if not cup.done:
                    yield from self.handle_cup(i)
        rest = np.array([.43, 0., .261])
        yield from self.move("stand clear", rest, .08, .30)
        while True:
            yield "stand clear", vertical(rest), .08
