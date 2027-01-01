"""Visual tracking, grasping and contact control for a moving paper conveyor."""

import math
import cv2
import numpy as np

from franka_rsi.rsi.v13_ruabench_multitask.kinematics import (
    Q_LO_SAFE, Q_HI_SAFE, fk,
)

FOCAL = 240.0 / math.tan(math.radians(21))
TABLE = -.052
PAPER = -.002
SPEED = .009
OPEN = .063
HIGH = .146


def _plane(u, v, z):
    slope = (v - 239.5) / FOCAL
    scale = (.698 - z) / (1 + 3 * slope)
    return 1.91 - (3 - slope) * scale, (u - 319.5) * math.sqrt(10) * scale / FOCAL


def _pixels(x, y, z):
    d = 3 * (1.91 - x) + .698 - z
    return (319.5 + FOCAL * math.sqrt(10) * y / d,
            239.5 + FOCAL * (3 * (.698 - z) - (1.91 - x)) / d)


def _tools(rgb):
    # Look for a light cap, a narrow dark neck and a shoulder on each
    # side of the foot. Use local contrasts so the desk can be dark or light.
    image = rgb[260:340].astype(np.float32)
    grey = image.mean(axis=2)
    mid = cv2.blur(grey, (5, 3))
    color = cv2.blur(image, (3, 3))
    chroma = color.max(axis=2) - color.min(axis=2)
    v, u = np.mgrid[17:56, 14:626]
    cap = mid[v, u]
    neck = mid[v+7, u]
    options = []
    for small in (False, True):
        h = 12 if small else 15
        j = 4 if small else 6
        shaft = mid[v+h, u]
        left = mid[v+h+3, u-j]
        right = mid[v+h+3, u+j]
        edge = np.minimum(left, right) - shaft
        side = np.maximum(mid[v, u-9], mid[v, u+9])
        value = (np.minimum(cap-neck, 175) + .48 * (cap-shaft)
                 + .69 * np.minimum(105, edge) + .65 * chroma[v+7, u]
                 + .40 * chroma[v+h, u] - .25 * np.abs(left-right)
                 - .50 * np.maximum(0, side-cap+35))
        c = chroma[v+7, u]
        s = chroma[v+h, u]
        value -= (np.maximum(0, 166-cap) + 7*np.maximum(0, 21-np.minimum(c, s))
                  + 2.1*np.maximum(0, np.maximum(c, s)-68)
                  + 1.2*np.maximum(0, chroma[v, u]-61))
        peaks = (cv2.dilate(value, np.ones((9, 17), np.uint8)) == value)
        for row, col in zip(*np.where(peaks & (value > 115))):
            a, b = u[row, col], v[row, col]
            x, y = _plane(a, b+260, .009 if small else .022)
            if .185 < x < .49 and abs(y) < .67:
                options.append((float(value[row, col]), x, y, small))
    return sorted(options, reverse=True)


def _belt_map():
    i, j = np.indices((129, 651), dtype=np.float32)
    return _pixels(.56 + i*.002, -.70 + j*.002, PAPER)


def _boxes(rgb, mapping):
    # Score the four borders separately in a metric view. A connected
    # component can include adjacent fine print or the lip of the tray.
    paper = cv2.remap(rgb, *mapping, cv2.INTER_LINEAR)
    r, g, b = cv2.split(paper)
    blue = np.minimum(cv2.subtract(b, r), 6).astype(np.float32)
    inside = cv2.erode((g > 142).astype(np.uint8), np.ones((3, 13), np.uint8))
    blue[inside == 0] = 0.
    blue[:14] = 0.
    blue[116:] = 0.
    hori = cv2.boxFilter(blue, -1, (26, 4))
    vert = cv2.boxFilter(blue, -1, (3, 26))
    light = cv2.boxFilter((g > 165).astype(np.float32), -1, (30, 30))
    top = hori[2:-30, 16:-16]
    bot = hori[31:-1, 16:-16]
    left = vert[16:-16, 2:-30]
    right = vert[16:-16, 31:-1]
    h = np.minimum(top, bot)
    w = np.minimum(left, right)
    strength = h + w + .35 * (top + bot + left + right)
    valid = (light[16:-16, 16:-16] > .80) & (h > .40) & (w > .40)
    strength[~valid] = 0
    peaks = cv2.dilate(strength, np.ones((45, 81), np.uint8))
    for i, j in zip(*np.where((strength == peaks) & (strength > 2.15))):
        x, y = .56 + (i+16.5)*.002, -.70 + (j+16.5)*.002
        if not .613 < x < .769:
            continue
        roi = np.s_[i+3:i+30, j+3:j+30]
        red = np.count_nonzero((r[roi] > 165) & (cv2.subtract(r[roi], g[roi]) > 35))
        yield float(x), float(y), red > 10


def _red(rgb, x, y):
    u, v = _pixels(x, y, PAPER)
    u, v = round(u), round(v)
    if not 15 <= u < 625:
        return False
    r, g, b = cv2.split(rgb[v-6:v+7, u-14:u+15])
    return np.count_nonzero((r > 160) & (cv2.subtract(r, g) > 40)) > 4


def _wrist_fit(rgb, tcp, yaw, small):
    # At a vertical hover the wrist camera looks down from just ahead
    # of the finger pads. Fit the cap independently of the larger foot.
    x, y, z = tcp
    depth = z + .079 - (.005 if small else .022)
    scale = 168. / depth
    center = np.array([319.5, 239.5 + .056*scale])
    radius = scale * (.0106 if small else .014)
    top = round(center[1]) - 52
    patch = rgb[top:top+104, 265:375]
    best, cap, angle = -1., None, 0.
    for threshold in ((199, 203, 194, 185) if small else (160, 175, 190, 145)):
        mask = (patch[:, :, 1] > threshold).astype(np.uint8)
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            (u, v), (w, h), theta = cv2.minAreaRect(contour)
            area = cv2.contourArea(contour)
            if min(w, h) < 1.25*radius or max(w, h) > 2.55*radius:
                continue
            pos = np.array([265 + u, top + v])
            distance = np.linalg.norm(pos-center)
            fit = (area / (w*h) - abs(w-h)*.009 - distance * .014
                   - .45*abs((h+w)/(4*radius)-1))
            if distance < 31 and fit > best:
                best, cap = fit, pos
                angle = math.radians(45 - (theta+45) % 90)
    if cap is None:
        return None
    dx, dy = (center-cap)[::-1]/scale
    c, s = math.cos(yaw), math.sin(yaw)
    if small:
        # On the round-handled stamp the visible front of the square
        # block supplies the grasp angle.
        factor = 168./(z + .119)
        u0, v0 = 319.5 - factor*dy, 239.5 + factor*(.056-dx)
        angle = _edge_angle(rgb, u0, v0, .0155*factor)
    elif abs(angle) < .09:
        angle = 0.
    return x + c*dx - s*dy, y + s*dx + c*dy, yaw + angle


def _edge_angle(rgb, u, v, half):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    theta = np.arange(-.78, .79, .03, dtype=np.float32)[:, None]
    t = np.linspace(-.87, .87, 28, dtype=np.float32)[None, :]
    score = np.zeros(len(theta))
    for a in (0., np.pi/2, -np.pi/2):
        nx, ny = -np.sin(theta+a), -np.cos(theta+a)
        px = u + half * (nx + t*ny)
        py = v + half * (ny - t*nx)
        def sample(d):
            return cv2.remap(gray, (px + d*nx).astype(np.float32),
                             (py + d*ny).astype(np.float32), cv2.INTER_LINEAR).astype(float)
        contrast = np.maximum(0., sample(-1.7) - sample(1.7))
        score += (np.minimum(contrast, 51) * (py < v+1)).mean(axis=1)
    return float(theta[np.argmax(score), 0])


def _down(x, y, z, yaw):
    """Vertical IK in the radial plane, with two zero roll joints."""
    az = math.atan2(y, x)
    radius = math.hypot(x, y) - .088
    height = z + .107 + .1034 - .333
    a = math.hypot(.316, .0825)
    b = math.hypot(.384, .0825)
    alpha = math.atan2(.0825, .316)
    beta = math.atan2(.0825, .384)
    # At a close-in hover, keep the hand level by moving the radius
    # out just enough to respect the elbow limit.
    min_sq = a*a + b*b + 2*a*b*math.cos(-Q_LO_SAFE[3] - alpha - beta)
    radius = max(radius, math.sqrt(max(0., min_sq-height*height)))
    bend = math.acos(np.clip((radius**2 + height**2 - a*a - b*b)/(2*a*b), -1., 1.))
    shoulder = (math.atan2(radius, height) - alpha -
                math.atan2(b*math.sin(bend), a+b*math.cos(bend)))
    elbow = -bend - alpha - beta
    return np.array([az, shoulder, 0., elbow, 0., shoulder-elbow,
                     az + math.pi/4 - yaw])


def _ramp(t):
    # Trapezoidal speed profile with a quarter of the time for each ramp.
    if t <= 0:
        return 0.
    if t < .25:
        return t*t / .375
    if t <= .75:
        return (t-.125) / .75
    if t < 1:
        return 1 - (1-t)**2 / .375
    return 1.


class _Target:
    def __init__(self, x, y, t):
        self.x = x
        self.origin = y - SPEED*t
        self.count = 0
        self.ink = False
        self.attempts = 0
        self.busy = False

    def y(self, t):
        return self.origin + SPEED*t

    def update(self, x, y, t, ink):
        if self.busy:
            return
        if self.count > 1 and (abs(x-self.x) > .013 or abs(y-self.y(t)) > .016):
            return
        self.count += 1
        gain = 1. / min(20, self.count)
        self.origin += gain*(y - self.y(t))
        self.x += gain*(x - self.x)
        self.ink |= ink

    def reachable(self, t):
        return math.hypot(self.x, self.y(t)) < .772


class Policy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.mapping = _belt_map()
        self.targets = []
        self.next_frame = -1.
        self.now = self.time_rgb = 0.
        self.program = None
        self.q = self.prev = self.tcp = None
        self.wrist = self.rgb = None
        self.width = OPEN
        self.tool = None
        self.offset = .023
        self.phase = "survey"
        self.last_trace = {"phase": self.phase, "tcp": [0., 0., 0.]}

    def _watch(self):
        time = self.time_rgb
        for x, y, ink in _boxes(self.rgb, self.mapping):
            if abs(y) > .605:
                continue
            sheet = next((s for s in self.targets if abs(s.y(time)-y) < .10), None)
            if sheet is None:
                sheet = _Target(x, y, time)
                self.targets.append(sheet)
            sheet.update(x, y, time, ink)

    def _pending(self):
        return sorted((s for s in self.targets if s.count >= 4 and not s.ink
                       and s.attempts < 2 and s.y(self.now) < .23),
                      key=lambda s: -s.origin)

    def _pick_time(self):
        jobs = self._pending()
        if not jobs:
            return False
        first = jobs[0]
        if not first.reachable(self.now+7.) or first.y(self.now) < -.25:
            return False
        return (first.y(self.now) >= -.081 or
                (len(jobs) >= 2 and jobs[1].reachable(self.now+16.)))

    def _at_tool(self, z):
        x, y, angle = self.tool
        return _down(x, y, z, angle)

    def _at_box(self, sheet, z):
        return _down(sheet.x, sheet.y(self.now+.26), z, 0.)

    def _transfer(self, phase, goal, grip, sheet=None, settle=.61):
        # One common interpolation fraction preserves the wrist attitude.
        # Limit the fastest joint to below the observed servo slew rate.
        self.phase = phase
        start = self.now
        initial = self.prev.copy()
        final = goal if sheet is None else self._at_box(sheet, HIGH)
        span = np.max(np.abs(final-initial))
        duration = max(.52, span * (3.55 if grip == 0. else 2.68))
        while True:
            elapsed = self.now-start
            if sheet is not None:
                final = self._at_box(sheet, HIGH)
            q = initial + _ramp(elapsed/duration)*(final-initial)
            yield q, grip
            if elapsed >= duration + settle:
                return

    def _vertical(self, phase, z0, z1, grip, duration, settle, sheet=None):
        self.phase = phase
        start = self.now
        def at(z):
            return self._at_tool(z) if sheet is None else self._at_box(sheet, z)
        duration = max(duration, 3.5*np.max(np.abs(at(z1) - at(z0))))
        while True:
            elapsed = self.now-start
            z = z0 + (z1-z0)*_ramp(elapsed/duration)
            yield at(z), grip
            if elapsed >= duration + settle:
                return

    def _fingers(self, opening):
        self.phase = "open fingers" if opening else "grasp"
        start = self.now
        while self.now-start < 1.07:
            fraction = _ramp((self.now-start)/.59)
            yield self.prev, OPEN * (fraction if opening else 1.-fraction)

    def _pick(self, small):
        inspect = .030 if small else .047
        yield from self._vertical("view handle", HIGH, inspect, OPEN, 1.1, .64)
        fit = _wrist_fit(self.wrist, self.tcp, self.tool[2], small)
        if fit is not None:
            x, y, angle = fit
            if abs(x-self.tool[0]) < .021 and abs(y-self.tool[1]) < .012:
                if angle > .80:
                    angle -= math.pi/2
                if angle < -.80:
                    angle += math.pi/2
                self.tool = x, y, angle
                yield from self._transfer("center fingers", self._at_tool(inspect), OPEN)
        heights = (.023, .039, .020) if small else (.054, .041, .025)
        for height in heights:
            z = TABLE + height
            yield from self._vertical("straddle", inspect, z, OPEN, .77, .55)
            if self.tcp[2] > z + .008 or np.linalg.norm(self.tcp[:2]-self.tool[:2]) > .012:
                yield from self._vertical("clear obstruction", z, inspect, OPEN, .8, .35)
                continue
            yield from self._fingers(False)
            if .004 < self.width < .05:
                self.offset = float(self.tcp[2] - TABLE)
                yield from self._vertical("test grasp", z, z+.027, 0., .56, .28)
                if self.width > .004:
                    yield from self._vertical("lift", z+.027, HIGH, 0., 1.45, .55)
                    return self.width > .004
                z += .027
            yield from self._fingers(True)
            yield from self._vertical("retry", z, inspect, OPEN, .76, .39)
        yield from self._vertical("clear", inspect, HIGH, OPEN, 1.1, .35)
        return False

    def _aligned(self, sheet):
        return math.hypot(self.tcp[0]-sheet.x, self.tcp[1]-sheet.y(self.now)) < .004

    def _print(self, sheet):
        sheet.busy = True
        yield from self._transfer("intercept", None, 0., sheet)
        if _red(self.rgb, sheet.x, sheet.y(self.time_rgb)):
            sheet.ink = True
        while (not sheet.ink and sheet.attempts < 2 and self.width > .004
               and sheet.reachable(self.now+3.)):
            touch = PAPER + self.offset
            end = touch - (.0036 if sheet.attempts == 0 else .0075)
            yield from self._vertical("align stamp", HIGH, touch+.017,
                                      0., 1.20, .47, sheet)
            deadline = self.now + .8
            while not self._aligned(sheet) and self.now < deadline:
                yield self._at_box(sheet, touch+.017), 0.
            if self.width < .004 or not self._aligned(sheet):
                yield from self._vertical("clear sheet", touch+.017, HIGH, 0., 1.2, .4, sheet)
                break
            # Lesson: Match the sheet velocity through both contact and liftoff to avoid shear.
            yield from self._vertical("press", touch+.017, end, 0., .82, .50, sheet)
            sheet.attempts += 1
            yield from self._vertical("lift face", end, touch+.026, 0., .59, .12, sheet)
            yield from self._vertical("inspect", touch+.026, HIGH, 0., 1.05, .49, sheet)
            sheet.ink = _red(self.rgb, sheet.x, sheet.y(self.time_rgb))
        sheet.busy = False

    def _run(self):
        choices = _tools(self.rgb)
        for _, x, y, small in choices[:4]:
            self.tool = x, y, .68 if small else 0.
            yield from self._transfer("approach stamp", self._at_tool(HIGH), OPEN)
            self.phase = "track boxes"
            while not self._pick_time():
                yield self.prev, OPEN
            if (yield from self._pick(small)):
                break
        else:
            self.phase = "no grasp"
            while True:
                yield self.prev, OPEN

        while self.width > .004:
            jobs = self._pending()
            if not jobs:
                self.phase = "watch conveyor"
                yield self.prev, 0.
                continue
            sheet = jobs[0]
            if sheet.reachable(self.now) and sheet.reachable(self.now+6.):
                yield from self._print(sheet)
            elif sheet.y(self.now) > 0:
                sheet.attempts = 2
            else:
                self.phase = "wait for reach"
                yield self.prev, 0.
        self.phase = "lost grasp"
        while True:
            yield self.prev, 0.

    def __call__(self, obs):
        if obs.get("first", False):
            self.reset()
        state = np.asarray(obs["state"], dtype=float)
        self.q, self.width = state[:7], state[7]
        self.tcp = np.asarray(fk(self.q)[0], dtype=float)
        self.now = float(obs["state_sim_time_s"])
        self.time_rgb = float(obs["image_sim_time_s"])
        self.rgb, self.wrist = obs["main_rgb"], obs["wrist_rgb"]
        if self.program is None:
            self.prev = self.q.copy()
            self.program = self._run()
        if self.time_rgb >= self.next_frame:
            self._watch()
            self.next_frame = self.time_rgb + .205
        arm, width = next(self.program)
        lo = np.maximum(Q_LO_SAFE, np.maximum(self.q, self.prev)-.205)
        hi = np.minimum(Q_HI_SAFE, np.minimum(self.q, self.prev)+.205)
        self.prev = np.clip(arm, lo, hi)
        self.last_trace = {"phase": self.phase, "tcp": self.tcp.tolist()}
        return {"actions": [self.prev.tolist() + [float(np.clip(width, 0., .08))]],
                "model_inference_s": 0.0}
