"""L1. A finite contact pulse, active reversal and an observation-only dwell."""

import numpy as np
from ..v7.student import Controller, bound, program, constant


class ActiveShortProbe(Controller):
    """All lengths in metres. One call per 50 ms. No simulator references."""

    def __init__(self, stroke, speed):
        if not 0.010 <= stroke <= 0.032 or not 0.003 <= speed <= 0.006:
            raise ValueError("pulse envelope")
        super().__init__(program(constant(0), speed))
        self.stroke = stroke
        self.packets = []
        self.contact_tick = self.release_tick = self.rest_tick = None
        self.finished = False

    def __call__(self, o):
        t = len(self.packets)
        self.packets.append(o)
        tcp = np.asarray(o["tcp"])
        if self.contact_tick is None and o["force"] > 0.04:
            self.contact_tick = t
            self.origin = tcp
        if self.contact_tick is not None and self.release_tick is None:
            if (
                (tcp - self.origin) @ self.u >= self.stroke
                or t >= 50
                or t - self.contact_tick >= 22
                or o["force"] > 10
            ):
                self.release_tick = t
                self.target = tcp - 0.017 * self.u
        if self.release_tick is None:
            if not t:
                self.start = np.array(o["tip"])
                self.u = np.subtract(o["pivot"], self.start)
                self.u[2] = 0
                self.u /= np.linalg.norm(self.u)
            near = self.start - 0.043 * self.u
            for i, point in enumerate((near + [0, 0, 0.045], near)):
                if self.phase == i:
                    if np.linalg.norm(point - tcp) > 0.0038:
                        return bound(point - tcp, 0.008)
                    self.phase += 1
            if self.contact_tick is None:
                speed = 0.00185 if (self.start - tcp) @ self.u > 0.036 else 0.0048
            else:
                speed = self.p["speed"]
                if (self.start - self.origin) @ self.u > 0.035:
                    speed = min(
                        speed,
                        0.0018 + 0.00010 * (t - self.contact_tick),
                        0.00240,
                        0.63 * speed,
                    )
            e = self.start - tcp
            return bound(speed * self.u + 0.45 * (e - self.u * (e @ self.u)), speed)
        delta = self.target - tcp
        if self.rest_tick is None and np.linalg.norm(delta) < 0.002:
            self.rest_tick = t
        if self.rest_tick is not None and t - self.rest_tick >= 7:
            self.finished = True
        return bound(delta, 0.008)

    def features(self):
        return measure(
            self.packets, self.contact_tick, self.release_tick, self.rest_tick
        )


def measure(packets, c, t, r):
    """Estimate marker lag by aligning the onset of force and visible motion.

    Store both raw apparent travel and a signed, delay-aligned estimate.
    A stalled or interrupted probe is never an identification sample.
    """
    f = np.array([o["force"] for o in packets])
    out = dict(
        contact_tick=c,
        release_tick=t,
        rest_tick=r,
        safety_margin_n=float(15 - f.max()),
        valid=False,
    )
    if c is None or t is None or r is None or t - c < 3 or len(f) - r < 8:
        return out
    tip = np.array([o["tip"] for o in packets])
    tcp = np.array([o["tcp"] for o in packets])
    axis = np.subtract(packets[0]["pivot"], tip[0])
    axis[2] = 0
    axis /= np.linalg.norm(axis)
    x = tip @ axis
    y = tcp @ axis
    n = min(6, t - c)
    speed = float((y[t] - y[t - n]) / (0.05 * n))
    before = x[:c]
    motion = np.flatnonzero(x[c:] > before.mean() + max(0.0007, 3 * before.std()))
    if not len(motion) or speed <= 0.006:
        return out
    # Fit a delay in control ticks on the sustained rising edge. Sensor readings
    # at tick k correspond to the pose after command k-1.
    losses = []
    for lag in range(1, 6):
        idx = np.arange(c + 1, t + 1)
        losses.append(
            float(np.mean((x[idx + lag] - before.mean() - (y[idx] - y[c])) ** 2))
        )
    lag = 1 + int(np.argmin(losses))
    after = float(np.mean(x[-3:]))
    disp = after - x[t + lag]
    profile = f[c : t + 1]
    progress = y[c : t + 1] - y[c]
    slope, intercept = np.polyfit(progress, profile, 1)
    residual = profile - (slope * progress + intercept)
    # Local force residuals are binned in contact progress, not in task identity.
    knots = [float(np.mean(chunk)) for chunk in np.array_split(residual, 3)]
    out.update(
        post_release_disp=float(disp),
        raw_disp=float(after - x[t]),
        release_speed=speed,
        lag_s=0.05 * lag,
        stop_lag_est=float(disp / speed),
        onset_s=0.05 * int(motion[0]),
        stroke_m=float(progress[-1]),
        contact_force_profile=dict(
            start_peak=float(max(profile[:3])),
            steady=float(np.median(profile[2:])),
            slope=float(slope),
            rmse=float(np.mean(residual**2) ** 0.5),
            knots=knots,
        ),
        valid=bool(progress[-1] > 0.005 and np.all(f[-7:] < 0.04)),
    )
    return out
