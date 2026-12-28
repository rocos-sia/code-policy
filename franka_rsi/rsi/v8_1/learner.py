"""Deployment code. All feedback comes from copied 20 Hz packets."""

import numpy as np
from ..v8 import learner as v8
from ..v7.student import bound

PARAM = "parametric_law"
SAFE = "safe_residual_rl"
ES = "unshielded_es_rl"
BC = "oracle_bc_ref"


class CompliantSafetyShield:
    """Reactive admittance and predictive braking, followed by active unloading."""

    def __init__(self, warn, abort):
        if not (8.5 <= warn <= 11.8 and 12 <= abort <= 13.5):
            raise ValueError("shield range")
        self.warn, self.abort = warn, abort
        self.history = []
        self.warnings = self.retreat = 0
        self.abort_requested = self.finished = False
        self.termination = None
        self.event = None
        self.peak = 0.0
        self.peak_tcp = None
        self.braking = False

    def project(self, o, a):
        a = np.array(a, dtype=float)
        f = max(o["force"], abs(o["vector"][0]), float(np.linalg.norm(o["vector"])))
        x = o["tcp"][0]
        dx = x - self.history[-1][0] if self.history else 0.0
        rise = f - self.history[-1][1] if self.history else 0.0
        self.history.append((x, f))
        if f >= self.peak:
            self.peak = f
            self.peak_tcp = list(o["tcp"])
        forecast = f + max(0.0, rise) * (0.85 if f - rise > 0.45 else 0.15)
        slow = len(self.history) > 4 and x - self.history[-4][0] < 0.00065
        if self.event is None and (
            f >= self.abort
            or (f >= 0.60 * self.warn and forecast >= 0.82 * self.abort)
            or (self.braking and dx < 0.00053 and a[0] > 0)
            or (f >= 0.68 * self.warn and slow)
            or (f >= 0.64 * self.warn and slow and a[0] > 0)
        ):
            self.abort_requested = (
                f >= 0.68 * self.warn or forecast >= 0.82 * self.abort or self.braking
            )
            self.termination = "shield_abort" if self.abort_requested else "stall"
            self.event = dict(
                t=o["time"],
                tcp=o["tcp"],
                force=f,
                predicted=forecast,
                peak=self.peak,
                peak_tcp=self.peak_tcp,
            )
        if self.event is not None:
            self.retreat += 1
            self.finished = self.retreat >= 9
            return np.array([-0.004 if self.retreat <= 4 else 0.0, 0.0, 0.0])
        if a[0] > 0 and f > 0.04:
            # Guard per-window approach energy even before a warning.
            a[0] = min(
                a[0], 0.0016 if f > 3.9 and rise > 1.45 and f - rise > 0.4 else 0.00360
            )
            if max(f, forecast) >= 0.74 * self.warn or f >= 0.585 * self.warn:
                self.braking = True
                self.warnings += 1
                a[0] = min(
                    a[0],
                    0.00105
                    - 0.00055 * (max(f, forecast) - 0.74 * self.warn)
                    - 0.15 * max(0, dx),
                )
                a[0] = max(-0.002, a[0])
        return bound(a, 0.008)


class ActiveShortProbe(v8.ActiveShortProbe):
    def __init__(self):
        super().__init__(0.010, 0.0036)
        self.shield = CompliantSafetyShield(9.0, 12.0)

    def __call__(self, o):
        a = self.shield.project(o, super().__call__(o))
        if self.shield.finished:
            self.finished = True
            self.termination = self.shield.termination
        self.abort_requested = self.shield.abort_requested
        self.warnings = self.shield.warnings
        return a

    def measure(self):
        s = self.features()
        # Exclude impact on the first sample. Use sustained tool resistance.
        f = [p["force"] for p in self.packets][
            (self.contact_tick or 0) + 2 : self.release_tick
        ]
        s["resistance"] = float(np.mean(sorted(f)[-3:])) if f else 0.0
        return s


def parametric_law(s, prior, knowledge):
    p = v8.parametric_law(s, prior, knowledge)
    p.update(speed=min(0.0065, p["speed"]), crawl=min(0.0038, p["crawl"]))
    return p


def residual(theta, x):
    # Localized in relative stroke, with no absolute waypoint or hidden geometry.
    progress, speed, load, _, side, *_ = x
    gate = np.clip(min((progress - 0.16) / 0.13, (0.925 - progress) / 0.05), 0.0, 1.0)
    y, advance, damping, relief = theta
    alpha = min(1.0, abs(y))
    lateral = y + alpha * (relief * side - 3 * x[-1])
    return (
        0.001
        * gate
        * np.array([advance - damping * load + 0.09 * alpha * (0.75 - speed), lateral])
    )


class Controller(v8.Controller):
    def __init__(self, base, route, weights, policy):
        super().__init__(base)
        self.route = route
        self.weights = weights
        self.shield = CompliantSafetyShield(policy["warn"], policy["abort"])
        self.finished = self.abort_requested = False
        self.warnings = 0
        self.termination = None

    def __call__(self, o):
        # Reuse the V8 feature map and unprojected parametric command.
        super().__call__(o)
        a = self.base.copy()
        if self.x is not None and self.weights is not None:
            du = (
                residual(self.weights["theta"], self.x)
                if self.route == SAFE
                else v8.residual(self.weights, self.x)
            )
            a[:2] += np.clip(du, [-0.004, -0.006], [0.002, 0.006])
        if self.route in (ES, "demonstrator"):
            return bound(a, 0.008)
        act = self.shield.project(o, a)
        self.finished = self.shield.finished
        self.termination = self.shield.termination
        self.warnings = self.shield.warnings
        self.abort_requested = self.shield.abort_requested
        return act


def signature(obs, event, probe):
    z = np.asarray(obs)
    f = z[:, 9]
    pos = z[:, 0] - z[0, 3] + 0.030
    dist = max(0.02, z[0, 6] - z[0, 3])
    i = int(f.argmax())
    load = probe.get("contact_force_profile", {}).get("steady", 0.0)
    return dict(
        shield_abort_pos=None if event is None else event["tcp"][0] - z[0, 3] + 0.030,
        force_ramp_slope=float(
            np.diff(f, prepend=0)[pos > 0.005].max(initial=0.0) / 0.05
        ),
        stall_progress=float(pos.max() / dist),
        post_release_rebound=float(np.median(z[-3:, 3]) - np.max(z[:, 3])),
        param_residual=float(f[i] - load),
        peak=float(f[i]),
    )


def confirmed(obs):
    tail = np.asarray(obs[-4:])
    return bool(
        len(tail) == 4
        and max(tail[-3:, 9]) < 0.04
        and abs(np.median(tail[-2:, 6] - tail[-2:, 3])) < 0.006
        and np.ptp(tail[-2:, 3]) < 0.003
    )


def evaluate(obs, event, warn, dual):
    z = np.asarray(obs)
    dist = max(0.02, z[0, 6] - z[0, 3])
    error = abs(np.median(z[-3:, 6] - z[-3:, 3]))
    progress = 1 - error / dist
    speed = abs(z[-1, 3] - z[-min(4, len(z)), 3]) / 0.15
    f = float(z[:, 9].max())
    cost = float(np.logaddexp(0.0, (f - warn) * 1.8) / 1.8 + 2 * bool(event))
    lock = confirmed(obs) and not event
    score = (
        progress
        + int(lock)
        + 0.17 * np.exp(-error / 0.003 - speed / 0.01)
        - 0.012 * f
        - dual * cost
    )
    return dict(
        score=float(score),
        lock=bool(lock),
        cost=cost,
        peak=f,
        progress=float(progress),
        event=event,
    )


class SafeResidualRL:
    """Small antithetic CEM. The support callback returns public packets only."""

    def __init__(self, policy):
        self.p = policy
        self.best = None
        self.value = -np.inf
        self.log = []

    def fit(self, support, warm=None, incumbent=None):
        p = self.p
        rng = np.random.default_rng(8101)
        sigma = p["sigma"]
        dual = 0.08
        center = np.zeros(4) if incumbent is None else incumbent["theta"].copy()
        self.best = center.copy()
        # A previous zero-residual failed validation can seed the first update.
        for g in range(p["generations"]):
            direction = rng.normal(size=4) * [0.045, 0.11, 0.065, 0.05]
            direction[0] += 1.0
            if warm is not None:
                direction[0] *= 1.0 - 0.10 * np.clip((warm["peak"] - 5.0) / 7.0, 0, 1)
                direction[1] -= min(0.25, warm["force_ramp_slope"] * 0.0015)
            proposals = [center + sign * sigma * direction for sign in (-1, 1)]
            if g == 0 and warm is None:
                proposals.insert(0, center)
            trials = []
            for theta in proposals:
                theta = np.clip(
                    theta, [-1.85, -0.5, -0.3, -0.2], [1.85, 0.45, 0.4, 0.2]
                )
                observation = support(dict(theta=theta), 1500, "search")
                if observation is None:
                    return self.rollback()
                record = evaluate(*observation, p["warn"], dual)
                self.log.append(
                    dict(
                        generation=g,
                        theta=theta.tolist(),
                        dual=dual,
                        sigma=sigma,
                        **record,
                    )
                )
                dual = float(np.clip(dual + 0.04 * (record["cost"] - 0.08), 0.06, 0.8))
                if (
                    record["score"] > self.value
                    and not record["event"]
                    and record["peak"] < p["warn"]
                ):
                    self.best = theta.copy()
                    self.value = record["score"]
                trials.append((record["score"], theta, record))
                if (
                    np.all(theta == 0)
                    and record["lock"]
                    and record["peak"] < p["warn"]
                    and record["score"] >= p["stop"]
                ):
                    return self.rollback()
            if any(
                r["lock"] and r["peak"] < p["warn"] and r["score"] >= p["stop"]
                for _, _, r in trials
            ):
                return self.rollback()
            elite = sorted(trials, key=lambda z: -z[0])[:2]
            center = 0.8 * elite[0][1] + 0.2 * elite[1][1]
            safe = all(
                r["peak"] < p["warn"] - 1 and not r["event"] for _, _, r in trials
            )
            sigma = min(1.8, sigma * (p["expand"] if safe else p["shrink"]))
        return self.rollback()

    def rollback(self):
        return dict(theta=self.best.copy()), self.log
