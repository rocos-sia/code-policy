"""Public-only deployment. Distances in metres, TCP increments per 50 ms."""

from dataclasses import dataclass, asdict
import numpy as np
from ..v7_2 import learner as legacy
from ..v7_2.probe import ActiveShortProbe as Pulse
from ..v7.student import bound


@dataclass(frozen=True)
class PublicProbeSignature:
    disp: float
    lag: float
    nonlinear: float
    jitter: float
    margin: float
    load: float
    side: float

    @classmethod
    def from_measurement(cls, s):
        return cls(
            s.get("post_release_disp", 0.0) / 0.01,
            s.get("stop_lag_est", 0.0) / 0.2,
            s["force_nonlinearity"],
            s["stick_slip_index"],
            s["safety_margin_n"] / 15,
            s["mean_n"] / 15,
            s["lateral_n"] / 15,
        )


class ActiveShortProbe(Pulse):
    def __call__(self, o):
        a = super().__call__(o)
        if (
            self.phase == 2
            and self.contact_tick is None
            and (self.start - np.array(o["tcp"])) @ self.u > 0.036
        ):
            # Reach the contact window sooner, keeping the final V7.2 approach.
            return bound(np.asarray(a) * (self.p["speed"] / 0.00185), self.p["speed"])
        return a

    def features(self):
        s = super().features()
        window = self.packets[
            self.contact_tick : (self.release_tick + 1 if self.release_tick else None)
        ]
        f = np.array([p["force"] for p in window])
        v = np.diff([p["tcp"][0] for p in window]) / 0.05
        scale = max(0.1, float(f.mean()))
        rmse = s.get("contact_force_profile", {}).get("rmse", 0.0)
        s.update(
            mean_n=float(f.mean()),
            lateral_n=max(abs(p["vector"][1]) for p in window),
            force_nonlinearity=rmse / scale,
            peak_mean=float(f.max()) / scale,
            stick_slip_index=float(v.std() / 0.04 + np.diff(f).std() / scale)
            if len(v) > 1
            else 0.0,
        )
        return s

    def signature(self):
        return asdict(PublicProbeSignature.from_measurement(self.features()))


def parametric_law(s, prior, history):
    if not s["valid"]:
        return legacy.fixed(0.0043, 0.006)
    model = legacy.update([dict(s, source="pulse")], prior, history)
    return legacy.program(model, history)


def project(action, load):
    a = np.array(action, copy=True, dtype=float)
    if load > 8.0:
        a[0] = min(a[0], max(-0.001, 0.0028 - 0.00065 * (load - 8.0)))
    return bound(a, 0.008)


def kernel(x, c):
    radii = np.array([0.12, 1.9, 2.4, 2.4, 2.4, 2.6, 2.6, 1.0, 1.0, 2.0, 4.0])
    delta = (np.asarray(x)[:, None] - c) / radii
    return np.exp(-0.5 * np.einsum("ijk,ijk->ij", delta, delta))


def fit(x, y):
    centers = np.array(x, dtype=float)
    gram = kernel(centers, centers)
    targets = np.array(y)
    targets[:, 1] += 0.003 * centers[:, -1]
    return dict(
        centers=centers, weight=np.linalg.solve(gram + 0.025 * np.eye(len(x)), targets)
    )


def residual(model, x):
    if model is None:
        return np.zeros(2)
    if "es" in model:
        progress, speed, load, _, side, _, _, _, offset, _, _ = x
        g = np.exp(
            -0.5 * ((progress - np.array([0.18, 0.67, 0.87])) / [0.16, 0.15, 0.1]) ** 2
        )
        phi = np.r_[g, load, side, speed - 0.8, offset]
        return 0.001 * (phi @ model["es"])
    return (kernel([x], model["centers"]) @ model["weight"])[0] - np.array(
        [0.0, 0.003 * x[-1]]
    )


class Controller:
    def __init__(self, program, model=None):
        self.drive = legacy.Drive(program, 0.0075)
        self.model = model
        self.samples = []
        self.past = []
        self.x = None

    def __call__(self, o):
        tcp = np.array(o["tcp"])
        load = o["force"]
        prev = self.past[-1][0] if self.past else tcp[0]
        self.past.append((tcp[0], load))
        self.base = np.asarray(self.drive(o))
        self.load = load
        self.x = None
        act = self.base.copy()
        if self.drive.phase == 2 and self.drive.contact is not None:
            goal = o["pivot"][0]
            left = goal - tcp[0] - 0.030
            distance = max(0.01, goal - self.drive.start[0])
            window = np.array(self.past[-4:])[:, 1]
            self.x = np.array(
                [
                    1 - left / distance,
                    (tcp[0] - prev) / 0.002,
                    load / 8,
                    o["vector"][0] / 8,
                    o["vector"][1] / 2,
                    window.mean() / 6,
                    window.std() / 4,
                    (goal - o["tip"][0]) / 0.10,
                    (tcp[1] - self.drive.start[1]) / 0.01,
                    o["vector"][2] / 5,
                    self.base[1] / 0.003,
                ]
            )
            du = residual(self.model, self.x)
            act[:2] += np.clip(du, [-0.004, -0.006], [0.002, 0.006])
        self.load = max(load, 0.85 * getattr(self, "envelope", 0.0))
        self.envelope = self.load
        return project(act, self.load)


def route(policy, s):
    if "always" in policy:
        return policy["always"]
    if policy.get("rule") == "hand":
        return (
            "residual_es_rl"
            if s["margin"] < 0.38
            else "residual_dagger"
            if s["margin"] < 0.68 and s["jitter"] > 0.55
            else "residual_bc"
            if s["margin"] < 0.68 or (s["side"] > 0.075 and s["load"] > 0.22)
            else "parametric_law"
        )
    if policy.get("rule") == "parent":
        return (
            "residual_es_rl"
            if s["margin"] < 0.38
            else "residual_dagger"
            if s["load"] > 0.32
            else "residual_bc"
            if s["nonlinear"] > 0.4 or s["side"] > 0.065
            else "parametric_law"
        )
    from .evolve import select

    return select(policy, s)


def train(method, policy, support):
    """Support callback returns local labels or scalar public reward, never the world."""
    log = []
    if method == "parametric_law":
        return None, log
    if method in ("residual_bc", "residual_dagger"):
        dagger = method == "residual_dagger"
        steps = policy["dagger_steps"] if dagger else policy["bc_steps"]
        data = []
        model = None
        for j in range(policy["dagger_rounds"] if dagger else 1):
            batch = support(model, steps, "student" if dagger else "teacher")
            if batch is None:
                break
            data.extend(batch)
            if data:
                model = fit(*zip(*data))
            log.append(dict(round=j, labels=len(batch), aggregate=len(data)))
        return model, log
    if method != "residual_es_rl":
        raise ValueError(method)
    # The same random stream restarts on every deployment. Observed returns
    # drive CEM. No label, hidden state, ID or privileged task reward.
    rng = np.random.default_rng(808)
    mean = np.zeros((7, 2))
    sigma = np.array([0.3, 0.95, 0.4, 0.25, 0.35, 0.25, 0.85])[:, None]
    best = None
    reward = -np.inf
    for generation in range(2):
        trials = []
        for j in range(3):
            w = mean + sigma * rng.normal(size=mean.shape)
            value = support(dict(es=w), 1350, "search")
            if value is None:
                return best, log
            if value > reward:
                reward, best = value, dict(es=w)
            trials.append((value, w))
            log.append(dict(generation=generation, reward=value, weights=w.tolist()))
        elite = np.stack([w for _, w in sorted(trials, key=lambda x: -x[0])[:2]])
        mean = elite.mean(axis=0)
        sigma = 0.5 * sigma + 0.5 * elite.std(axis=0)
    return best, log


def reward(obs):
    # Delayed markers, tool force, and speed only.
    x = np.asarray(obs)
    error = np.abs(x[-1, 6] - x[-1, 3])
    progress = 1 - error / max(0.02, x[0, 6] - x[0, 3])
    speed = abs(x[-1, 3] - x[-4, 3]) / 0.15
    peak = x[:, 9].max()
    return float(
        progress
        + 0.5 * (error < 0.005 and speed < 0.005 and x[-1, 9] < 0.04)
        - 0.018 * peak
        - 0.1 * max(0.0, peak - 10)
    )


def confirmed(obs):
    """Visible release and convergence. No judge, fault labels or true state."""
    tail = np.asarray(obs[-3:])
    return bool(
        len(tail) == 3
        and max(tail[:, 9]) < 0.04
        and abs(np.median(tail[:, 6] - tail[:, 3])) < 0.006
        and np.ptp(tail[:, 3]) < 0.003
    )
