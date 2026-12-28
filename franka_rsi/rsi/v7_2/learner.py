"""Pure public-input learner. No task switch, simulation, filesystem or score callback."""

import numpy as np
from ..v7.student import bound

PARENT = dict(
    stroke=0.018,
    speed=0.0044,
    dual=True,
    early=0.0200,
    guard=0.0026,
    cruise=0.0052,
    crawl=0.0042,
    risk=0.55,
    coast=0.65,
    rebound=0.25,
    local=0.85,
    consistency=0.085,
    blend=0.3,
    tracking=0.0,
)
HAND = dict(
    PARENT,
    stroke=0.020,
    speed=0.0045,
    dual=False,
    guard=0.0024,
    cruise=0.005,
    crawl=0.004,
    coast=0.8,
    rebound=0.3,
    consistency=0.045,
    blend=0.15,
)
PUBLIC = {"distance", "time", "tau", "ci", "uncertainty"}


def residual(profile, threshold):
    """Piecewise force correction: local end-of-stroke load relative to the fit."""
    use = profile["rmse"] > threshold
    correction = (
        float(np.interp(0.92, [1 / 6, 0.5, 5 / 6], profile["knots"])) if use else 0.0
    )
    return dict(
        family="piecewise" if use else "linear",
        rmse=profile["rmse"],
        threshold=threshold,
        delta_n=correction,
    )


def update(samples, x, p):
    # Signed release displacement versus pre-release speed. Include rebounds.
    v = np.array([s["release_speed"] for s in samples])
    d = np.array([s["post_release_disp"] for s in samples])
    slope = float((v @ d) / (v @ v + 0.00004))
    lag = float(np.median([s["lag_s"] for s in samples]))
    consistent = x["tau"] is not None and abs(x["tau"] - lag) <= p["consistency"]
    if consistent:
        lag = lag * (1 - p["blend"]) + x["tau"] * p["blend"]
    profile = samples[-1]["contact_force_profile"]
    family = residual(profile, p["local"])
    load = profile["steady"] + family["delta_n"]
    risk = float(
        np.clip(
            max(load / 8, 1 - min(s["safety_margin_n"] for s in samples) / 15), 0, 1
        )
    )
    return dict(
        slope=slope,
        lag=lag,
        calibration="keep"
        if consistent
        else ("reject" if x["tau"] is not None else "unknown"),
        risk=risk,
        residual=family,
        sources=[s["source"] for s in samples],
    )


def program(model, p, hand=False):
    slope = model["slope"]
    # Saturate the return correction. The full free rebound is not an appropriate
    # displacement prediction for a captured object.
    if hand:
        extra = 0.001 if slope > 0.035 else (-0.0011 if slope < -0.035 else 0.0)
        return dict(
            speed=0.005,
            crawl=0.004,
            lag=model["lag"],
            margin=p["guard"] + extra,
            tracking=0.0,
            gain=0.0,
            mode="response",
        )
    pressure = p["risk"] * model["risk"]
    return dict(
        speed=max(0.004, p["cruise"] - 0.001 * pressure),
        crawl=max(0.0033, p["crawl"] - 0.0008 * pressure),
        lag=model["lag"],
        margin=p["guard"],
        tracking=p["tracking"],
        gain=max(
            -0.045, min(0.05, slope * (p["coast"] if slope > 0 else p["rebound"]))
        ),
        mode="response",
    )


def decide(x, trial, spec):
    if set(x) != PUBLIC or x["time"] != 0 or not 0.02 < x["distance"] < 0.15:
        raise ValueError("invalid public packet")
    mode = spec["mode"]
    if mode == "fixed":
        return spec["program"], dict(
            samples=0, first=spec["program"], route="fixed", updates=[], model=None
        )
    if mode not in ("hand", "learn"):
        raise ValueError(mode)
    p = HAND if mode == "hand" else spec["policy"]
    first = dict(stroke=p["stroke"], speed=p["speed"])
    valid = []
    updates = []
    model = None
    for j in range(1 + int(p["dual"])):
        pulse = (
            first
            if not j
            else dict(
                stroke=max(0.010, p["stroke"] * 0.8),
                speed=max(0.003, p["speed"] * 0.75),
            )
        )
        sample = trial(j, pulse)
        if sample["valid"]:
            valid.append(sample)
            model = update(valid, x, p)
        updates.append(
            dict(
                pulse=pulse,
                source=sample["source"],
                accepted=sample["valid"],
                model=model,
            )
        )
        if not sample["valid"] or abs(sample["post_release_disp"]) > p["early"]:
            break
    final = program(model, p, mode == "hand") if model else fixed(0.004, 0.008)
    return final, dict(
        samples=len(valid), first=first, route=mode, updates=updates, model=model
    )


def fixed(speed, margin):
    return dict(
        speed=speed,
        crawl=min(0.0043, speed),
        margin=margin,
        tracking=0.0,
        lag=0.0,
        gain=0.0,
        mode="fixed",
    )


class Drive:
    """Shared finite-state drive. Blend delayed marker and TCP motion during contact."""

    def __init__(self, p, request):
        self.p = p
        self.cap = min(p["speed"], request)
        self.history = []
        self.phase = 0
        self.contact = None
        self.release = None

    def __call__(self, o):
        tcp, tip, goal = (np.asarray(o[k]) for k in ("tcp", "tip", "pivot"))
        if not self.history:
            self.start = tip
            self.u = goal - tip
            self.u[2] = 0.0
            self.u /= np.linalg.norm(self.u)
        u = self.u
        p = self.p
        left = float((goal - tip) @ u)
        t = len(self.history)
        self.history.append((left, float(tcp @ u)))
        near = self.start - 0.043 * u
        for i, point in enumerate((near + [0, 0, 0.045], near)):
            if self.phase == i:
                if np.linalg.norm(point - tcp) > 0.0038:
                    return bound(point - tcp, 0.008)
                self.phase += 1
        if self.phase == 2:
            if self.contact is None and o["force"] > 0.04:
                self.contact = t
                self.gap = float((self.start - tcp) @ u)
            speed = self.cap
            if self.contact is None:
                speed = (
                    0.00185 if (self.start - tcp) @ u > 0.036 else min(speed, 0.0048)
                )
            else:
                if left < 0.03:
                    speed = min(speed, p["crawl"])
                if self.gap > 0.035:
                    speed = min(speed, 0.0018 + 0.00010 * (t - self.contact), 0.00240)
                if t - self.contact > 6:
                    v = max(0.0, (self.history[-7][0] - left) / 0.3)
                    marker = v * p["lag"]
                    j = max(1, round(p["lag"] / 0.05))
                    displacement = self.history[-1][1] - self.history[-1 - j][1]
                    forecast = marker + p["tracking"] * (displacement - marker)
                    threshold = p["margin"] + forecast + p["gain"] * v
                    if left <= threshold:
                        self.target = tcp - 0.045 * u
                        self.release = dict(tick=t, v=v, left=left, threshold=threshold)
                        self.phase = 3
            if self.phase == 2:
                e = self.start - tcp
                return bound(speed * u + 0.45 * (e - u * (e @ u)), speed)
        return bound(self.target - tcp, 0.008)
