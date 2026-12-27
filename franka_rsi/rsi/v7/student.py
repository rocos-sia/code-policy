"""Closed action grammar and small-sample regression. No simulator or file access."""

import numpy as np


def constant(value):
    return dict(powers=[0], coef=[float(value)], radial=[])


def _features(v, powers, radial):
    x = np.atleast_1d(v) / 0.10
    columns = [x**p for p in powers]
    columns.extend(np.exp(-0.5 * ((x - c) / 0.16) ** 2) for c in radial)
    return np.column_stack(columns)


def predict(model, velocity):
    return _features(velocity, model["powers"], model["radial"]) @ model["coef"]


def fit(samples, degree=2, allow_local=True):
    """Leave-one-out family selection, including a local radial basis layer."""
    x, y = np.array([(s["v"], s["travel"]) for s in samples]).T
    families = [[0], [1], [0, 1], [2], [0, 2], [1, 2], [0, 1, 2]]
    scores = []

    def solve(p, centers):
        X = _features(x, p, centers)
        reg = np.diag([1e-6] * len(p) + [0.12] * len(centers))
        op = np.linalg.solve(X.T @ X + reg, X.T)
        coef = op @ y
        errors = y - X @ coef
        loo = errors / np.maximum(1e-7, 1 - np.diag(X @ op))
        return dict(
            powers=p,
            coef=coef.tolist(),
            radial=centers,
            rmse=float(np.mean(errors**2) ** 0.5),
            cv=float(np.mean(np.abs(loo))),
            score=float(np.mean(np.abs(loo)) + 0.00006 * len(p)),
        )

    for p in families:
        if max(p) <= degree and (p == [0] or len(np.unique(x.round(3))) >= len(p) + 2):
            scores.append(solve(p, []))
    best = min(scores, key=lambda m: m["score"])
    model = best.copy()
    if allow_local and len(y) >= 7 and best["cv"] > 0.0004:
        local = solve(best["powers"], np.linspace(0, 1.6, 13).tolist())
        scores.append(local)
        if local["cv"] < 0.82 * best["cv"]:
            model = local
    model["alternatives"] = [
        dict(powers=s["powers"], local=bool(s["radial"]), cv=s["cv"]) for s in scores
    ]
    return model


def program(model, speed, *, retreat="reverse", clearance=0.056):
    if not 0.001 <= speed <= 0.008 or retreat not in ("reverse", "lift"):
        raise ValueError("invalid motion")
    return dict(model=model, speed=float(speed), retreat=retreat, clearance=clearance)


def fixed(speed):
    return program(constant(0.00764), speed, retreat="lift")


def velocity(history):
    k = min(6, len(history) - 1)
    return (history[-k - 1] - history[-1]) / (0.05 * k) if k else 0.0


class Controller:
    """Measured chord, approach above the contact, push, release, withdraw."""

    def __init__(self, program):
        self.p = program
        self.phase = 0
        self.history = []
        self.release = None

    def __call__(self, o):
        tcp, tip, goal = (np.asarray(o[k], float) for k in ("tcp", "tip", "pivot"))
        if not self.history:
            self.start = tip + np.array([0.0, 0.0, self.p.get("height", 0.0)])
            d = goal - tip
            d[2] = 0
            self.u = d / max(1e-9, np.linalg.norm(d))
        u = self.u
        left = float((goal - tip) @ u)
        self.history.append(left)
        vertical = np.array([0.0, 0.0, 0.055])
        near = self.start - self.p["clearance"] * u
        for i, point in enumerate((near + vertical, near)):
            if self.phase == i:
                delta = point - tcp
                if np.linalg.norm(delta) > 0.003:
                    return bound(delta, 0.008)
                self.phase += 1
        if self.phase == 2:
            v = velocity(self.history)
            advance = float(np.clip(predict(self.p["model"], v)[0], 0, 0.060))
            if left > advance:
                delta = tcp - self.start
                return bound(
                    self.p["speed"] * u - 0.4 * (delta - u * (delta @ u)),
                    self.p["speed"],
                )
            self.release = dict(
                v=v, left=left, advance=advance, tick=len(self.history) - 1
            )
            self.target = tcp + (
                vertical if self.p["retreat"] == "lift" else -0.045 * u
            )
            self.phase = 3
        return bound(self.target - tcp, 0.008)


def bound(delta, speed):
    return (delta * min(1.0, speed / max(1e-9, np.linalg.norm(delta)))).tolist()


def measure(trace, release, signed_error):
    """Estimate response from the public observation movie and terminal feedback."""
    packets = [t["obs"] for t in trace]
    tip = np.array([o["tip"] for o in packets])
    forces = np.array([o["force"] for o in packets])
    force_on = np.flatnonzero(forces > 0.04)
    lag = None
    if force_on.size:
        start = force_on[0]
        base = tip[:start].mean(axis=0)
        motion = np.flatnonzero(
            tip[start:, 0] - base[0] > max(0.0006, 3 * tip[:start, 0].std())
        )
        if motion.size:
            lag = float(motion[0] * 0.05)
    load = float(np.quantile(forces[forces > 0.04], 0.65)) if force_on.size else 0.0
    result = dict(lag=lag, load=load)
    if release is not None and np.isfinite(signed_error):
        result.update(release, travel=float(release["left"] + signed_error))
    return result


def signature(observations):
    def med(name):
        a = [o[name] for o in observations if o.get(name) is not None]
        return float(np.median(a)) if a else 0.0

    speeds = [o["speed"] for o in observations]
    return dict(
        error=med("error"),
        peak=max(o["peak"] for o in observations),
        tilt=max(o["tilt"] for o in observations),
        lag=med("lag"),
        load=med("load"),
        speed_span=max(speeds) - min(speeds),
        scatter=float(np.std([o["error"] for o in observations])),
    )


def diagnose(samples, reference):
    """Changed observation channel relative to a nominal movie."""
    current = signature(samples)
    old = signature(reference)
    if current["lag"] - old["lag"] > 0.060:
        return "onset"

    def displacement(group):
        v = [o["travel"] for o in group if "travel" in o]
        return float(np.median(v)) if v else 0.0

    if displacement(samples) - displacement(reference) > 0.003:
        return "coast"
    return "load" if current["load"] > old["load"] else "coast"


def radial_candidate(samples, base):
    """Forced residual ablation. The primary model remains selected by LOOCV."""
    centers = np.linspace(0, 1.6, 13).tolist()
    x, y = np.array([(r["v"], r["travel"]) for r in samples]).T
    powers = base["powers"]
    X = _features(x, powers, centers)
    reg = np.diag([1e-6] * len(powers) + [0.12] * len(centers))
    coef = np.linalg.solve(X.T @ X + reg, X.T @ y)
    return dict(powers=powers, radial=centers, coef=coef.tolist())


def probe_speed(design, previous, center=0.006):
    """Conditional information gain under a ridge polynomial design prior."""
    if design in ("blind", "repeat"):
        return center
    if design == "micro" and len(previous) < 2:
        return (0.003, 0.0037)[len(previous)]
    if design == "step" and len(previous) < 2:
        return (0.0078, 0.0033)[len(previous)]
    grid = np.linspace(0.003, 0.008, 11)

    def row(a):
        x = (a - 0.0055) / 0.0025
        return np.array([1, x, x * x])

    info = np.eye(3) * 0.05
    for r in previous:
        u = row(r["speed"])
        info += np.outer(u, u)
    cap = 0.008
    if previous and max(r["peak"] for r in previous) > 12:
        cap = 0.005
    candidates = [
        a
        for a in grid
        if a <= cap and all(abs(r["speed"] - a) > 1e-6 for r in previous)
    ]

    def utility(a):
        u = row(a)
        return float(u @ np.linalg.solve(info, u))

    return float(max(candidates, key=utility)) if candidates else center


def adapt(policy, trial, skill=None, law=None):
    """Learn on support, validate once on new seeds. No held-out trial port."""
    initial = skill or fixed(0.006)
    known = law is not None
    if known:
        initial = dict(initial, model=law)
    samples = []
    plans = []
    chosen = initial
    cap = 0.008
    route = "reuse"
    if not (known and policy.retrieval == "trust"):
        for i in range(policy.support):
            if i == 0:
                speed = 0.006
                probe = "check" if known else "initial"
            else:
                probe = plans[-1]["next"]["probe"]
                speed = probe_speed(probe, samples)
            sample = trial("support", i, dict(chosen, speed=min(speed, cap)))
            samples.append(sample)
            state = signature(samples)
            plan = policy.decide(state, known)
            plans.append(dict(state=state, executed=probe, next=plan))
            cap = min(cap, 0.008 * plan["scale"])
            if (
                known
                and policy.retrieval == "check"
                and i == 0
                and sample["ok"]
                and abs(sample["error"]) <= policy.tolerance
            ):
                route = "consistent"
                break
            if probe == "blind" or (policy.design == "blind" and not i):
                correction = sample["error"]
                d = float(np.clip(sample.get("advance", 0.0) + correction, 0, 0.04))
                chosen = dict(chosen, model=constant(d))
                route = "parameter search"
            else:
                usable = [
                    r
                    for r in samples
                    if "travel" in r and r["peak"] <= 15 and r["tilt"] <= 12
                ]
                if usable:
                    model = fit(
                        usable, plan["degree"], len(usable) >= plan["local_min"]
                    )
                    route = "local residual" if model["radial"] else "regression"
                    # Compare against a retrieved law on the same support.
                    if known and not model["radial"]:
                        mae = np.mean(
                            [abs(predict(law, r["v"])[0] - r["travel"]) for r in usable]
                        )
                        if mae <= model["cv"] + policy.tolerance:
                            model = law
                            route = "retain"
                    chosen = program(model, min(0.006, cap), retreat=initial["retreat"])
            if i >= 2 and all(
                r["ok"] and abs(r["error"]) <= policy.tolerance for r in samples[-2:]
            ):
                route += " / converged"
                break
    # Validation may veto the proposal, never supplies a regression target.
    checks = [
        trial("validation", 10 + i, dict(chosen, speed=min(a, cap)))
        for i, a in enumerate([0.0073, 0.0044, 0.0058][: policy.validation])
    ]
    valid = all(r["ok"] for r in checks)
    if not valid and samples and all(r["ok"] for r in samples[:1]):
        chosen = initial
        route += " / fallback"
    return chosen, dict(
        plans=plans,
        route=route,
        cap=cap,
        validated=valid,
        support=[r["source"] for r in samples],
        validation=[r["source"] for r in checks],
    )
