"""Public-only contact identification, residual control and consolidation.

The gate sees a callback returning estimated skill quality on copied 20 Hz
packets. No success flag, task label, configuration or state enters it.
"""

import math

import numpy as np

from ..v7_2 import learner as laws
from ..v8_1 import learner as rl

# V8 fixed-prior speed and guard, with the median of the supported latencies.
COLD = dict(laws.fixed(0.0052, 0.008), lag=0.15)
SEARCH = dict(
    warn=9.05,
    abort=12.25,
    sigma=1.17,
    expand=1.1,
    shrink=0.62,
    generations=2,
    stop=1.85,
)
ZERO = [0.0] * 4


def signature(obs):
    """Seven contact intervals. Compare apparent marker travel to TCP travel."""
    z = np.asarray(obs)
    contacts = np.flatnonzero(z[:, 9] > 0.04)
    if not len(contacts) or contacts[0] + 7 >= len(z):
        return None
    i = int(contacts[0])
    origin = float(np.mean(z[:i, 3]))
    movement = float(np.mean(z[i + 6 : i + 8, 3])) - origin
    increment = max(0.0005, (z[i + 7, 0] - z[i, 0]) / 7)
    return dict(
        gap_m=float(origin - z[i, 0]),
        lag_ticks=float(6.5 - movement / increment),
        load_n=float(np.mean(z[i + 1 : i + 8, 9])),
    )


def distance(a, b):
    return math.hypot(
        (a["gap_m"] - b["gap_m"]) / 0.003,
        a["lag_ticks"] - b["lag_ticks"],
        (a["load_n"] - b["load_n"]) / 0.5,
    )


def nearest(entries, scope):
    return min(entries, key=lambda e: distance(e["scope"], scope))


def identify(sample, scope, entries, reuse):
    """Fit lag and coast/rebound from a short pulse, optionally reusing a prior."""
    prior, theta = None, ZERO
    borrowed = False
    if entries:
        candidate = nearest(entries, scope)
        if distance(scope, candidate["scope"]) <= 3 * reuse:
            prior = candidate["base"]["lag"]
            theta = candidate["theta"]
            borrowed = True
    base = rl.parametric_law(sample, dict(tau=prior), laws.PARENT)
    # Express the signed release correction as a length at probe speed.
    base["margin"] = float(
        np.clip(
            base["margin"] + base["gain"] * sample.get("release_speed", 0), 0.001, 0.004
        )
    )
    base["gain"] = 0.0
    return dict(scope=scope, base=base, theta=list(theta)), borrowed


class Controller(rl.Controller):
    """Dispatch once from the live prefix, with no task or device identifier."""

    def __init__(self, entries):
        super().__init__(COLD.copy(), rl.SAFE, None, SEARCH)
        self.entries = entries
        self.packets = []
        self.selection = self.scope = None

    def __call__(self, o):
        self.packets.append(
            [*o["tcp"], *o["tip"], *o["pivot"], o["force"], *o["vector"]]
        )
        if (
            self.drive.contact is not None
            and len(self.packets) == self.drive.contact + 8
        ):
            self.scope = signature(self.packets)
            if self.entries:
                entry = nearest(self.entries, self.scope)
                self.selection = self.entries.index(entry)
                self.drive.p = entry["base"]
                self.drive.cap = min(self.drive.p["speed"], 0.0075)
                self.weights = dict(theta=entry["theta"])
        # Re-approaching the object from the side after a slip is unsafe.
        # Unload with the same nine-command retreat as the V8.1 shield.
        if (
            self.shield.event is None
            and self.drive.phase == 2
            and self.drive.contact is not None
            and self.drive.release is None
            and abs(o["tcp"][1] - o["tip"][1]) > 0.012
            and all(p[9] < 0.04 for p in self.packets[-3:])
        ):
            self.shield.termination = "shield_abort"
            self.shield.abort_requested = True
            self.shield.event = dict(
                t=o["time"],
                tcp=o["tcp"],
                force=o["force"],
                kind="contact_loss",
                peak=self.shield.peak,
                peak_tcp=self.shield.peak_tcp,
            )
        act = super().__call__(o)
        # Voluntarily end a completed withdrawal if the delayed marker has
        # settled. This is a failure, never a substitute for the physics judge.
        if (
            self.shield.event is None
            and self.drive.release is not None
            and len(self.packets) - self.drive.release["tick"] > 17
        ):
            tail = np.asarray(self.packets[-6:])
            if max(tail[:, 9]) < 0.04 and np.ptp(tail[:, 3]) < 0.003:
                self.finished = True
                self.termination = "released_miss"
        return act


def quality(obs, event):
    """Continuous replay metric from the same instrument stream as training."""
    record = rl.evaluate(obs, event, SEARCH["warn"], 0.08)
    return float(np.clip(record["score"] / 2, 0, 1))


def conflict(a, b):
    return min(
        1.0,
        max(
            abs(a["base"]["lag"] - b["base"]["lag"]) / 0.2,
            abs(a["base"]["margin"] - b["base"]["margin"]) / 0.003,
            float(np.linalg.norm(np.subtract(a["theta"], b["theta"]))) / 1.8,
            distance(a["scope"], b["scope"]) / 4,
        ),
    )


class ConsolidationGate:
    """Stage an overwrite. Roll it back on paired old-skill replay loss."""

    def __init__(self, policy):
        self.p = policy

    def update(self, entries, candidate, accepted, replay):
        if not accepted:
            return entries, dict(action="rollback", comparisons=[], reason="validation")
        if not entries:
            return [candidate], dict(action="initialize", comparisons=[])
        n = math.ceil(len(entries) * self.p["replay"])
        risk = [conflict(old, candidate) for old in entries]
        order = sorted(
            range(len(entries)),
            key=lambda i: (
                -risk[i],
                -np.linalg.norm(np.subtract(entries[i]["theta"], candidate["theta"])),
            ),
        )
        comparisons = []
        # Samples are separate old support layouts. Never use a matrix trial.
        for i in order[:n]:
            before = replay(i, entries)
            after = replay(i, [candidate])
            comparisons.append(
                dict(slot=i, before=before, after=after, loss=before - after)
            )
        rollback = any(c["loss"] > self.p["tolerance"] for c in comparisons)
        # Unsupported or divergent scopes may retain their own copy even
        # when replay happened to be benign on the selected old layouts.
        isolate = max(risk) >= self.p["isolate"]
        if rollback or isolate:
            updated = [*entries, candidate]
            action = "rollback_and_isolate" if rollback else "isolate"
        else:
            updated = [dict(candidate, scope=e["scope"]) for e in entries] + [candidate]
            action = "shared_update"
        return updated, dict(action=action, comparisons=comparisons, risk=risk)
