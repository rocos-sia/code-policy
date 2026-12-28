"""Public packet -> bounded TCP increment, no access to the assembly or judge."""

import numpy as np

from .recontact_guard import RecontactGuard
from ..v7.student import bound
from ..v7_2.learner import fixed
from ..v8_1 import learner as tools
from ..v8_1.evolve import DEFAULT


class ContactShield(tools.CompliantSafetyShield):
    """Limit energy on an unknown face before one 20 Hz feedback period elapses."""

    def project(self, o, a):
        travel = self.travel
        last = self.history[-1][1] if self.history else 0.0
        f = o["force"]
        if (
            not self.event
            and travel < 0.0019
            and f >= 2.2
            and (f - last > 0.32 or f >= 3.0)
        ):
            self.event = dict(t=o["time"], force=f, mode="rigid_brake")
            self.abort_requested = True
            self.termination = "shield_abort"
        cmd = super().project(o, a)
        if o["tip"][0] - o["tcp"][0] < 0.0321 or f > 0:
            cmd[0] = min(cmd[0], 0.00050 + max(0.0, travel - 0.0019) * 0.45)
        return cmd


def signature(samples, origin):
    x = np.array(samples)
    f = x[:, 9]
    progress = float(x[:, 3].max() - origin)
    slope = float(np.diff(f, prepend=0).max() / 0.05)
    return dict(
        progress=progress,
        force=float(f.max()),
        slope=slope,
        stiffness=float(f.max() / max(0.0002, progress)),
        contact=x[f.argmax(), :3].tolist(),
    )


class Composer:
    def __init__(self, policy, knowledge, method):
        self.p = policy
        self.k = knowledge if method != "flat_no_library" else {}
        self.blind = method in {"fixed_order_baseline", "matched_blind_order"}
        self.events = []
        self.limiter = RecontactGuard(enabled=method != "v9_legacy_no_guard")
        self.guard_log = []
        self.aborts = 0
        self.trials = []
        self.adjustment = 0.0

    def log(self, event, k, **details):
        self.events.append(
            dict(step=round(self.o["time"] * 200), event=event, mech=k, **details)
        )

    def move(self, a, record=None):
        self.guard_log.append(record if record is not None else [0.0] * 8)
        self.o = self.advance(bound(np.array(a, dtype=float), 0.008))

    def goto(self, point):
        for _ in range(145):
            delta = point - self.o["tcp"]
            if np.linalg.norm(delta) < 0.0035:
                return
            self.move(delta)
        raise RuntimeError("unreachable free-space waypoint")

    def local(self, k):
        o = self.o
        tip = self.rotation @ o["poses"][k]["pos"]
        return dict(
            time=o["time"],
            force=o["force"],
            vector=self.rotation @ o["vector"],
            tcp=self.rotation @ o["tcp"],
            tip=tip,
            pivot=self.goal,
        )

    def attempt(self, k, *, initial=False, weights=None):
        """Transform the same stroke policy into the measured handle frame."""
        self.limiter.reset(
            getattr(self, "last_face", None) if weights is not None else None
        )
        pose = self.o["poses"][k]
        u = np.array(pose["axis"])
        self.rotation = r = np.array([u, [-u[1], u[0], 0], [0, 0, 1]])
        start = np.array(pose["pos"])
        origin = r @ self.origin[k]
        point = r @ start
        self.goal = r @ self.o["goal"] if k == "target" else point + [0.024, 0, 0]
        self.log(
            "select",
            k,
            mode="pulse" if initial else "rl" if weights is not None else "push",
        )
        if not initial and weights is None:
            high = np.array(self.o["tcp"])
            high[2] = start[2] + 0.044
            self.goto(high)
            self.goto(start - 0.045 * u + [0, 0, 0.044])
        cold = not self.k
        lag = self.p["reuse"] * float(self.k.get("lag_s", 0))
        margin = np.clip(self.k.get("stop_m", 0.005), 0.0014, 0.0038)
        program = dict(
            fixed(
                0.0056,
                0.0021 + 0.25 * (margin - 0.0025)
                if not cold
                else 0.008 - self.adjustment,
            ),
            lag=min(0.05, lag),
            tracking=0.9,
            crawl=0.00365,
        )
        pulse = tools.ActiveShortProbe() if initial else None
        drive = tools.Controller(program, tools.SAFE, weights, DEFAULT)
        if weights is not None:
            # The preceding active retreat already left the TCP on this
            # stroke's approach ray. Continue there without a second transit.
            drive.drive.phase = 2
        guard = ContactShield(8.7, 12.0)
        drive.shield = guard
        if pulse:
            pulse.shield = guard
        data = []
        done = 0
        result = "unresolved"
        for t in range(self.p["ticks"]):
            o = self.local(k)
            data.append([*o["tcp"], *o["tip"], *o["pivot"], o["force"], *o["vector"]])
            progress = o["tip"][0] - origin[0]
            guard_travel = progress if k == "target" else o["tip"][0] - point[0]
            guard.travel = guard_travel
            if weights is not None and drive.drive.phase == 2:
                drive.drive.start = origin
            # A slow guarded approach can consume the V8 pulse's absolute
            # 50-tick expiry before contact. Finish the same short probe on
            # a contact-relative clock so the diagnosis has real load data.
            if pulse and pulse.phase == 2 and t >= 50 and pulse.release_tick is None:
                if pulse.contact_tick is None and o["force"] > 0.04:
                    pulse.contact_tick = t
                    pulse.origin = o["tcp"]
                if pulse.contact_tick is None or (
                    t - pulse.contact_tick < 16
                    and o["tcp"][0] - pulse.origin[0] < 0.010
                ):
                    cmd = guard.project(o, [0.0017, 0, 0])
                else:
                    pulse.release_tick = t
                    pulse.target = o["tcp"] - 0.017 * pulse.u
                    cmd = pulse(o)
            else:
                cmd = pulse(o) if pulse else drive(o)
            if not guard.event and not pulse and t > 0 and drive.drive.phase == 2:
                # The y pad extends farther down the rail than the x pad.
                if (
                    abs(u[1])
                    and o["tip"][0] - o["tcp"][0] < 0.037
                    and guard_travel < 0.0021
                ):
                    cmd[0] = min(cmd[0], 0.00048)
            if guard.event and result == "unresolved":
                self.last_face = o["tcp"][0]
                self.aborts += 1
                sig = signature(data, origin[0])
                is_lock = sig["progress"] < self.p["motion"] and (
                    sig["slope"] >= self.p["slope"]
                    or sig["stiffness"] > self.p["stiffness"]
                )
                result = "block" if is_lock else "barrier"
                self.log(result, k, **sig)
            if not guard.event and not pulse and drive.drive.phase == 3:
                if not done:
                    result = "release"
                    self.log(result, k, progress=float(progress))
                done += 1
                if done > 4:
                    cmd = np.zeros(3)
            # Transits at raised clearance have no stroke axis. Project all
            # feed commands, including the first pulse and every RL retry.
            record = None
            if (pulse.phase if pulse else drive.drive.phase) >= 2 or guard.event:
                cmd[0], record = self.limiter.project(
                    o["force"], o["tcp"][0], cmd[0], retreat=bool(guard.event)
                )
            self.move(r.T @ cmd, record)
            if guard.finished or done >= 13 or (pulse and pulse.finished):
                break
        else:
            self.log("local_budget", k)
            for _ in range(9):
                self.move(-0.004 * u)
        if result == "unresolved":
            sig = signature(data, origin[0])
            result = "block" if sig["progress"] < 0.003 else "release"
            self.log(result, k, **sig)
        return result, data, guard.event

    def rescue(self, k, data):
        """Fit on subsequent physical interactions. No reset between proposals."""
        sig = signature(data, (self.rotation @ self.origin[k])[0])
        if sig["progress"] < self.p["switch"] or sig["force"] < self.p["load"]:
            self.log("hold", k)
            return
        warm = np.asarray(self.k.get("theta", [0.0] * 4)) * self.p["reuse"]
        self.log("switch_rl", k, incumbent=warm.tolist())
        rl = tools.SafeResidualRL(
            dict(
                DEFAULT,
                generations=self.p["generations"],
                sigma=0.17 if np.linalg.norm(warm) > 0.2 else DEFAULT["sigma"],
            )
        )

        def support(w, length, role):
            self.log("proposal", k, theta=w["theta"].tolist())
            _, d, event = self.attempt(k, weights=w)
            return d, event

        rl.fit(
            support,
            dict(peak=sig["force"], force_ramp_slope=sig["slope"]),
            dict(theta=warm),
        )
        self.trials.extend(rl.log)

    def rank(self, focus, options, visited):
        """Prioritize nearby couplings, conditioning on the blocked interface."""
        p = self.p
        e = next(
            ev
            for ev in reversed(self.events)
            if ev["event"] == "block" and ev["mech"] == focus
        )
        strength = min(1.0, e["slope"] / 70.0 + e["stiffness"] / 14000)
        contact = self.rotation.T @ e["contact"]
        point = (1 - p["contact"]) * self.origin[focus] + p["contact"] * contact

        def cost(k):
            local = np.linalg.norm(point - self.origin[k])
            approach = np.linalg.norm(self.o["tcp"] - self.origin[k])
            repeated = sum(
                max(0.0, 0.17 - np.linalg.norm(self.origin[k] - self.origin[h]))
                for h in sorted(set(visited) - {focus, "target"})
            )
            return float(
                p["near"] * local
                + (1 - p["near"]) * approach
                + p["history"] * repeated
                - strength
                * p["coupling"]
                * 0.04
                * (
                    1
                    - abs(
                        np.dot(
                            self.o["poses"][focus]["axis"], self.o["poses"][k]["axis"]
                        )
                    )
                )
            )

        scores = {k: cost(k) for k in options}
        self.log("rank", focus, scores=scores)
        return min(scores, key=scores.get)

    def execute(self, o, advance):
        self.o = o
        self.advance = advance
        self.origin = {k: np.array(v["pos"]) for k, v in o["poses"].items()}
        choices = sorted(set(self.origin) - {"target"})
        result, d, _ = self.attempt("target", initial=True)
        if result == "barrier":
            return self.rescue("target", d)
        if self.blind:
            for k in choices:
                self.attempt(k)
            outcome, d, _ = self.attempt("target")
            if outcome == "barrier":
                self.rescue("target", d)
            return
        stack = ["target"]
        visited = []
        moved = set()
        while stack:
            options = [k for k in choices if k not in moved and k not in stack]
            if not options:
                break
            k = self.rank(stack[-1], options, visited)
            while True:
                visited.append(k)
                result, d, _ = self.attempt(k)
                if result == "barrier":
                    return self.rescue(k, d)
                if result == "block":
                    if (
                        not self.k
                        and len(visited) > 1
                        and visited[-2] in moved
                        and not self.adjustment
                    ):
                        # Cold calibration from a release which failed to
                        # restore motion. Retry within the same physics budget.
                        self.adjustment = 0.0055
                        k0 = visited[-2]
                        self.log("recalibrate", k0, correction=self.adjustment)
                        self.attempt(k0)
                        continue
                    stack.append(k)
                    break
                moved.add(k)
                if not stack:
                    left = self.o["goal"][0] - self.o["poses"][k]["pos"][0]
                    if left > 0.005 and not self.k:
                        self.adjustment = min(0.006, left)
                        self.log("recalibrate", k, correction=self.adjustment)
                        self.attempt(k)
                    self.log("done", k)
                    return
                k = stack.pop()
