"""M5 retains the actual V9.1 single-clock Panda, cross-bolts and physical judge."""

import json
import numpy as np
from .clock import Mailbox
from ..v9_1 import interlock_chain_env as env
from ..v9_1.composer import Composer
from . import METHODS, LIB
from .guards import SafeDescentGuard


class VaultPolicy(Composer):
    def __init__(self, method, delay):
        base = json.loads(
            (LIB / ("U0.json" if method == METHODS[1] else "chain-1.json")).read_text()
        )
        super().__init__(
            base["policy"], base["knowledge"] if method != METHODS[1] else {}, "U1"
        )
        self.limiter.enabled = method != METHODS[1]
        self.safe = method in METHODS[2:]
        self.descent = SafeDescentGuard()
        self.method = method
        self.mail = Mailbox(method, delay)
        self.delay = delay
        self.calls = 0
        self.transit = self.descending = False
        self.shift = 0

    def attempt(self, k, **kw):
        self.shift = 0
        self.transit = not kw.get("initial") and kw.get("weights") is None
        if self.safe and self.transit:
            self.shift = self.descent.approach(self.o["poses"], k)
            if self.shift is None:
                self.log("no_clearance", k)
                raise env.End
        return super().attempt(k, **kw)

    def local(self, k):
        o = super().local(k)
        # Translate only the staging waypoint, never the measured contact phase.
        if self.shift and self.transit:
            o["tip"][0] += self.shift
        return o

    def move(self, a, record=None):
        if (
            self.safe
            and self.transit
            and self.o["force"] > 0.2
            and (record is None or getattr(self, "descending", False))
        ):
            super().move(self.descent.normal(self.o["vector"]))
            if self.o["force"] > 0.2:
                raise env.End
            return
        if record is not None:
            self.transit = False
        self.descending = self.transit and a[2] < -0.001
        if self.shift and self.transit and a[2] < -0.001:
            a = a * min(1, 0.003 / abs(a[2]))
        super().move(a, record)

    def execute(self, o, advance):
        if self.method == METHODS[0]:
            self.o = o
            self.advance = advance
            # Static plan from the initial geometry, fixed increments per API call.
            keys = sorted(
                set(o["poses"]) - {"target"},
                key=lambda k: np.linalg.norm(
                    np.subtract(o["poses"][k]["pos"], o["goal"])
                ),
                reverse=True,
            )
            for k in keys + ["target"]:
                self.calls += 1
                self.mail.submit(round(self.o["time"] * 20), "vault", k)
                p = o["poses"][k]
                axis = np.array(p["axis"])
                start = p["pos"] - 0.045 * axis
                self.log("select", k)
                for _ in range(self.delay):
                    self.move([0, 0, 0])
                high = np.array(self.o["tcp"])
                high[2] = 0.215
                for point in (high, start + [0, 0, 0.045], start):
                    delta = point - self.o["tcp"]
                    n = max(1, int(np.ceil(np.linalg.norm(delta) / 0.003)))
                    for _ in range(n):
                        self.move(delta / (0.4 * n))
                for _ in range(65 if k != "target" else 130):
                    self.move(0.002 * axis)
                for _ in range(12):
                    self.move(-0.004 * axis)
            return
        self.mail.submit(0, "vault", "target")
        self.calls = int(self.method != METHODS[3])
        super().execute(o, advance)

    def rank(self, focus, options, visited):
        # Concurrent deliberate route selection starts at probe onset.
        # If the result has not arrived, use the nearest visible coupling.
        job = self.mail.poll(round(self.o["time"] * 20))
        if not job or job["strategy"] != "probe_and_rank":
            return min(
                options,
                key=lambda k: np.linalg.norm(self.origin[k] - self.origin[focus]),
            )
        return super().rank(focus, options, visited)


def run(i, method, delay):
    seed = 159170875 if i == 0 else 10100000 + i
    c = env.scene(seed, "drift" if i % 2 == 0 else "nominal", True)
    agent = VaultPolicy(method, delay)
    ep, t = env.roll(c, agent)
    marks = [[0, 0]]
    keys = sorted(set(c["pos"]) - {"target"})
    for j, q in enumerate(t["qpos"]):
        pos = dict(zip(keys, q[-3:]))
        cleared = sum(pos[k] > v for k, v in c["clearance"].items())
        progress = 25 * cleared
        if cleared == 2 and q[9] > c["vault"]["first"]:
            progress = 75
        if cleared == 2 and abs(q[9] - c["vault"]["distance"]) < 0.005:
            progress = 90
        if progress > marks[-1][1]:
            marks.append([min(j * 10, ep["steps"]), progress])
    if ep["reason"] == "success":
        marks.append([ep["steps"], 100])
    selected = [(e["step"], e["mech"]) for e in agent.events if e["event"] == "select"]
    wrong = 0
    for j, (s, k) in enumerate(selected):
        stop = selected[j + 1][0] if j + 1 < len(selected) else ep["steps"]
        h = t["contacts"][s:stop]
        wrong += int(np.any((h >= 0) & (h != ["target", *keys].index(k))))
    return (
        dict(
            seed=seed,
            events=marks,
            reason=ep["reason"],
            steps=ep["steps"],
            budget=env.LIMIT,
            peak_n=float(ep["peak_n"]),
            reroutes=agent.descent.reroutes,
            retreats=agent.descent.retreats,
            adjacent=wrong,
            shield=agent.aborts,
            brain_calls=agent.calls,
            residual=len(agent.trials),
            select=selected,
            plans=agent.mail.events,
        ),
        t,
        c,
    )
