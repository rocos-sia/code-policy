"""Host-only episode port. Layout, force history and qpos never enter learner input."""

from pathlib import Path
from copy import deepcopy
import json
import math
import numpy as np
from ..v6 import lever_env, runtime
from . import physics, student
from .stores import digest, file_sha

ROOT = Path(__file__).resolve().parents[3]
LOG = ROOT / "logs/rsi-v7"
LIB = ROOT / "skill_library/v7"
V6 = ROOT / "skill_library/branches/library-v6-20261227-204735"
PROFILE = "marker-loop-v1"


def dump(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True, indent=2)


def old_skill():
    key = json.loads((V6 / "index.json").read_text())["published"]["orient_and_release"]
    return json.loads((V6 / f"{key}.json").read_text())["program"]


class Pivot:
    """Adaptor for the frozen V6 tangent graph. No access to marker age."""

    def __init__(self, p):
        self.graph = runtime.Controller(deepcopy(p["graph"]))
        self.model = p.get("model")
        self.history = []

    def __call__(self, o):
        o = dict(o, stamp=o["time"])
        r = np.subtract(o["tip"], o["pivot"])[:2]
        if not self.history:
            self.radius = float(np.linalg.norm(r))
        angle = o["direction"] * (o["goal"] - math.atan2(r[1], r[0]))
        self.history.append(self.radius * angle)
        if self.model:
            v = student.velocity(self.history)
            d = student.predict(self.model, v)[0]
            self.graph.states[2]["threshold"] = max(0.0, min(0.3, d / self.radius))
        return self.graph(o)


def make_case(
    kind, seed, delay, mass=0.12, friction=0.3, damping=2.5, stick=0.0, robot="isolated"
):
    c = dict(
        kind=kind,
        seed=seed,
        delay=delay,
        mass=mass,
        friction=friction,
        damping=damping,
        stick=stick,
        robot=robot,
    )
    return dict(c, case=digest(c))


def scene(c, j):
    seed = c["seed"]
    index = seed * 100 + j
    if c["kind"] == "lever":
        return dict(lever_env.make_layout(seed, index), delay=c["delay"])
    # Support, independent validation, and held-out positions use disjoint seeds.
    distances = [
        0.076,
        0.087,
        0.081,
        0.084,
        0.069,
        0.075,
        0.083,
        0.071,
        0.082,
        0.078,
        0.074,
        0.079,
    ]
    d = (
        distances[j]
        if j < len(distances)
        else (0.094 if j % 2 == 0 else 0.103) + 0.002 * (j % 3)
    )
    return physics.layout(
        c["kind"],
        seed,
        index,
        c["delay"],
        c["mass"],
        c["friction"],
        c["damping"],
        d,
        stick=c["stick"],
    )


def simulate(kind, layout, p):
    if kind == "lever":
        ctrl = Pivot(p)
        result = lever_env.run(layout, ctrl)
        q = result["final_qpos"][-1]
        scale = layout["length"] * layout["direction"]
        result.update(
            error_m=(q - layout["goal"]) * scale,
            velocity_m_s=math.radians(result["velocity_deg_s"]) * scale,
            tilt_deg=0.0,
        )
        for row in result["trace"]:
            row["checks"] = [
                [(a - layout["goal"]) * scale, v * scale, 0.0]
                for a, v in row["hinge_rad"]
            ]
        return result, ctrl.history, {}
    ctrl = student.Controller(p)
    result = physics.run(layout, ctrl)
    return (
        result,
        ctrl.history,
        student.measure(result["trace"], ctrl.release, result["error_m"]),
    )


class Port:
    def __init__(self, path, day, phase, c, arm):
        self.path = path
        self.c = c
        self.tags = dict(day=day, phase=phase, kind=c["kind"], case=c["case"], arm=arm)
        self.rows = []

    def __call__(self, role, index, p):
        layout = scene(self.c, index)
        result, hist, b = simulate(self.c["kind"], layout, p)
        trace = result.pop("trace")
        key = digest([self.tags, len(self.rows), index, p])
        name = "traces/" + key + ".npz"

        def flat(field):
            return [x for t in trace for x in t[field]]

        forces = flat("forces_n")
        assert len(forces) == result["steps"]
        with (self.path / name).open("xb") as f:
            np.savez_compressed(
                f,
                qpos=[t["qpos"] for t in trace] + [result.pop("final_qpos")],
                forces=forces,
                contact=np.asarray(flat("contact_steps"), dtype=int),
                tilt=[t.get("tilt_deg", 0.0) for t in trace],
                checks=flat("checks"),
                action=[t["action"] for t in trace],
                remaining=hist,
                obs=[
                    t["obs"]["tcp"]
                    + t["obs"]["pivot"]
                    + t["obs"]["tip"]
                    + [t["obs"].get("force", 0.0)]
                    for t in trace
                ],
            )
        obs = dict(
            b,
            speed=p["speed"],
            error=result["error_m"],
            peak=result["peak_n"],
            tilt=result["tilt_deg"],
            ok=result["safe_success"],
            steps=result["steps"],
            source=key,
        )
        self.rows.append(
            dict(
                self.tags,
                **result,
                layout=layout,
                role=role,
                index=index,
                speed=p["speed"],
                program=p,
                trace=name,
                trace_sha256=file_sha(self.path / name),
                source=key,
                features=obs,
            )
        )
        return obs
