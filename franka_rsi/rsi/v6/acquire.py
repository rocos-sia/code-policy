"""Engineered P0. Receives serialized support summaries and public trajectories only."""

from dataclasses import asdict, dataclass
from itertools import product
import math

import numpy as np

from ..toolbox import LearningToolSpec, TeacherSpec
from .baselines import instruction, planar_push
from .channels import PUBLIC
from .runtime import LIMIT


@dataclass(frozen=True)
class LearningPlan:
    stage: str
    hypothesis: str
    prediction: str
    comparison: str
    route: str
    tool: dict | None
    teacher: dict | None
    observations: tuple
    budget: dict
    stop: str
    settings: dict

    def export(self):
        return asdict(self)


def diagnose(trajectories):
    """Only the marker stream and TCP are used, even for force-aborted trials."""
    changes, delays, errors, radii, gaps, arcs = [], [], [], [], [], []
    for trace in trajectories:
        records = [t["obs"] for t in trace]

        def angle(o):
            xy = np.subtract(o["tip"], o["pivot"])
            return math.atan2(xy[1], xy[0])

        o = records[-1]
        start = angle(records[0])
        changes.append(o["direction"] * (angle(o) - start))
        errors.append(o["direction"] * (o["goal"] - angle(o)))
        delays.append(o["time"] - o["stamp"])
        arcs.append(abs(o["goal"] - start))
        radii.append(math.dist(o["tip"][:2], o["pivot"][:2]))
        # Estimate separation from the first sustained motion in the observed movie.
        for i in range(3, len(records)):
            if abs(angle(records[i]) - start) > 0.045:
                gaps.append(math.dist(records[i - 2]["tip"], records[i - 2]["tcp"]))
                break
    return dict(
        progress=float(np.mean(changes)),
        residual=float(np.median(errors)),
        lag=float(np.mean(delays)),
        radius=float(np.mean(radii)),
        excursion=float(np.mean(arcs)),
        separation=float(np.median(gaps)) if gaps else None,
    )


def decide(summary, history, left):
    """Choose information, a new representation, another fit, or termination."""
    stage = (
        "contact"
        if summary["progress"] < 0.1
        else "tracking"
        if abs(summary["residual"]) > 0.1
        else "release"
    )
    best = max((r["safe_sr"] for r in history if r["route"] in ("program", "bc", "dagger")), default=0.0)
    tried = [r["route"] for r in history]
    probe = next((r for r in history if r["route"] == "probe"), None)
    fit = next((r for r in reversed(history) if r["route"] in ("bc", "dagger")), None)
    hypothesis = "loss of contact or delayed markers"
    prediction = "reducing speed improves lag but cannot restore an incompatible path"
    settings = {}
    route, why = "stop", ""
    if summary["baseline"] >= 0.8:
        why = "existing coverage"
    elif left["calls"] <= 1 or left["steps"] < 19200:
        why = "preserve independent support validation"
    elif best >= 0.999 and tried.count("program") >= 2:
        why = "safe support coverage after comparing alternate structures"
    elif best >= 0.999 and fit:
        why = "independent support fit succeeded"
    elif len([r for r in tried if r != "probe"]) >= 6:
        why = "two bounded waves exhausted"
    elif not probe and (summary["lag"] > 0.01 or summary["overloads"] or stage == "tracking"):
        route = "probe"
        settings = dict(speed=0.003, paired=2)
    else:
        relative = (probe or summary)["progress"] / max(0.05, summary["excursion"])
        price = left["teacher"] >= 3200 and left["steps"] >= 22400 and left["calls"] >= 3
        coherent = (
            0.0 < summary["radius"]
            and summary["excursion"] > 0.12
            and (relative < 0.75 or summary["separation"] is not None)
        )
        if fit and fit.get("deviation", 0) > 3.0 and "dagger" not in tried and price:
            route = "dagger"
        elif coherent and (tried.count("program") < 2 or best >= 0.5 and tried.count("program") < 3):
            route = "program"
            hypothesis = "a fixed translation axis loses normal alignment"
            prediction = "a coordinate frame consistent with measured displacement increases retained motion"
            settings = dict(
                search_rank=tried.count("program"), frames=["world", "chord", "radial", "tangent"]
            )
        elif not fit and price:
            route = "bc"
        elif tried.count("program") < 3 and summary["radius"] > 0:
            route = "program"
            settings = dict(
                search_rank=tried.count("program"), frames=["world", "chord", "radial", "tangent"]
            )
        else:
            why = "no affordable untested repair with observable inputs"
    teacher = None
    if route in ("bc", "dagger"):
        hypothesis = "local command mismatch on visited states"
        prediction = "supervised correction reduces normalized distribution shift and raises SafeSR"
        residual = summary["progress"] > 0.5
        teacher = TeacherSpec(
            "privileged_sim", True, "residual_delta" if residual else "action_target"
        ).to_dict()
        settings = dict(
            source="existing",
            window=[0.8 if residual else 0.0, 8.0],
            trigger="student deviation > 3" if route == "dagger" else "no effective geometric repair",
            output="residual" if residual else "bc",
            episodes=2,
        )
    tool_name = {
        "probe": "evaluate_skill",
        "program": "modify_code",
        "bc": "train_residual_bc",
        "dagger": "train_residual_dagger",
    }.get(route)
    cap = {"probe": 3200, "program": 6400, "bc": 9600, "dagger": 9600, "stop": 0}[route]
    tool = LearningToolSpec(tool_name, tuple(PUBLIC), cap).to_dict() if tool_name else None
    return LearningPlan(
        stage,
        hypothesis,
        prediction,
        "same training starts versus frozen linear push",
        route,
        tool,
        teacher,
        PUBLIC,
        dict(remaining=left, cap=cap),
        why,
        settings,
    )


def synthesize(summary, settings, previous):
    """Search mutations of the available push graph; no sequence of desired poses.

    Rank coordinate frames by alignment with admissible local displacements of
    a marker at fixed distance from a reference. Search offsets, transition
    predicates and release edges using the preceding physical support results.
    """
    arc = summary["excursion"]
    grid = np.linspace(-arc / 2, arc / 2, 15)
    path = np.stack([np.cos(grid), np.sin(grid)], axis=1)
    displacements = np.diff(path, axis=0)
    displacements /= np.linalg.norm(displacements, axis=1)[:, None]
    bases = {
        "chord": [0.0, 1.0],
        "radial": path[:-1],
        "tangent": path[:-1, ::-1] * [-1.0, 1.0],
        "world": [1.0, 0.0],
    }
    alignment = {k: float(np.mean(np.sum(displacements * bases[k], axis=1))) for k in settings["frames"]}
    gap = np.clip(summary["separation"] or 0.026, 0.022, 0.031)
    # Candidate edits inherit the approach/clearance and all movement bounds.
    # Move one action plus the measured sensor age inside the contact envelope.
    advance = LIMIT * (1.0 + min(1.0, summary["lag"] * 10))
    rank = settings["search_rank"]
    nominal = max(0.006, float(gap - advance))
    if previous:
        best = max(previous, key=lambda r: (r["safe_sr"], -r["overloads"], -abs(r["residual"])))
        nominal = max(0.004, nominal + float(np.clip(-best["residual"] * 0.01, -0.005, 0.005)))
    choices = []
    for axis, origin, guard, withdraw in product(
        settings["frames"], ["tip", "goal"], ["remaining", "marker_near"], ["reverse", "lift"]
    ):
        score = alignment[axis] + (0.25 if (origin == "tip") == (arc > 0.6) else 0.0)
        score += 0.08 * (guard == "remaining") + 0.06 * (withdraw == "reverse")
        choices.append((score, axis, origin, guard, withdraw))
    _, axis, origin, guard, withdraw = sorted(choices, reverse=True)[rank]
    program = planar_push()
    states = program["states"]
    for s in states[:2]:
        s["frame"] = axis
    tolerance = np.clip(0.02 + summary["lag"] * 0.36, 0.02, 0.06)
    threshold = float(tolerance * (summary["radius"] if guard == "marker_near" else 1))
    speed = LIMIT if arc * summary["radius"] > 0.13 else states[2]["speed"]
    states[2] = instruction(origin, axis, [-nominal, 0.0, 0.0], speed, guard, threshold)
    if withdraw == "reverse":
        states[-1] = instruction("tcp", axis, [-states[0]["offset"][2], 0.0, 0.0])
    return program, dict(
        alignment=alignment,
        choices=len(choices),
        rank=rank,
        gap=float(gap),
        advance=float(advance),
        stop=threshold,
    )
