"""Frozen local learner. Only public summaries and a bounded trial port."""

from dataclasses import replace
import math

import numpy as np

from . import acquire, trainer
from .baselines import planar_push
from .channels import PUBLIC
from .runtime import LIMIT

PARENT = {"probe": True, "minimum_structures": 2, "condition": None}
FIXED = {"probe": False, "minimum_structures": 2, "condition": None, "fixed": True}


def describe(traces):
    """Express Cartesian travel and error in decimetres, angular travel in radians."""
    if traces[0][0]["obs"]["frame"] == "world":
        return acquire.diagnose(traces)
    lag, gaps, distance, residual = [], [], [], []
    for trace in traces:
        obs = [r["obs"] for r in trace]
        start = np.array(obs[0]["tip"])
        axis = np.subtract(obs[0]["pivot"], start)
        length = np.linalg.norm(axis)
        axis /= max(length, 1e-8)
        distance.append(length / 0.1)
        o = obs[-1]
        residual.append(float(np.dot(np.subtract(o["pivot"], o["tip"]), axis) / 0.1))
        lag.append(o["time"] - o["stamp"])
        for i, o in enumerate(obs):
            if np.dot(np.subtract(o["tip"], start), axis) > 0.004:
                prev = obs[max(0, i - 1)]
                gaps.append(math.dist(prev["tip"], prev["tcp"]))
                break
    return dict(
        progress=float(np.mean(distance) - np.mean(residual)),
        residual=float(np.median(residual)),
        lag=float(np.mean(lag)),
        radius=0.1,
        excursion=float(np.mean(distance)),
        separation=float(np.median(gaps)) if gaps else None,
        cartesian=True,
    )


def condition(state):
    return [
        "tracking" if abs(state["residual"]) > 0.1 else "release",
        "observed" if state.get("separation") else "unobserved",
        "delayed" if state["lag"] > 0.01 else "current",
    ]


def decide(params, state, history, left, memories=()):
    """History can replace an uninformative probe, but never the stop test."""
    branch = params["condition"] is None or params["condition"] == condition(state)
    rule = params if branch else PARENT
    observed = next((m for m in memories if m["condition"] == condition(state)), None)
    skip = not rule["probe"] or (observed and observed["probe_gain"] <= 0)
    effective = list(history)
    if skip and not any(r["route"] == "probe" for r in effective):
        effective.insert(
            0, dict(route="probe", progress=state["progress"], retrieved=bool(observed))
        )
    plan = acquire.decide(state, effective, left)
    programs = [h for h in history if h["route"] == "program"]
    if plan.stop:
        return plan
    if len(programs) >= rule["minimum_structures"] and any(
        p["n"] >= 4 and p["safe_sr"] == 1 and not p["overloads"] for p in programs
    ):
        return replace(
            plan,
            route="stop",
            stop="paired support saturated, no expected gain from resampling",
            tool=None,
            teacher=None,
            settings={},
        )
    if rule.get("fixed"):
        if len(programs) >= rule["minimum_structures"]:
            return replace(
                plan,
                route="stop",
                stop="fixed search complete",
                teacher=None,
                tool=None,
                settings={},
            )
        plan = replace(
            plan,
            route="program",
            teacher=None,
            tool=acquire.LearningToolSpec("modify_code", PUBLIC, 6400).to_dict(),
            settings=dict(
                search_rank=len(programs),
                frames=["world", "chord", "radial", "tangent"],
            ),
        )
    if plan.route == "program" and state.get("cartesian"):
        plan = replace(
            plan,
            hypothesis="terminal offset or latency error",
            prediction="stop on projected marker displacement and compare retreat geometry",
        )
    return plan


def synthesize(state, settings, previous):
    if not state.get("cartesian"):
        return acquire.synthesize(state, settings, previous)
    # Mutate a straight push graph using the observed contact gap and marker age.
    gap = float(np.clip(state["separation"] or 0.026, 0.016, 0.04))
    speed = min(LIMIT, max(0.003, gap / 4))
    horizon = 0.05 + state["lag"]
    stop = speed * horizon * 5
    if previous:
        best = max(
            previous, key=lambda p: (p["safe_sr"], -p["overloads"], -abs(p["residual"]))
        )
        stop -= best["residual"] * 0.1
    stop = float(np.clip(stop, 0.0001, 0.014))
    grid = [
        (axis, origin, exit_mode)
        for axis in settings["frames"]
        for origin in ("tip", "goal")
        for exit_mode in ("reverse", "lift")
    ]
    rank = settings["search_rank"]
    axis, origin, exit_mode = sorted(
        grid, key=lambda x: (x[0] != "chord", x[1] != "tip", x[2] != "reverse")
    )[rank]
    p = planar_push()
    states = p["states"]
    offset = max(0.004, gap - 2 * speed)
    states[2].update(
        origin=origin,
        frame=axis,
        offset=[-offset, 0.0, 0.0],
        speed=speed,
        until="remaining",
        threshold=stop,
    )
    if exit_mode == "reverse":
        states[3].update(frame=axis, offset=[-0.055, 0.0, 0.0])
    return p, dict(gap=gap, horizon=horizon, stop=stop, choices=len(grid), rank=rank)


def learn(params, trial, memories=()):
    """One independent student, one problem. trial only returns sanitized data."""
    initial = dict(program=planar_push(), weights=None)
    base, traces = trial("initial", initial, 4)
    state = dict(
        **describe(traces), baseline=base["safe_sr"], overloads=base["overloads"]
    )
    history, proposals, plans, samples = [], [], [], []
    model = None
    for i in range(9):
        plan = decide(params, state, history, trial.left(), memories)
        event = dict(plan=plan.export(), inputs=state, history=list(history))
        plans.append(event)
        trial.log(event)
        if plan.stop:
            break
        tag = f"{i}-{plan.route}"
        settings = plan.settings
        p, w = None, None
        if plan.route == "probe":
            p = planar_push(speed=settings["speed"])
        elif plan.route == "program":
            p, info = synthesize(
                state, settings, [h for h in history if h["route"] == "program"]
            )
            trial.log(dict(search=info))
        else:
            dagger = plan.route == "dagger"
            demo, obs = trial(tag + "-demo", model if dagger else None, 2, labels=True)
            nominal = planar_push() if settings["output"] == "residual" else None
            samples.extend(
                trainer.samples(obs, nominal, settings["window"], source="train")
            )
            verdict, p, w = trainer.fit(
                samples, demo["safe_sr"], state["baseline"], nominal
            )
            trial.log(dict(realizability=verdict.to_dict(), samples=len(samples)))
            if not verdict.realizable:
                history.append(dict(route=plan.route, refused=True, safe_sr=0.0))
                continue
            model = dict(program=p, weights=w)
        proposal = dict(program=p, weights=w)
        stats, traces = trial(tag, proposal, 2 if plan.route == "probe" else 4)
        record = dict(route=plan.route, **stats, **describe(traces))
        if w:
            record["deviation"] = max(trainer.deviation(w, t) for t in traces)
        history.append(record)
        if plan.route != "probe":
            proposals.append((record, proposal))
    metric = lambda r: (r["safe_sr"], -r["overloads"], -abs(r["residual"]), -r["steps"])
    best, student = max(
        proposals, key=lambda item: metric(item[0]), default=(base, initial)
    )
    if metric(dict(base, residual=state["residual"])) > metric(
        dict(residual=state["residual"]) | best
    ):
        best, student = base, initial
    check, _ = trial("validation", student, 2, validate=True)
    return dict(
        student=student,
        initial=base,
        state=state,
        history=history,
        plans=plans,
        selected=best,
        check=check,
        met=check["safe_sr"] >= 0.8 and not check["overloads"],
        sample_count=len(samples),
    )
