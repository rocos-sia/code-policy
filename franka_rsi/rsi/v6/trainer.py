"""Local linear BC, residual fitting and deviation-triggered dataset aggregation."""

import numpy as np

from ..toolbox import RealizabilityCheck
from .channels import Channels
from .runtime import Controller, features


def samples(episodes, nominal=None, window=(0.0, 8.0), *, source):
    if source != "train":
        raise PermissionError("teacher labels allowed only on training layouts")
    rows = []
    for trace in episodes:
        baseline = Controller(nominal) if nominal else None
        last_tip = trace[0]["obs"]["tip"]
        previous = [0.0, 0.0, 0.0]
        for event in trace:
            obs = Channels.standard().observation(event["obs"])
            base = baseline(obs) if baseline else [0.0, 0.0, 0.0]
            if window[0] <= obs["time"] <= window[1]:
                x = features(obs, last_tip, previous)
                label = np.asarray(event["label"]) - base
                rows.append(
                    dict(
                        obs=obs,
                        previous_tip=last_tip,
                        previous_action=previous,
                        x=x.tolist(),
                        nominal=base,
                        y=label.tolist(),
                    )
                )
            last_tip = obs["tip"]
            previous = event["action"]
    return rows


def realizability(rows, teacher_sr, student_sr):
    if not rows:
        raise ValueError("no demonstrations")
    x = np.array([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows])
    if (
        x.shape != (len(rows), 12)
        or y.shape != (len(rows), 3)
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("invalid samples")
    # A millimetre of geometric ambiguity and less than one mm of command
    # ambiguity define the same local state. Check both history and frame.
    spread = 0.0
    for i in range(len(x)):
        group = y[np.max(np.abs(x - x[i]), axis=1) <= 0.00075]
        if len(group) > 1:
            spread = max(spread, float(np.linalg.norm(np.std(group, axis=0))))
    hints = (
        ()
        if spread <= 0.003
        else ("Conflicting corrections in world frame even with one-step history. Probe lag or refuse.",)
    )
    return RealizabilityCheck(teacher_sr, student_sr, teacher_sr - student_sr, spread, not hints, hints)


def fit(rows, teacher_sr, student_sr, nominal=None):
    verdict = realizability(rows, teacher_sr, student_sr)
    if not verdict.realizable:
        return verdict, None, None
    x = np.array([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows])
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.0001)
    design = np.column_stack([(x - mean) / scale, np.ones(len(x))])
    coef = np.linalg.solve(design.T @ design + 0.01 * np.eye(13), design.T @ y)
    model = dict(
        coef=coef.tolist(), scale=scale.tolist(), mean=mean.tolist(), label_mean=y.mean(axis=0).tolist()
    )
    program = dict(states=nominal["states"] if nominal else [], model="residual" if nominal else "bc")
    Controller(program, model)
    return verdict, program, model


def deviation(weights, public_trace):
    """Distance in the demonstration's normalized input coordinates."""
    prev = public_trace[0]["obs"]["tip"]
    act = [0.0, 0.0, 0.0]
    scores = []
    for row in public_trace:
        x = features(row["obs"], prev, act)
        scores.append(max(abs((x - weights["mean"]) / weights["scale"])))
        prev, act = row["obs"]["tip"], row["action"]
    return float(np.quantile(scores, 0.9))
