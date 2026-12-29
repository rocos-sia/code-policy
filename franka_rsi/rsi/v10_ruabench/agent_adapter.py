"""Typed native chunks and RPent single-arm toolkit dispatch. No direct simulator access."""

import inspect
from dataclasses import asdict
import numpy as np
from .guards import SafeDescentGuard, Feed

TOOLS = (
    "observe",
    "view_env_state",
    "view_camera_meta",
    "back_project",
    "point_at_pixel",
    "move_pose",
    "move_delta",
    "rotate_wrist",
    "rotate_pitch",
    "wait",
    "finish",
    "set_gripper",
    "release",
)


def dispatch(toolkit, name, **params):
    if name not in TOOLS:
        raise ValueError("unsupported Panda tool")
    fn = getattr(toolkit, name)
    inspect.signature(fn).bind(**params)
    return fn(**params)


def chunk(rows, robot="panda", kind="joint_abs"):
    from ruabench.env.planner.actions import RobotAction
    from policy.common.embodiment import PANDA_JOINTS

    a = np.asarray(rows, float)
    if kind not in ("joint_abs", "joint_delta", "ee_abs", "ee_delta"):
        raise ValueError(kind)
    if (
        a.ndim != 2
        or a.shape[1] != (7 if kind == "ee_delta" else 8)
        or not 1 <= len(a) <= 256
        or not np.isfinite(a).all()
        or not np.all((0 <= a[:, -1]) & (a[:, -1] <= 0.08))
    ):
        raise ValueError("invalid Panda chunk")
    names = PANDA_JOINTS if kind.startswith("joint") else ()
    body = dict(
        actions=[
            asdict(RobotAction(robot, kind, tuple(r[:-1]), 0.05, names, float(r[-1])))
            for r in a
        ]
    )
    if kind.endswith("delta"):
        body["delta_reference"] = "chunk_start"
    return {"arms": {robot: body}}


class Planner:
    """World-frame micro-motions from public calibrated geometry and contact packets."""

    def __init__(self, toolkit):
        self.tools = toolkit
        self.guard = SafeDescentGuard()
        self.feed = Feed()

    def step(self, tcp, delta, boxes, vector, time):
        p = np.asarray(tcp)
        d = np.clip(delta, -0.008, 0.008)
        f = np.linalg.norm(vector)
        if f >= 15:
            raise RuntimeError("force limit")
        if f > 0.2 and (d[2] < 0 or np.dot(d, vector) <= 0):
            d = self.guard.normal(vector)
        elif d[2] < 0 and not self.guard.clear(p, p + d, boxes):
            return dispatch(self.tools, "observe")
        else:
            d[0] = self.feed.step(p[0], d[0], f, time)
        return dispatch(self.tools, "move_delta", dxyz=d.tolist(), substeps=1)
