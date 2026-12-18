"""Seed primitive skill: closed-finger planar push to relocate an object away from a wall or obstacle."""
from __future__ import annotations

import math
import numpy as np

from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome


def _find_obj(scene, target_id: str):
    for o in scene.objects:
        if o.id == target_id:
            return o
    return None


def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    obj = _find_obj(scene, target_id)
    if obj is None:
        return SkillOutcome(ok=False, fail_code="precondition_failed", message=f"Object {target_id!r} not in scene")

    cx, cy, _cz = [float(v) for v in obj.pose_wxyz[:3]]
    dx, dy, dz = [float(v) for v in obj.dimensions[:3]]
    radius = 0.5 * max(dx, dy)

    direction = np.asarray(params.get("direction_xy", [-1.0, 0.0]), dtype=float).reshape(2)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return SkillOutcome(ok=False, fail_code="precondition_failed", message="Zero push direction")
    u = direction / norm
    dist = float(params.get("push_distance_m", 0.08))
    push_z = max(float(scene.table_height_m) + 0.028, float(scene.table_height_m) + 0.45 * dz)
    safe_z = float(scene.table_height_m) + dz + 0.10

    start_xy = np.array([cx, cy]) - u * (radius + 0.025)
    end_xy = np.array([cx, cy]) + u * max(0.02, dist - 0.01)
    push_yaw = math.atan2(u[1], u[0])

    robot.set_gripper(0.0)
    p_above = top_down_tcp_pose([start_xy[0], start_xy[1], safe_z], push_yaw)
    p_start = top_down_tcp_pose([start_xy[0], start_xy[1], push_z], push_yaw)
    p_end = top_down_tcp_pose([end_xy[0], end_xy[1], push_z], push_yaw)
    p_retreat = top_down_tcp_pose([end_xy[0], end_xy[1], safe_z], push_yaw)

    for step_name, pose, spd in [
        ("above", p_above, 0.8),
        ("descend", p_start, 0.6),
        ("push", p_end, 0.45),
        ("retreat", p_retreat, 0.8),
    ]:
        res = robot.move_tcp(pose, mode="line", speed_scale=spd)
        if not res.ok:
            return SkillOutcome(ok=False, fail_code=res.reason, message=f"Push step {step_name} failed: {res.reason}")

    return SkillOutcome(
        ok=True,
        message="Planar push completed",
        metrics={"push_distance_cmd_m": dist},
        artifacts={"direction_xy": [float(u[0]), float(u[1])]},
    )
