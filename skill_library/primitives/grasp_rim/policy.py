"""Seed primitive skill: rim pinch grasp & lift for open-top hollow containers (cups, bowls, mugs)."""
from __future__ import annotations

import math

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
    if not obj.hollow and obj.geometry != "hollow_cylinder":
        return SkillOutcome(ok=False, fail_code="precondition_failed", message="Target is not a hollow container")

    dx, dy, dz = [float(v) for v in obj.dimensions[:3]]
    r_out = 0.25 * (dx + dy)
    wt = float(obj.wall_thickness) if obj.wall_thickness is not None else 0.006
    r_mid = max(0.015, r_out - 0.5 * wt)
    cx, cy, _cz = [float(v) for v in obj.pose_wxyz[:3]]
    top_z = float(scene.table_height_m) + dz

    bite = float(params.get("rim_bite_m", min(0.022, 0.30 * dz)))
    grasp_z = max(float(scene.table_height_m) + 0.028, top_z - bite)
    pre_z = max(top_z + 0.09, grasp_z + 0.08)
    lift_z = max(pre_z, float(params.get("lift_z_m", top_z + 0.11)))
    force_n = float(params.get("force_n", 30.0))

    # Candidate rim angles: start from side facing robot base (pi = -X), then +/-45 deg, +/-90 deg
    cand_angles = [math.pi, math.pi * 0.75, -math.pi * 0.75, math.pi * 0.5, -math.pi * 0.5, 0.0]
    chosen = None
    for ang in cand_angles:
        rx = cx + r_mid * math.cos(ang)
        ry = cy + r_mid * math.sin(ang)
        # Fingers open along hand +y; rotate yaw so hand +y aligns radially across the rim wall
        rim_yaw = ang + math.pi / 2.0
        p_pre = top_down_tcp_pose([rx, ry, pre_z], rim_yaw)
        p_grasp = top_down_tcp_pose([rx, ry, grasp_z], rim_yaw)
        p_lift = top_down_tcp_pose([rx, ry, lift_z], rim_yaw)
        if robot.check_ik(p_pre, check_collision=True) is not None and robot.check_ik(p_grasp, check_collision=True) is not None:
            chosen = (p_pre, p_grasp, p_lift, ang)
            break

    if chosen is None:
        return SkillOutcome(ok=False, fail_code="ik_unreachable", message="No collision-free rim grasp candidate found")

    p_pre, p_grasp, p_lift, ang = chosen
    if not robot.set_gripper(min(0.055, max(0.035, wt + 0.035))):
        return SkillOutcome(ok=False, fail_code="gripper_failed", message="Gripper command failed")
    r1 = robot.move_tcp(p_pre, mode="line", speed_scale=0.8)
    if not r1.ok:
        return SkillOutcome(ok=False, fail_code=r1.reason, message=f"Rim pre-grasp failed: {r1.reason}")

    r2 = robot.move_tcp(p_grasp, mode="line", speed_scale=0.5)
    if not r2.ok:
        return SkillOutcome(ok=False, fail_code=r2.reason, message=f"Rim descend failed: {r2.reason}")

    if not robot.set_gripper(0.0, force_n=force_n):
        return SkillOutcome(ok=False, fail_code="gripper_failed", message="Gripper command failed")
    r3 = robot.move_tcp(p_lift, mode="line", speed_scale=0.55)
    if not r3.ok:
        return SkillOutcome(ok=False, fail_code=r3.reason, message=f"Rim lift failed: {r3.reason}")

    st = robot.get_state()
    held = st.gripper_is_grasped and st.gripper_width_m > 0.002
    return SkillOutcome(
        ok=held,
        fail_code=None if held else "grasp_slip",
        message="Hollow rim grasp succeeded" if held else "Rim grasp slipped / empty",
        metrics={"holding_width_m": float(st.gripper_width_m), "rim_angle_rad": float(ang)},
    )
