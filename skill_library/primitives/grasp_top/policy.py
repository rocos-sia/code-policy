"""Seed primitive skill: top-down body grasp & lift for objects narrower than gripper opening."""
from __future__ import annotations

import math
from scipy.spatial.transform import Rotation as Ro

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

    dx, dy, dz = [float(v) for v in obj.dimensions[:3]]
    min_w = min(dx, dy)
    if min_w > 0.068:
        return SkillOutcome(
            ok=False,
            fail_code="precondition_failed",
            message=f"Object width {min_w:.3f} m exceeds top-down body grasp limit 0.068 m",
        )

    cx, cy, cz = [float(v) for v in obj.pose_wxyz[:3]]
    qw, qx, qy, qz = [float(v) for v in obj.pose_wxyz[3:7]]
    yaw = float(Ro.from_quat([qx, qy, qz, qw]).as_euler("xyz")[2])
    # Align finger opening axis (+y) across the narrower dimension
    grasp_yaw = yaw + (math.pi / 2.0 if dx < dy else 0.0) + float(params.get("yaw_offset_rad", 0.0))

    top_z = float(scene.table_height_m) + dz
    bite = float(params.get("bite_depth_m", min(0.030, 0.35 * dz)))
    grasp_z = max(float(scene.table_height_m) + 0.025, top_z - bite)
    pre_z = max(top_z + float(params.get("clearance_m", 0.09)), grasp_z + 0.08)
    lift_z = max(pre_z, float(params.get("lift_z_m", top_z + 0.11)))
    force_n = float(params.get("force_n", 30.0))

    p_pre = top_down_tcp_pose([cx, cy, pre_z], grasp_yaw)
    p_grasp = top_down_tcp_pose([cx, cy, grasp_z], grasp_yaw)
    p_lift = top_down_tcp_pose([cx, cy, lift_z], grasp_yaw)

    if robot.check_ik(p_pre, check_collision=True) is None or robot.check_ik(p_grasp, check_collision=True) is None:
        return SkillOutcome(ok=False, fail_code="ik_unreachable", message="Pre-grasp or grasp pose collides / unreachable")

    if not robot.set_gripper(min(0.08, min_w + 0.032)):
        return SkillOutcome(ok=False, fail_code="gripper_failed", message="Gripper command failed")
    r1 = robot.move_tcp(p_pre, mode="line", speed_scale=0.8)
    if not r1.ok:
        return SkillOutcome(ok=False, fail_code=r1.reason, message=f"Approach failed: {r1.reason}")

    r2 = robot.move_tcp(p_grasp, mode="line", speed_scale=0.5)
    if not r2.ok:
        return SkillOutcome(ok=False, fail_code=r2.reason, message=f"Descend failed: {r2.reason}")

    if not robot.set_gripper(0.0, force_n=force_n):
        return SkillOutcome(ok=False, fail_code="gripper_failed", message="Gripper command failed")
    r3 = robot.move_tcp(p_lift, mode="line", speed_scale=0.6)
    if not r3.ok:
        return SkillOutcome(ok=False, fail_code=r3.reason, message=f"Lift failed: {r3.reason}")

    st = robot.get_state()
    held = st.gripper_is_grasped and st.gripper_width_m > 0.004
    return SkillOutcome(
        ok=held,
        fail_code=None if held else "grasp_slip",
        message="Top-down body grasp succeeded" if held else f"Empty grasp (width={st.gripper_width_m:.4f} m)",
        metrics={"holding_width_m": float(st.gripper_width_m), "lift_tcp_z_m": float(st.tcp_pose_base[2, 3])},
        artifacts={"grasp_z_m": grasp_z, "grasp_yaw_rad": grasp_yaw},
    )
