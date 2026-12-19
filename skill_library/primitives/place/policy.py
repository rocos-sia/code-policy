"""Seed primitive skill: transit and gentle tabletop placement of a currently held object."""
from __future__ import annotations

from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome


def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    del target_id
    st0 = robot.get_state()
    # Precondition: refuse to report placement success when gripper is empty / not holding an object
    if st0.gripper_is_grasped is not True:
        return SkillOutcome(
            ok=False,
            fail_code="not_holding_object",
            message=f"Cannot place: gripper is empty (width={st0.gripper_width_m*1000:.1f} mm, grasped={st0.gripper_is_grasped})",
        )

    place_xy = params.get("place_xy", [0.46, -0.22])
    px, py = float(place_xy[0]), float(place_xy[1])
    place_z = float(params.get("place_z_m", float(scene.table_height_m) + 0.06))
    carry_z = max(place_z + 0.10, float(params.get("carry_z_m", float(scene.table_height_m) + 0.20)))
    yaw = float(params.get("place_yaw_rad", 0.0))

    p_carry = top_down_tcp_pose([px, py, carry_z], yaw)
    p_lower = top_down_tcp_pose([px, py, place_z], yaw)

    for step_name, pose, spd in [("transit", p_carry, 0.7), ("lower", p_lower, 0.5)]:
        res = robot.move_tcp(pose, mode="line", speed_scale=spd)
        if not res.ok:
            return SkillOutcome(ok=False, fail_code=res.reason, message=f"Place {step_name} failed: {res.reason}")

    if not robot.set_gripper(0.08):
        return SkillOutcome(ok=False, fail_code="gripper_failed", message="Gripper command failed")
    retreat = robot.move_tcp(p_carry, mode="line", speed_scale=0.8)
    if not retreat.ok:
        return SkillOutcome(ok=False, fail_code=retreat.reason, message="Retreat failed")
    return SkillOutcome(ok=True, message="Placement completed", metrics={"place_x": px, "place_y": py, "place_z": place_z})
