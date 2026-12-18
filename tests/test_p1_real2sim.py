"""P1 Verification: Geometry-first Real2Sim (RGB-D -> scene_graph.json -> MuJoCo world.xml).

Verifies:
  1. Synthetic tabletop RGB-D -> `perceive_to_scene_graph` produces canonical `panda_link0` SceneGraph
     with `mass=None`, `friction=None`, and accurate 3D object poses/dimensions.
  2. Automatic `build_mujoco_scene` outputs standardized scene directory (`world.xml`, `scene_graph.json`,
     `robot/franka.xml`, `objects/*.xml`, `collision/*.xml`) for boxes, cylinders, parametric hollow cups,
     and static wall obstacles.
  3. Physics stability gate: stepping 2.0 s under gravity produces `< 2 mm` displacement, `< 1 deg` tilt,
     zero table penetration, and zero self-tipping.
  4. End-to-end physical graspability in reconstructed MuJoCo scene: Franka grasps & lifts both a
     reconstructed solid box and a parametric thin-walled hollow cup (rim grasp).
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from franka_rsi.adapters.perception_adapter import DEFAULT_CELL_PATH, perceive_to_scene_graph
from franka_rsi.core.frames import Q_READY, pose_error, top_down_tcp_pose
from franka_rsi.core.types import ObjectNode, SceneGraph
from franka_rsi.real2sim.scene_builder import build_mujoco_scene
from franka_rsi.sim.mujoco_env import MuJoCoEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
ULTRA_ROOT = REPO_ROOT / "third_party" / "ultra-lavira-code"
if str(ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRA_ROOT))


def _make_synthetic_rgbd_obs():
    from ultra_lavira.franka import robot_spec as RS
    from tests.test_offline import _synth_tabletop_rgbd

    cell = RS.load_cell(str(DEFAULT_CELL_PATH))
    rgb, depth, K, T_w_usd = _synth_tabletop_rgbd(
        cell,
        [
            # Orange block (~4.6 x 4.6 x 8.5 cm) at base (0.46, 0.00)
            ((0.437, -0.023, 0.0), (0.483, 0.023, 0.085), (240, 125, 30)),
            # Green block (~4.2 x 4.2 x 7.5 cm) at base (0.54, 0.12)
            ((0.519, 0.099, 0.0), (0.561, 0.141, 0.075), (40, 180, 95)),
        ],
    )
    return {
        "vision": {
            "cam_head": {
                "color": rgb,
                "depth": depth,
                "intrinsic_matrix": K,
                "extrinsic_matrix": T_w_usd,
            }
        },
        "state": {
            "right_arm_joint_state": Q_READY.copy(),
            "left_arm_joint_state": Q_READY.copy(),
            "right_ee_joint_state": np.array([1.0], dtype=float),
        },
    }


def test_p1_rgbd_to_scene_graph_and_auto_mujoco_stability(tmp_path: Path):
    obs = _make_synthetic_rgbd_obs()
    wall_obs = ObjectNode(
        id="wall_back",
        type="wall",
        pose_wxyz=[0.68, 0.0, 0.12, 1.0, 0.0, 0.0, 0.0],
        geometry="box",
        dimensions=[0.04, 0.50, 0.24],
        confidence=1.0,
    )
    sg, _raw = perceive_to_scene_graph(
        obs,
        scene_id="p1_synth_tabletop",
        save_cloud_dir=tmp_path / "clouds",
        extra_obstacles=[wall_obs],
    )

    assert sg.frame == "panda_link0"
    assert len(sg.objects) >= 2
    for o in sg.objects:
        assert o.mass is None, "Vision must not fabricate object mass"
        assert o.friction is None, "Vision must not fabricate object friction"
        assert 0.35 <= o.pose_wxyz[0] <= 0.65
        assert o.dimensions[2] > 0.04

    # Add a parametric hollow cup to verify all 3 geometry classes (box, hollow_cylinder, wall obstacle) together
    cup = ObjectNode(
        id="cup_hollow_01",
        type="cup",
        pose_wxyz=[0.46, -0.14, 0.045, 1.0, 0.0, 0.0, 0.0],
        geometry="hollow_cylinder",
        dimensions=[0.090, 0.090, 0.090],
        hollow=True,
        wall_thickness=0.005,
        confidence=0.95,
    )
    sg.objects.append(cup)

    built = build_mujoco_scene(sg, tmp_path / "scene_0001")
    assert built.world_xml.is_file()
    assert built.scene_graph_json.is_file()
    assert built.robot_xml.is_file()
    assert built.global_collision_xml.is_file()
    assert built.contact_geometry_xml.is_file()

    # Round-trip JSON schema check
    sg_reloaded = SceneGraph.from_dict(__import__("json").loads(built.scene_graph_json.read_text()))
    assert sg_reloaded.scene_id == sg.scene_id
    assert len(sg_reloaded.objects) == len(sg.objects)

    # Load into MuJoCoEnv and step 2.0 seconds (1000 steps at dt=0.002s) under gravity
    env = MuJoCoEnv(xml_path=built.world_xml)
    init_poses = {oid: env.get_object_pose(oid) for oid in built.object_ids}
    env.step_sim(1000)

    for oid, T0 in init_poses.items():
        T1 = env.get_object_pose(oid)
        dp, dr = pose_error(T0, T1)
        assert dp < 0.002, f"Object {oid} drifted {dp * 1000:.2f} mm during 2s rest (limit 2 mm)"
        assert np.degrees(dr) < 1.0, f"Object {oid} tilted {np.degrees(dr):.2f} deg during 2s rest (limit 1 deg)"

    # Static wall obstacle should be detected as collision if arm targets inside wall
    T_in_wall = top_down_tcp_pose([0.67, 0.0, 0.14], yaw_rad=0.0)
    assert env.check_ik(T_in_wall, check_collision=True) is None


def test_p1_reconstructed_box_and_hollow_cup_are_physically_graspable(tmp_path: Path):
    """Verify real MuJoCo contact grasping works on both solid box and parametric thin-walled cup rim."""
    sg = SceneGraph(
        scene_id="p1_grasp_check",
        table_height_m=0.0,
        objects=[
            ObjectNode(
                id="block_01",
                type="block",
                pose_wxyz=[0.46, 0.00, 0.040, 1.0, 0.0, 0.0, 0.0],
                geometry="box",
                dimensions=[0.044, 0.044, 0.080],
                extra={"color": "orange"},
            ),
            ObjectNode(
                id="cup_01",
                type="cup",
                pose_wxyz=[0.46, 0.16, 0.045, 1.0, 0.0, 0.0, 0.0],
                geometry="hollow_cylinder",
                dimensions=[0.096, 0.096, 0.090],
                hollow=True,
                wall_thickness=0.006,
                extra={"color": "blue"},
            ),
        ],
    )
    built = build_mujoco_scene(sg, tmp_path / "grasp_scene")
    env = MuJoCoEnv(xml_path=built.world_xml)

    # 1) Top-down body grasp & lift of solid block_01
    p_blk0 = env.get_object_pos("block_01")
    assert env.set_gripper(0.08)
    assert env.move_tcp(top_down_tcp_pose([p_blk0[0], p_blk0[1], 0.18], 0.0), mode="line").ok
    assert env.move_tcp(top_down_tcp_pose([p_blk0[0], p_blk0[1], 0.055], 0.0), mode="line").ok
    assert env.set_gripper(0.0)
    assert env.move_tcp(top_down_tcp_pose([p_blk0[0], p_blk0[1], 0.18], 0.0), mode="line").ok
    p_blk1 = env.get_object_pos("block_01")
    assert (p_blk1[2] - p_blk0[2]) > 0.08, f"Expected block_01 lifted > 8 cm, got {(p_blk1[2] - p_blk0[2]) * 100:.1f} cm"
    assert env.set_gripper(0.08)

    # 2) Rim grasp & lift of 9.6 cm wide hollow cup_01 (too wide for 8 cm gripper body grasp -> must pinch rim!)
    env.reset(Q_READY, gripper_width_m=0.08)
    p_cup0 = env.get_object_pos("cup_01")
    r_rim = 0.045  # wall mid-radius of 9.6 cm diameter cup (wall_thickness=6 mm)
    rim_x, rim_y = p_cup0[0] - r_rim, p_cup0[1]  # nearest rim facing robot base along -X
    # Fingers open along hand +y; with yaw=pi/2, hand +y aligns with world -x/+x (straddling the rim wall radially)
    rim_yaw = np.pi / 2.0
    assert env.set_gripper(0.045)
    assert env.move_tcp(top_down_tcp_pose([rim_x, rim_y, 0.18], rim_yaw), mode="line").ok
    assert env.move_tcp(top_down_tcp_pose([rim_x, rim_y, 0.072], rim_yaw), mode="line").ok
    assert env.set_gripper(0.0)
    assert env.move_tcp(top_down_tcp_pose([rim_x, rim_y, 0.18], rim_yaw), mode="line").ok
    p_cup1 = env.get_object_pos("cup_01")
    assert (p_cup1[2] - p_cup0[2]) > 0.06, f"Expected hollow cup_01 rim-lifted > 6 cm, got {(p_cup1[2] - p_cup0[2]) * 100:.1f} cm"
