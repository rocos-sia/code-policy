"""Perception adapter bridging `ultra-lavira-code` RGB-D perception (`detector.py` + `geom.py`)
into the canonical `panda_link0`-frame `SceneGraph` (`scene_graph.json`).

Design principles:
  - Reuses `ultra_lavira.detector.perceive_scene` without modifying `third_party/ultra-lavira-code`.
  - Transforms every detected object's pose, yaw, and point cloud from `ultra-lavira` world frame
    into canonical `panda_link0` base frame.
  - Leaves unobservable physical properties (`mass`, `friction`) strictly as `None` (never fabricated).
  - Optionally exports cropped object point clouds (`.npy`) for downstream 2.5D/mesh builders.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Ro

from franka_rsi.core.frames import Q_READY, T_world_base, make_T, T_to_pose_wxyz
from franka_rsi.core.types import ObjectNode, SceneGraph

REPO_ROOT = Path(__file__).resolve().parents[2]
ULTRA_ROOT = REPO_ROOT / "third_party" / "ultra-lavira-code"
DEFAULT_CELL_PATH = ULTRA_ROOT / "config" / "franka_cell.example.json"


def _ensure_ultra_on_path() -> None:
    s = str(ULTRA_ROOT)
    if s not in sys.path:
        sys.path.insert(0, s)


def _refine_geometry(obj: dict[str, Any]) -> tuple[str, float | None, np.ndarray | None, np.ndarray | None, float | None]:
    """Classify object primitive and refine center/half/yaw using top-face convex-hull OBB vs circle fit.

    Fixes P1-03 where upstream `geom.py` fits a circle to filled square interiors and misclassifies
    small solid blocks as cylinders with ~20% shrunken diameters.
    Returns `(geom_kind, wall_t, refined_center_xy_w, refined_half_xy, refined_yaw_deg)`.
    """
    is_hollow = bool(obj.get("hollow", False))
    is_round = bool(obj.get("round", False))
    half = np.asarray(obj["half"], dtype=float)
    span_x, span_y = 2.0 * float(half[0]), 2.0 * float(half[1])
    aspect = max(span_x, span_y) / max(min(span_x, span_y), 1e-4)

    if is_hollow:
        wall_t = float(np.clip(0.08 * min(span_x, span_y), 0.004, 0.010))
        return "hollow_cylinder", round(wall_t, 4), None, None, None

    pts = obj.get("points")
    if pts is not None:
        P = np.asarray(pts, dtype=float).reshape(-1, 3)
        if len(P) >= 20:
            z = P[:, 2]
            top_z = float(np.percentile(z, 97))
            top_xy = P[z > top_z - 0.012][:, :2]
            if len(top_xy) < 12:
                top_xy = P[:, :2]
            pts_f32 = top_xy.astype(np.float32)
            hull = cv2.convexHull(pts_f32)
            hull_area = float(cv2.contourArea(hull))
            (cx, cy), (rw, rh), angle_deg = cv2.minAreaRect(hull)
            obb_area = float(rw * rh)
            if obb_area > 1e-6 and rw > 0.008 and rh > 0.008:
                fill_ratio = hull_area / obb_area
                # True square/rectangle fills ~0.90-1.00 of its OBB; circle fills pi/4 ~= 0.785
                obb_aspect = max(rw, rh) / max(min(rw, rh), 1e-4)
                if fill_ratio >= 0.855 or obb_aspect > 1.18:
                    return (
                        "box",
                        None,
                        np.array([float(cx), float(cy)], dtype=float),
                        np.array([0.5 * float(rw), 0.5 * float(rh)], dtype=float),
                        float(angle_deg),
                    )
                if fill_ratio <= 0.835 and obb_aspect <= 1.15:
                    r_est = 0.25 * (float(rw) + float(rh))
                    return (
                        "cylinder",
                        None,
                        np.array([float(cx), float(cy)], dtype=float),
                        np.array([r_est, r_est], dtype=float),
                        0.0,
                    )

    if is_round or (aspect <= 1.12 and "cup" in str(obj.get("name", "")).lower()):
        return "cylinder", None, None, None, None
    return "box", None, None, None, None


def _world_obj_to_base_node(
    obj: dict[str, Any],
    idx: int,
    T_bw: np.ndarray,
    table_z_base: float,
    *,
    table_z_world: float,
    save_cloud_dir: Path | None = None,
) -> ObjectNode:
    """Convert one `ultra-lavira` world-frame detected object dict to `ObjectNode` in `panda_link0`."""
    c_w = np.asarray(obj["center"], dtype=float)[:3].copy()
    half = np.asarray(obj["half"], dtype=float)[:3].copy()
    top_z_w = float(obj["top_z"])
    height = max(0.012, top_z_w - float(table_z_world))

    geom_kind, wall_t, ref_c_xy, ref_half_xy, ref_yaw_deg = _refine_geometry(obj)
    if ref_c_xy is not None:
        c_w[0], c_w[1] = float(ref_c_xy[0]), float(ref_c_xy[1])
    if ref_half_xy is not None:
        half[0], half[1] = float(ref_half_xy[0]), float(ref_half_xy[1])

    # Transform XY center from world -> base, and anchor vertical center cleanly on tabletop
    c_b = (T_bw[:3, :3] @ c_w) + T_bw[:3, 3]
    c_b[2] = float(table_z_base) + 0.5 * height

    # World yaw rotated by T_bw (Rz(-90 deg)) into base frame
    yaw_w_rad = np.radians(float(obj.get("yaw_deg", 0.0) if ref_yaw_deg is None else ref_yaw_deg))
    R_obj_w = Ro.from_euler("z", yaw_w_rad).as_matrix()
    R_obj_b = T_bw[:3, :3] @ R_obj_w
    T_obj_b = make_T(R_obj_b, c_b)
    pose_wxyz = [round(float(v), 6) for v in T_to_pose_wxyz(T_obj_b)]

    dims = [round(float(2.0 * half[0]), 5), round(float(2.0 * half[1]), 5), round(float(height), 5)]

    raw_name = str(obj.get("name") or obj.get("raw_label") or "object").strip().lower()
    obj_type = raw_name.replace(" ", "_")
    obj_id = f"{obj_type}_{idx + 1:02d}"

    extra: dict[str, Any] = {
        "va_id": obj.get("id"),
        "color": obj.get("color", "unknown"),
        "src": obj.get("src", "depth"),
        "n_points": int(obj.get("n", 0)),
        "top_z_base": round(float(table_z_base + height), 5),
    }

    if save_cloud_dir is not None and obj.get("points") is not None:
        pts_w = np.asarray(obj["points"], dtype=float).reshape(-1, 3)
        if len(pts_w) > 0:
            pts_b = pts_w @ T_bw[:3, :3].T + T_bw[:3, 3]
            save_cloud_dir.mkdir(parents=True, exist_ok=True)
            cloud_path = save_cloud_dir / f"{obj_id}_points_base.npy"
            np.save(cloud_path, pts_b.astype(np.float32))
            extra["points_base_path"] = str(cloud_path)

    return ObjectNode(
        id=obj_id,
        type=obj_type,
        pose_wxyz=pose_wxyz,
        geometry=geom_kind,
        dimensions=dims,
        hollow=bool(obj.get("hollow", False)),
        wall_thickness=wall_t,
        confidence=round(float(obj.get("score", 0.5)), 4),
        mass=None,
        friction=None,
        mesh_path=None,
        extra=extra,
    )


def perceive_to_scene_graph(
    obs: dict[str, Any],
    *,
    scene_id: str = "scene_0001",
    cell_path: str | Path = DEFAULT_CELL_PATH,
    table_z_in_base: float | None = None,
    client=None,
    prompts: list[str] | str | None = None,
    use_sam: bool = False,
    use_depth_fallback: bool = True,
    max_obj_h: float = 0.28,
    save_cloud_dir: str | Path | None = None,
    extra_obstacles: list[ObjectNode] | None = None,
) -> tuple[SceneGraph, dict[str, Any]]:
    """Run `ultra-lavira` RGB-D perception and return `(SceneGraph, raw_perception_result)`."""
    _ensure_ultra_on_path()
    from ultra_lavira.detector import perceive_scene
    from ultra_lavira.franka import robot_spec as RS

    cell = dict(RS.load_cell(str(cell_path)))
    if table_z_in_base is not None:
        cell["table_z_in_base"] = float(table_z_in_base)
    table_z_base = float(cell.get("table_z_in_base", 0.0))
    T_wb = T_world_base(table_z_base)
    T_bw = np.linalg.inv(T_wb)

    res = perceive_scene(
        obs,
        client=client,
        cell=cell,
        prompts=prompts,
        use_sam=bool(use_sam),
        use_depth_fallback=bool(use_depth_fallback),
        max_obj_h=float(max_obj_h),
    )

    table_z_world = float(res["table_z"])
    cloud_dir = Path(save_cloud_dir) if save_cloud_dir is not None else None

    objects: list[ObjectNode] = []
    unobserved: list[dict[str, Any]] = []
    for idx, o in enumerate(res["objs"]):
        node = _world_obj_to_base_node(
            o,
            idx,
            T_bw,
            table_z_base,
            table_z_world=table_z_world,
            save_cloud_dir=cloud_dir,
        )
        objects.append(node)
        # Flag back-side self-occlusion behind each object relative to head camera ray
        unobserved.append(
            {
                "object_id": node.id,
                "reason": "single_view_backside_occlusion",
                "completion_strategy": (
                    "parametric_hollow_cylinder" if node.geometry == "hollow_cylinder" else "2.5d_table_extrusion"
                ),
            }
        )

    state = obs.get("state") or {}
    q_right = state.get("right_arm_joint_state")
    joint_pos = [round(float(v), 6) for v in (Q_READY if q_right is None else np.asarray(q_right, float).ravel()[:7])]
    grip_state = state.get("right_ee_joint_state")
    grip_w = 0.08 if grip_state is None else float(np.clip(float(np.asarray(grip_state).ravel()[0]) * 0.08, 0.0, 0.08))

    sg = SceneGraph(
        scene_id=str(scene_id),
        frame="panda_link0",
        robot_type="franka_panda",
        robot_state_source="sim_assumption" if q_right is None else "unspecified",
        joint_positions=joint_pos,
        gripper_width_m=round(grip_w, 5),
        table_height_m=round(table_z_base, 5),
        table_pose_wxyz=[0.0, 0.0, round(table_z_base, 5), 1.0, 0.0, 0.0, 0.0],
        objects=objects,
        obstacles=list(extra_obstacles or []),
        unobserved_regions=unobserved,
    )
    return sg, res


def scene_graph_from_npz(
    npz_path: str | Path,
    *,
    scene_id: str = "scene_0001",
    cell_path: str | Path = DEFAULT_CELL_PATH,
    table_z_in_base: float | None = None,
    save_cloud_dir: str | Path | None = None,
) -> tuple[SceneGraph, dict[str, Any]]:
    """Convenience loader turning an offline `.npz` RGB-D dump directly into a `SceneGraph`."""
    d = np.load(str(npz_path))
    tz = table_z_in_base
    if tz is None and "table_z_in_base" in d:
        tz = float(np.asarray(d["table_z_in_base"]).ravel()[0])
    grip_state = d["right_ee_joint_state"] if "right_ee_joint_state" in d else np.array([1.0], dtype=float)
    obs = {
        "vision": {
            "cam_head": {
                "color": d["cam_head__color"],
                "depth": d["cam_head__depth"],
                "intrinsic_matrix": d["cam_head__intrinsic_matrix"],
                "extrinsic_matrix": d["cam_head__extrinsic_matrix"],
            }
        },
        "state": {
            "right_arm_joint_state": d["right_arm_joint_state"] if "right_arm_joint_state" in d else Q_READY.copy(),
            "left_arm_joint_state": Q_READY.copy(),
            "right_ee_joint_state": grip_state,
        },
    }
    sg, raw = perceive_to_scene_graph(
        obs,
        scene_id=scene_id,
        cell_path=cell_path,
        table_z_in_base=tz,
        save_cloud_dir=save_cloud_dir,
    )
    if "robot_state_source" in d:
        sg.robot_state_source = str(np.asarray(d["robot_state_source"]).ravel()[0])
    elif "right_arm_joint_state" not in d:
        sg.robot_state_source = "sim_assumption"
    return sg, raw
