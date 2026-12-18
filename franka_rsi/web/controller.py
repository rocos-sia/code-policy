"""Thread-safe Franka-GPT Web Studio controller.

Bridges:
  - Direct USB Intel RealSense D435 / D435i live aligned RGB + Depth pseudo-color streaming
  - Live MuJoCo multi-view rendering (`cam_head_sim`, `cam_side_sim`, `cam_top_sim`, `cam_wrist_sim`)
  - Side-by-side 2x2 Real2Sim comparison view (`real2sim`: D435 RGB + Depth vs MuJoCo Head + Side)
  - One-click RealSense RGB-D capture -> SceneGraph -> MuJoCo Real2Sim reconstruction
  - Real-time SSE thinking & self-evolution event stream
  - Natural language command parser & Skill Retrieval / Multi-Branch Evolution runner (`mock` | `openai` | `codex`)
  - Live visual execution of selected/evolved skills in MuJoCo + E-STOP safety control
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np

from franka_rsi.adapters.perception_adapter import perceive_to_scene_graph, scene_graph_from_npz
from franka_rsi.adapters.realsense_camera import RealSenseD435Manager, depth_to_colormap_rgb, list_realsense_devices
from franka_rsi.agent.evolution_loop import SelfEvolutionEngine
from franka_rsi.agent.llm_client import MockLLMBackend, create_llm_backend
from franka_rsi.agent.sandbox import _safe_builtins, validate_skill_code
from franka_rsi.core.frames import Q_READY, T_to_pose_wxyz
from franka_rsi.core.robot_env import RobotAPI
from franka_rsi.core.types import ObjectNode, SceneGraph, SkillOutcome
from franka_rsi.evolution.version_manager import DEFAULT_SKILL_LIB_DIR, SkillRegistry
from franka_rsi.real2sim.scene_builder import BuiltScene, build_mujoco_scene
from franka_rsi.sim.evaluator import evaluate_skill_code
from franka_rsi.sim.mujoco_env import MuJoCoEnv


def make_preset_scene(preset: str) -> SceneGraph:
    if preset == "wall_blocked":
        return SceneGraph(
            scene_id="studio_wall_blocked",
            table_height_m=0.0,
            joint_positions=Q_READY.tolist(),
            gripper_width_m=0.08,
            objects=[
                ObjectNode(
                    id="block_wall_01",
                    type="orange_block",
                    pose_wxyz=[0.46, 0.0, 0.040, 1.0, 0.0, 0.0, 0.0],
                    geometry="box",
                    dimensions=[0.044, 0.044, 0.080],
                    extra={"color": "orange", "label_zh": "靠墙橙色方块"},
                )
            ],
            obstacles=[
                ObjectNode(
                    id="side_wall",
                    type="wall",
                    pose_wxyz=[0.46, 0.088, 0.06, 1.0, 0.0, 0.0, 0.0],
                    geometry="box",
                    dimensions=[0.24, 0.036, 0.12],
                    extra={"label_zh": "侧边挡板"},
                )
            ],
        )
    if preset == "slippery_heavy":
        return SceneGraph(
            scene_id="studio_slippery_heavy",
            table_height_m=0.0,
            joint_positions=Q_READY.tolist(),
            gripper_width_m=0.08,
            objects=[
                ObjectNode(
                    id="slippery_block_01",
                    type="red_block",
                    pose_wxyz=[0.46, 0.0, 0.040, 1.0, 0.0, 0.0, 0.0],
                    geometry="box",
                    dimensions=[0.044, 0.044, 0.080],
                    mass=0.60,
                    friction=0.12,
                    extra={"color": "red", "label_zh": "低摩擦重物红块"},
                )
            ],
        )
    # Default: mixed tabletop (narrow orange block + wide hollow blue cup)
    return SceneGraph(
        scene_id="studio_tabletop_mixed",
        table_height_m=0.0,
        joint_positions=Q_READY.tolist(),
        gripper_width_m=0.08,
        objects=[
            ObjectNode(
                id="orange_block_01",
                type="orange_block",
                pose_wxyz=[0.46, -0.05, 0.040, 1.0, 0.0, 0.0, 0.0],
                geometry="box",
                dimensions=[0.044, 0.044, 0.080],
                extra={"color": "orange", "label_zh": "橙色方块"},
            ),
            ObjectNode(
                id="blue_cup_01",
                type="blue_cup",
                pose_wxyz=[0.46, 0.14, 0.045, 1.0, 0.0, 0.0, 0.0],
                geometry="hollow_cylinder",
                dimensions=[0.096, 0.096, 0.090],
                hollow=True,
                wall_thickness=0.006,
                extra={"color": "blue", "label_zh": "宽口蓝色空心杯"},
            ),
        ],
    )


def _offline_demo_llm() -> MockLLMBackend:
    """Built-in offline evolution LLM for zero-cost live demonstration in the Web Studio."""
    wall_good = """import math
from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome

def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    obj = next((o for o in scene.objects if o.id == target_id), None)
    if obj is None:
        return SkillOutcome(ok=False, fail_code="precondition_failed", message="Target missing")
    cx, cy, _ = [float(v) for v in obj.pose_wxyz[:3]]
    dx, dy, dz = [float(v) for v in obj.dimensions[:3]]
    grasp_yaw = math.pi / 2.0
    if scene.obstacles:
        obs = scene.obstacles[0]
        ox, oy = float(obs.pose_wxyz[0]), float(obs.pose_wxyz[1])
        grasp_yaw = math.pi / 2.0 if abs(oy - cy) >= abs(ox - cx) else 0.0

    top_z = float(scene.table_height_m) + dz
    p_pre = top_down_tcp_pose([cx, cy, top_z + 0.10], grasp_yaw)
    p_grasp = top_down_tcp_pose([cx, cy, max(0.030, top_z - 0.028)], grasp_yaw)
    p_lift = top_down_tcp_pose([cx, cy, top_z + 0.12], grasp_yaw)

    robot.set_gripper(min(0.075, min(dx, dy) + 0.028))
    for name, pose, spd in [("pre", p_pre, 0.8), ("descend", p_grasp, 0.5)]:
        res = robot.move_tcp(pose, mode="line", speed_scale=spd)
        if not res.ok:
            return SkillOutcome(ok=False, fail_code=res.reason, message=f"{name} failed")
    robot.set_gripper(0.0, force_n=35.0)
    res_up = robot.move_tcp(p_lift, mode="line", speed_scale=0.6)
    if not res_up.ok:
        return SkillOutcome(ok=False, fail_code=res_up.reason, message="lift failed")
    ok = robot.get_state().gripper_width_m > 0.004
    return SkillOutcome(ok=ok, fail_code=None if ok else "grasp_slip", message="Wall-parallel grasp succeeded")
"""
    wall_bad = """from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome

def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    obj = next(o for o in scene.objects if o.id == target_id)
    cx, cy, _ = obj.pose_wxyz[:3]
    p_grasp = top_down_tcp_pose([cx, cy, 0.062], 0.0)
    if robot.check_ik(p_grasp, check_collision=True) is None:
        return SkillOutcome(ok=False, fail_code="ik_unreachable", message="Still hits side wall along Y")
    return SkillOutcome(ok=False, fail_code="collision", message="Collided with wall")
"""
    firm_good = """from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome

def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    obj = next((o for o in scene.objects if o.id == target_id), None)
    if obj is None:
        return SkillOutcome(ok=False, fail_code="precondition_failed", message="Target missing")
    cx, cy, _ = [float(v) for v in obj.pose_wxyz[:3]]
    dx, dy, dz = [float(v) for v in obj.dimensions[:3]]
    top_z = float(scene.table_height_m) + dz
    p_pre = top_down_tcp_pose([cx, cy, top_z + 0.09], 0.0)
    p_grasp = top_down_tcp_pose([cx, cy, max(0.028, top_z - 0.040)], 0.0)
    p_lift = top_down_tcp_pose([cx, cy, top_z + 0.11], 0.0)
    robot.set_gripper(min(0.08, min(dx, dy) + 0.03))
    if not robot.move_tcp(p_pre, mode="line", speed_scale=0.8).ok:
        return SkillOutcome(ok=False, fail_code="ik_fail", message="pre failed")
    if not robot.move_tcp(p_grasp, mode="line", speed_scale=0.45).ok:
        return SkillOutcome(ok=False, fail_code="ik_fail", message="descend failed")
    robot.set_gripper(0.0, force_n=70.0)
    if not robot.move_tcp(p_lift, mode="line", speed_scale=0.35).ok:
        return SkillOutcome(ok=False, fail_code="stall", message="lift failed")
    ok = robot.get_state().gripper_width_m > 0.004
    return SkillOutcome(ok=ok, fail_code=None if ok else "grasp_slip", message="High-force firm grasp succeeded")
"""

    def _handler(_sys: str, user_prompt: str) -> str:
        has_obstacle = '"obstacles": [\n    {' in user_prompt or "side_wall" in user_prompt
        if has_obstacle:
            return json.dumps(
                {
                    "candidates": [
                        {
                            "skill_name": "grasp_top_higher_z",
                            "category": "primitive",
                            "hypothesis": "分支 A：保持默认 Y 轴张开方向，仅抬高抓取 Z 高度尝试避障",
                            "description": "Naive Z-offset retry",
                            "preconditions": {"max_min_width_m": 0.068, "near_obstacle": True},
                            "code": wall_bad,
                        },
                        {
                            "skill_name": "grasp_wall_parallel",
                            "category": "composite",
                            "hypothesis": "分支 B：检测相邻障碍物法向，将末端旋转 90° 使双指张开轴平行于墙面后抓取抬起",
                            "description": "Obstacle-aware grasp aligning gripper parallel to adjacent wall",
                            "preconditions": {"max_min_width_m": 0.068, "hollow": False, "near_obstacle": True},
                            "code": wall_good,
                        },
                    ]
                }
            )
        return json.dumps(
            {
                "candidates": [
                    {
                        "skill_name": "grasp_top_firm",
                        "category": "primitive",
                        "hypothesis": "分支 A：增大抓持咬深并提高夹持力至 70 N、降低抬升加速度以克服低摩擦滑脱",
                        "description": "High-force deeper top-down grasp with slow lift for heavy/slippery objects",
                        "preconditions": {"max_min_width_m": 0.068, "hollow": False},
                        "code": firm_good,
                    }
                ]
            }
        )

    return MockLLMBackend(_handler)


class FrankaStudioController:
    """Central state machine for the Franka-GPT visual cockpit."""

    def __init__(
        self,
        *,
        skill_lib_dir: str | Path = DEFAULT_SKILL_LIB_DIR,
        initial_preset: str = "tabletop_mixed",
        realsense_serial: str | None = None,
        extrinsic_path: str | Path | None = None,
        table_z_in_base: float = 0.0,
        auto_connect_realsense: bool = True,
        capture_root: str | Path | None = None,
    ):
        self.registry = SkillRegistry(skill_lib_dir)
        self._tmp_root = Path(tempfile.mkdtemp(prefix="franka_studio_"))
        self._capture_root = (
            Path(capture_root)
            if capture_root is not None
            else Path(__file__).resolve().parents[2] / "datasets" / "real2sim_captures"
        )
        self._env_lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._sub_lock = threading.Lock()
        self._subscribers: list[queue.Queue] = []
        self._history: list[dict[str, Any]] = []
        self._event_seq = 0

        self.realsense = RealSenseD435Manager(
            serial=realsense_serial,
            extrinsic_path=extrinsic_path,
            table_z_in_base=table_z_in_base,
        )

        self.preset = initial_preset
        self.scene: SceneGraph = make_preset_scene(initial_preset)
        self.built: BuiltScene | None = None
        self.env: MuJoCoEnv | None = None
        self.active_camera = "real2sim"
        self.show_overlay = True
        self.status_phase = "idle"
        self.status_text = "就绪 · 等待自然语言指令"
        self.backend_kind = "openai"
        self.backend_model = os.environ.get("OPENAI_MODEL", "gpt-6.3-astra")
        self.codex_reasoning_effort = "high"
        self.codex_fast_mode = False
        self.real_rgb_jpeg: bytes | None = None
        self._frames_jpeg: dict[str, bytes] = {}
        self._raw_sim_rgb: dict[str, np.ndarray] = {}
        self._last_capture_dir: str | None = None
        self._last_render_t = 0.0
        self._worker_thr: threading.Thread | None = None
        self._busy = False

        self.load_preset(initial_preset)
        if auto_connect_realsense and list_realsense_devices():
            self.connect_realsense()

    def close(self) -> None:
        self.realsense.disconnect()
        with self._env_lock:
            if self.env is not None:
                self.env.close()
                self.env = None

    # ---------- SSE event bus ----------

    def subscribe(self) -> tuple[list[dict[str, Any]], queue.Queue]:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._sub_lock:
            self._subscribers.append(q)
            hist = list(self._history[-80:])
        return hist, q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def emit(self, event_type: str, data: dict[str, Any]) -> None:
        self._event_seq += 1
        evt = {
            "id": self._event_seq,
            "type": event_type,
            "ts": round(time.time(), 3),
            **data,
        }
        with self._sub_lock:
            self._history.append(evt)
            if len(self._history) > 300:
                del self._history[:-300]
            dead = []
            for q in self._subscribers:
                try:
                    q.put_nowait(evt)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    # ---------- Scene & Camera ----------

    def _annotate_tile(self, rgb: np.ndarray, title: str, *, include_telemetry: bool = True) -> np.ndarray:
        img = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if self.show_overlay:
            h, w = bgr.shape[:2]
            bar_h = 28 if include_telemetry else 24
            overlay = bgr.copy()
            cv2.rectangle(overlay, (0, 0), (w, bar_h), (12, 17, 26), -1)
            bgr = cv2.addWeighted(overlay, 0.72, bgr, 0.28, 0)
            label = title
            if include_telemetry and self.env is not None:
                st = self.env.get_state()
                label = (
                    f"{title} | {self.status_phase.upper()} "
                    f"TCP[{st.tcp_pose_base[0,3]:.2f},{st.tcp_pose_base[1,3]:.2f},{st.tcp_pose_base[2,3]:.2f}] "
                    f"G:{st.gripper_width_m*1000:.0f}mm"
                )
            cv2.putText(
                bgr,
                label,
                (8, bar_h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44 if include_telemetry else 0.48,
                (160, 232, 255),
                1,
                cv2.LINE_AA,
            )
        return bgr

    def _encode_jpeg(self, rgb: np.ndarray, cam_label: str) -> bytes:
        bgr = self._annotate_tile(rgb, cam_label, include_telemetry=True)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buf.tobytes() if ok else b""

    def _placeholder_tile(self, tw: int, th: int, title: str, line1: str, line2: str) -> np.ndarray:
        tile = np.full((th, tw, 3), (26, 20, 15), dtype=np.uint8)
        cv2.rectangle(tile, (10, 34), (tw - 10, th - 10), (54, 44, 34), 1)
        if self.show_overlay:
            cv2.rectangle(tile, (0, 0), (tw, 24), (12, 17, 26), -1)
            cv2.putText(tile, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (250, 195, 110), 1, cv2.LINE_AA)
        cv2.putText(tile, line1, (22, th // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 226, 242), 1, cv2.LINE_AA)
        cv2.putText(tile, line2, (22, th // 2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (145, 165, 195), 1, cv2.LINE_AA)
        return tile

    def _build_multi_grid_jpeg(self, raw_tiles: dict[str, np.ndarray]) -> bytes:
        order = [
            ("cam_head_sim", "1. SIM HEAD (FRONT)"),
            ("cam_side_sim", "2. SIM SIDE (RIGHT)"),
            ("cam_top_sim", "3. SIM TOP (OVERHEAD)"),
            ("cam_wrist_sim", "4. SIM WRIST (EYE-IN-HAND)"),
        ]
        tw, th = 420, 315
        tiles: list[np.ndarray] = []
        for cname, label in order:
            rgb = raw_tiles.get(cname)
            if rgb is None:
                tile = self._placeholder_tile(tw, th, label, "Camera unavailable", "Waiting for MuJoCo frame...")
            else:
                resized = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
                tile = self._annotate_tile(resized, label, include_telemetry=(cname == "cam_head_sim"))
            tiles.append(tile)

        sep_v = np.full((th, 2, 3), (45, 58, 82), dtype=np.uint8)
        top_row = np.hstack([tiles[0], sep_v, tiles[1]])
        bot_row = np.hstack([tiles[2], sep_v, tiles[3]])
        sep_h = np.full((2, top_row.shape[1], 3), (45, 58, 82), dtype=np.uint8)
        grid = np.vstack([top_row, sep_h, bot_row])
        ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        return buf.tobytes() if ok else b""

    def _build_real2sim_grid_jpeg(self) -> bytes:
        """2x2 live Real2Sim comparison grid:
        Top-Left: RealSense D435 RGB | Top-Right: RealSense D435 Depth Pseudo-Color
        Bottom-Left: MuJoCo Head Sim | Bottom-Right: MuJoCo Side Sim
        """
        tw, th = 420, 315
        rs_fr = self.realsense.get_latest_frame()
        rs_st = self.realsense.get_status()

        if rs_fr is not None:
            fps_tag = f" {rs_st['fps']:.0f}fps" if rs_st.get("fps", 0) > 0 else ""
            rgb_label = f"1. REAL D435 RGB ({rs_fr.serial[-4:] or 'LIVE'}{fps_tag})"
            dep_label = f"2. REAL D435 DEPTH ({self.realsense.depth_min_m:.1f}-{self.realsense.depth_max_m:.1f}m)"
            tile_rgb = self._annotate_tile(
                cv2.resize(rs_fr.color_rgb, (tw, th), interpolation=cv2.INTER_AREA),
                rgb_label,
                include_telemetry=False,
            )
            tile_dep = self._annotate_tile(
                cv2.resize(rs_fr.depth_vis_rgb, (tw, th), interpolation=cv2.INTER_AREA),
                dep_label,
                include_telemetry=False,
            )
        else:
            err_hint = "Plug USB 3.0 D435 & click [Connect D435]"
            tile_rgb = self._placeholder_tile(tw, th, "1. REAL D435 RGB (OFFLINE)", "RealSense D435 Not Connected", err_hint)
            tile_dep = self._placeholder_tile(
                tw,
                th,
                "2. REAL D435 DEPTH (OFFLINE)",
                "Aligned Depth Colormap Waiting",
                "Supports USB pyrealsense2 / NPZ replay",
            )

        with self._frame_lock:
            sim_head = self._raw_sim_rgb.get("cam_head_sim")
            sim_side = self._raw_sim_rgb.get("cam_side_sim")

        tile_head = (
            self._annotate_tile(cv2.resize(sim_head, (tw, th), interpolation=cv2.INTER_AREA), "3. SIM HEAD (MUJOCO)", include_telemetry=True)
            if sim_head is not None
            else self._placeholder_tile(tw, th, "3. SIM HEAD (MUJOCO)", "MuJoCo Initializing...", "")
        )
        tile_side = (
            self._annotate_tile(cv2.resize(sim_side, (tw, th), interpolation=cv2.INTER_AREA), "4. SIM SIDE (MUJOCO)", include_telemetry=False)
            if sim_side is not None
            else self._placeholder_tile(tw, th, "4. SIM SIDE (MUJOCO)", "MuJoCo Initializing...", "")
        )

        sep_v = np.full((th, 2, 3), (45, 58, 82), dtype=np.uint8)
        top_row = np.hstack([tile_rgb, sep_v, tile_dep])
        bot_row = np.hstack([tile_head, sep_v, tile_side])
        # Highlight divider between Real (top) and Sim (bottom)
        sep_h = np.full((2, top_row.shape[1], 3), (248, 189, 56), dtype=np.uint8)
        grid = np.vstack([top_row, sep_h, bot_row])
        ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        return buf.tobytes() if ok else b""

    def refresh_cameras(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_render_t) < 0.08:
            return
        self._last_render_t = now
        if self.env is None:
            return
        cam_names = ("cam_head_sim", "cam_side_sim", "cam_top_sim", "cam_wrist_sim")
        raw_tiles: dict[str, np.ndarray] = {}
        frames: dict[str, bytes] = {}
        for cname in cam_names:
            res = self.env.get_rgbd(cam=cname, width=480, height=360)
            if res is not None and res.get("color") is not None:
                raw_tiles[cname] = res["color"]
                frames[cname] = self._encode_jpeg(res["color"], cname)
        if raw_tiles:
            frames["multi"] = self._build_multi_grid_jpeg(raw_tiles)
            with self._frame_lock:
                self._raw_sim_rgb.update(raw_tiles)
                self._frames_jpeg.update(frames)

    def get_camera_jpeg(self, cam: str | None = None) -> bytes:
        target_cam = cam or self.active_camera
        if target_cam == "real2sim":
            return self._build_real2sim_grid_jpeg()
        if target_cam == "cam_real_rgb":
            rs_fr = self.realsense.get_latest_frame()
            if rs_fr is not None:
                return self._encode_jpeg(rs_fr.color_rgb, f"REAL D435 RGB ({rs_fr.serial})")
            if self.real_rgb_jpeg is not None:
                return self.real_rgb_jpeg
            tile = self._placeholder_tile(640, 480, "REAL D435 RGB (OFFLINE)", "RealSense D435 Not Connected", "Plug USB 3.0 D435 & click [Connect D435]")
            _, buf = cv2.imencode(".jpg", tile)
            return buf.tobytes()
        if target_cam == "cam_real_depth":
            rs_fr = self.realsense.get_latest_frame()
            if rs_fr is not None:
                return self._encode_jpeg(rs_fr.depth_vis_rgb, f"REAL D435 DEPTH ({rs_fr.serial})")
            tile = self._placeholder_tile(640, 480, "REAL D435 DEPTH (OFFLINE)", "Aligned Depth Stream Offline", "Plug USB 3.0 D435 & click [Connect D435]")
            _, buf = cv2.imencode(".jpg", tile)
            return buf.tobytes()
        with self._frame_lock:
            jpg = self._frames_jpeg.get(target_cam) or self._frames_jpeg.get("multi") or self._frames_jpeg.get("cam_head_sim")
        if jpg:
            return jpg
        blank = np.full((480, 640, 3), 24, dtype=np.uint8)
        cv2.putText(blank, "No camera frame yet", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
        _, buf = cv2.imencode(".jpg", blank)
        return buf.tobytes()

    # ---------- RealSense D435 & One-Click Real2Sim ----------

    def connect_realsense(
        self,
        *,
        serial: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
    ) -> dict[str, Any]:
        res = self.realsense.connect(serial=serial, width=width, height=height, fps=fps)
        if res.get("ok"):
            self.active_camera = "real2sim"
            self.emit(
                "thinking",
                {
                    "phase": "REALSENSE",
                    "title": f"已连接真实相机：{res.get('device_name')} ({res.get('serial')})",
                    "detail": (
                        f"数据流：{res.get('profile')} · USB：{res.get('usb_type') or 'unknown'} · "
                        f"外参：{res.get('extrinsic_path')}"
                        + ("（当前使用模板外参，建议替换为你的手眼标定矩阵）" if res.get("extrinsic_is_template") else "（已加载标定外参）")
                    ),
                },
            )
        else:
            self.emit(
                "thinking",
                {
                    "phase": "ERROR",
                    "title": "RealSense D435 连接失败",
                    "detail": str(res.get("error", "未检测到设备")),
                },
            )
        return {**res, "status": self.get_status()}

    def disconnect_realsense(self) -> dict[str, Any]:
        res = self.realsense.disconnect()
        self.emit(
            "thinking",
            {
                "phase": "REALSENSE",
                "title": "已断开 RealSense D435 相机",
                "detail": "USB 视频流已安全释放。",
            },
        )
        return {**res, "status": self.get_status()}

    def capture_realsense_to_real2sim(self, *, use_sam: bool = False) -> dict[str, Any]:
        """Capture current aligned RealSense D435 RGB-D frame, run perception, and rebuild MuJoCo live."""
        if self._busy:
            return {"ok": False, "error": "当前正在执行任务，请稍候或先触发急停后再重建场景"}

        try:
            with self._env_lock:
                q_cur = self.env.get_state().q if self.env is not None else Q_READY.copy()
                g_cur = self.env.get_state().gripper_width_m if self.env is not None else 0.08
            obs, fr = self.realsense.build_perception_obs(q_arm=q_cur, gripper_width_m=g_cur)
        except Exception as exc:  # noqa: BLE001
            self.emit(
                "thinking",
                {
                    "phase": "ERROR",
                    "title": "实景采集失败",
                    "detail": str(exc),
                },
            )
            return {"ok": False, "error": str(exc)}

        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        scene_id = f"real_d435_{ts_tag}"
        cap_dir = self._capture_root / scene_id
        cap_dir.mkdir(parents=True, exist_ok=True)

        # Save raw aligned RGB-D artifacts for full reproducibility & failure replay
        cv2.imwrite(str(cap_dir / "rgb.png"), cv2.cvtColor(fr.color_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(cap_dir / "depth_colormap.png"), cv2.cvtColor(fr.depth_vis_rgb, cv2.COLOR_RGB2BGR))
        cam_head = obs["vision"]["cam_head"]
        np.savez_compressed(
            str(cap_dir / "frame.npz"),
            cam_head__color=cam_head["color"],
            cam_head__depth=cam_head["depth"],
            cam_head__intrinsic_matrix=cam_head["intrinsic_matrix"],
            cam_head__extrinsic_matrix=cam_head["extrinsic_matrix"],
            right_arm_joint_state=obs["state"]["right_arm_joint_state"],
        )

        self.emit(
            "thinking",
            {
                "phase": "VA_PERCEPTION",
                "title": f"已采集 D435 实景帧 ({fr.color_rgb.shape[1]}×{fr.color_rgb.shape[0]}) · 开始点云感知与 Real2Sim",
                "detail": (
                    f"相机：{fr.device_name} ({fr.serial}) · 外参：{self.realsense.extrinsic_path.name}"
                    + (" [模板外参]" if self.realsense.extrinsic_is_template else " [标定外参]")
                    + f"\n原始帧已归档：{cap_dir}"
                ),
            },
        )

        sg, _raw = perceive_to_scene_graph(
            obs,
            scene_id=scene_id,
            use_sam=bool(use_sam),
            use_depth_fallback=True,
            save_cloud_dir=cap_dir / "clouds",
        )
        sg.table_height_m = round(float(self.realsense.table_z_in_base), 5)

        with self._env_lock:
            if self.env is not None:
                self.env.close()
            self.preset = f"real2sim:{scene_id}"
            self.scene = sg
            self.built = build_mujoco_scene(sg, cap_dir / "mujoco")
            self.env = MuJoCoEnv(xml_path=self.built.world_xml, table_z_in_base=self.scene.table_height_m)
            self.env.on_step_callback = lambda _e: self.refresh_cameras(force=False)
            self._last_capture_dir = str(cap_dir)
            self.active_camera = "real2sim"
            self.status_phase = "idle"
            self.status_text = f"实景 Real2Sim 重建完成：识别 {len(sg.objects)} 个物体"
            self.refresh_cameras(force=True)

        obj_lines = [
            f"- {o.id} ({o.geometry}, 尺寸={[round(v*100,1) for v in o.dimensions]} cm, "
            f"基座坐标={[round(v,3) for v in o.pose_wxyz[:3]]} m)"
            for o in sg.objects
        ]
        detail_msg = (
            f"检测到 {len(sg.objects)} 个桌面物体，已自动生成 MuJoCo 场景并同步到下方仿真视角：\n"
            + ("\n".join(obj_lines) if obj_lines else "（当前桌面未检测到有效物体，请检查相机视野与 T_base_cam 外参标定）")
            + f"\nMuJoCo XML：{self.built.world_xml}"
        )
        self.emit(
            "thinking",
            {
                "phase": "REAL2SIM",
                "title": f"Real2Sim 重建完成：{scene_id}（{len(sg.objects)} 个物体）",
                "detail": detail_msg,
                "data": sg.to_dict(),
            },
        )
        return {
            "ok": True,
            "scene_id": scene_id,
            "capture_dir": str(cap_dir),
            "world_xml": str(self.built.world_xml),
            "objects_detected": len(sg.objects),
            **self.get_status(),
        }

    def load_preset(self, preset: str) -> dict[str, Any]:
        with self._env_lock:
            if self.env is not None:
                self.env.close()
            self.preset = preset
            self.scene = make_preset_scene(preset)
            self.real_rgb_jpeg = None
            scene_dir = self._tmp_root / f"{preset}_{int(time.time() * 1000)}"
            self.built = build_mujoco_scene(self.scene, scene_dir)
            self.env = MuJoCoEnv(xml_path=self.built.world_xml, table_z_in_base=self.scene.table_height_m)
            self.env.on_step_callback = lambda _e: self.refresh_cameras(force=False)
            self.status_phase = "idle"
            self.status_text = f"已加载场景：{preset}"
            self.refresh_cameras(force=True)

        self.emit(
            "thinking",
            {
                "phase": "REAL2SIM",
                "title": f"Real2Sim 场景就绪：{preset}",
                "detail": (
                    f"已生成 MuJoCo 物理仿真场景（{len(self.scene.objects)} 个可操作物体，"
                    f"{len(self.scene.obstacles)} 个静态障碍物），基座系 `panda_link0` 对齐完成。"
                ),
                "data": self.scene.to_dict(),
            },
        )
        return self.get_status()

    def load_npz_scene(self, npz_path: str) -> dict[str, Any]:
        p = Path(npz_path)
        if not p.is_file():
            raise FileNotFoundError(f"NPZ file not found: {npz_path}")
        sg, raw = scene_graph_from_npz(p, scene_id=p.stem)
        rgb = raw.get("rgb")
        if rgb is not None:
            self.real_rgb_jpeg = self._encode_jpeg(rgb, "cam_real_rgb")
        with self._env_lock:
            if self.env is not None:
                self.env.close()
            self.preset = f"npz:{p.name}"
            self.scene = sg
            scene_dir = self._tmp_root / f"npz_{int(time.time() * 1000)}"
            self.built = build_mujoco_scene(self.scene, scene_dir)
            self.env = MuJoCoEnv(xml_path=self.built.world_xml, table_z_in_base=self.scene.table_height_m)
            self.env.on_step_callback = lambda _e: self.refresh_cameras(force=False)
            self.refresh_cameras(force=True)
        self.emit(
            "thinking",
            {
                "phase": "VA_PERCEPTION",
                "title": f"已从真实 RGB-D 重建场景：{p.name}",
                "detail": f"识别到 {len(sg.objects)} 个桌面物体，并自动构建 MuJoCo 仿真场景。",
                "data": sg.to_dict(),
            },
        )
        return self.get_status()

    # ---------- Status & Skills ----------

    def get_status(self) -> dict[str, Any]:
        st = self.env.get_state() if self.env is not None else None
        obj_live = {}
        if self.env is not None:
            for oid in self.env.get_object_names():
                p = self.env.get_object_pos(oid)
                obj_live[oid] = [round(float(v), 4) for v in p]
        return {
            "busy": self._busy,
            "phase": self.status_phase,
            "status_text": self.status_text,
            "preset": self.preset,
            "active_camera": self.active_camera,
            "has_real_rgb": (self.real_rgb_jpeg is not None) or (self.realsense.get_latest_frame() is not None),
            "realsense": self.realsense.get_status(),
            "last_capture_dir": self._last_capture_dir,
            "show_overlay": self.show_overlay,
            "backend": self.backend_kind,
            "model": self.backend_model,
            "reasoning_effort": self.codex_reasoning_effort,
            "fast_mode": self.codex_fast_mode,
            "scene": self.scene.to_dict(),
            "objects_live": obj_live,
            "robot": None
            if st is None
            else {
                "q_deg": [round(float(np.degrees(v)), 1) for v in st.q],
                "tcp_xyz": [round(float(v), 4) for v in st.tcp_pose_base[:3, 3]],
                "gripper_mm": round(float(st.gripper_width_m * 1000.0), 1),
                "is_grasped": bool(st.gripper_is_grasped),
                "safety_rejects": int(self.env.safety_rejects) if self.env is not None else 0,
            },
            "skills_count": len(self.registry.list_skills(active_only=True)),
        }

    def list_skills_detail(self) -> list[dict[str, Any]]:
        out = []
        for sk in self.registry.list_skills(active_only=True):
            out.append(
                {
                    "skill_name": sk.skill_name,
                    "version": sk.version,
                    "category": sk.category,
                    "description": sk.description,
                    "preconditions": sk.preconditions,
                    "sim_success_rate": sk.sim_success_rate,
                    "total_trials": sk.total_trials,
                    "parent_version": sk.parent_version,
                    "code": sk.read_code(),
                }
            )
        return out

    def estop(self) -> dict[str, Any]:
        if self.env is not None:
            self.env.stop()
        self.status_phase = "estop"
        self.status_text = "已触发急停 E-STOP（点击重置场景恢复）"
        self.emit(
            "thinking",
            {
                "phase": "ESTOP",
                "title": "触发紧急停止（E-STOP）",
                "detail": "已立即锁定当前关节目标并中止正在执行的动作。",
            },
        )
        return self.get_status()

    # ---------- Natural Language Command Execution ----------

    def _resolve_target_and_intent(self, text: str) -> tuple[str, str | None]:
        t = text.strip().lower()
        if any(k in t for k in ("重置", "reset", "复位", "恢复", "reload")):
            return "reset", None
        if any(k in t for k in ("推", "push", "移开", "拨开")):
            intent = "push"
        else:
            intent = "grasp"

        # Match target object by id, color, type, or Chinese keyword
        objs = self.scene.objects
        if not objs:
            return intent, None
        for o in objs:
            oid = o.id.lower()
            otype = o.type.lower()
            color = str((o.extra or {}).get("color", "")).lower()
            label_zh = str((o.extra or {}).get("label_zh", "")).lower()
            if oid in t or otype in t or (label_zh and label_zh in t):
                return intent, o.id
            if ("杯" in t or "cup" in t or "碗" in t or "蓝" in t or "blue" in t) and (o.hollow or "cup" in oid or color == "blue"):
                return intent, o.id
            if ("块" in t or "block" in t or "盒" in t or "橙" in t or "orange" in t or "红" in t or "red" in t) and (not o.hollow):
                return intent, o.id
        return intent, objs[0].id

    def _make_llm_backend(
        self,
        backend: str,
        model: str | None,
        *,
        reasoning_effort: str | None = None,
        fast_mode: bool = False,
    ):
        b = (backend or self.backend_kind or "mock").strip().lower()
        if b == "mock":
            return _offline_demo_llm()
        kw: dict[str, Any] = {}
        if model and model.strip():
            kw["model"] = model.strip()
        if b == "codex":
            kw["workdir"] = Path(__file__).resolve().parents[2]
            if reasoning_effort:
                kw["reasoning_effort"] = reasoning_effort
            kw["fast_mode"] = bool(fast_mode)
        return create_llm_backend(b, **kw)

    def submit_command(
        self,
        command: str,
        *,
        backend: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        fast_mode: bool | None = None,
    ) -> dict[str, Any]:
        cmd = command.strip()
        if not cmd:
            return {"ok": False, "error": "指令不能为空"}
        if self._busy:
            return {"ok": False, "error": "当前正在执行上一条任务，请稍候或点击急停"}
        if backend:
            self.backend_kind = backend
        if model is not None:
            self.backend_model = model
        if reasoning_effort is not None:
            self.codex_reasoning_effort = str(reasoning_effort)
        if fast_mode is not None:
            self.codex_fast_mode = bool(fast_mode)

        self._busy = True
        self._worker_thr = threading.Thread(
            target=self._run_command_worker,
            args=(cmd, self.backend_kind, self.backend_model, self.codex_reasoning_effort, self.codex_fast_mode),
            daemon=True,
        )
        self._worker_thr.start()
        return {
            "ok": True,
            "accepted": True,
            "command": cmd,
            "backend": self.backend_kind,
            "model": self.backend_model,
            "reasoning_effort": self.codex_reasoning_effort if self.backend_kind == "codex" else None,
            "fast_mode": self.codex_fast_mode if self.backend_kind == "codex" else None,
        }

    def _execute_code_live_in_studio(self, code: str, target_id: str, params: dict[str, Any] | None = None) -> SkillOutcome:
        violations = validate_skill_code(code)
        if violations:
            return SkillOutcome(ok=False, fail_code="sandbox_violation", message="; ".join(violations))
        with self._env_lock:
            assert self.env is not None
            # Sync live object positions into a fresh SceneGraph snapshot before executing
            sg_live = deepcopy(self.scene)
            for o in sg_live.objects:
                try:
                    T_o = self.env.get_object_pose(o.id)
                    o.pose_wxyz = [float(v) for v in T_to_pose_wxyz(T_o)]
                except KeyError:
                    pass
            ns: dict[str, Any] = {"__builtins__": _safe_builtins(), "__name__": "studio_live_skill"}
            exec(compile(code, "<studio_live_skill>", "exec"), ns, ns)  # noqa: S102
            out: SkillOutcome = ns["execute"](RobotAPI(self.env), sg_live, target_id, dict(params or {}))
            self.refresh_cameras(force=True)
            return out

    def _run_command_worker(
        self,
        cmd: str,
        backend: str,
        model: str,
        reasoning_effort: str,
        fast_mode: bool,
    ) -> None:
        try:
            evt_meta: dict[str, Any] = {"text": cmd, "backend": backend, "model": model}
            if backend == "codex":
                evt_meta["reasoning_effort"] = reasoning_effort
                evt_meta["fast_mode"] = fast_mode
            self.emit("user_command", evt_meta)
            self.status_phase = "thinking"
            self.status_text = f"正在解析指令：{cmd}"

            intent, target_id = self._resolve_target_and_intent(cmd)
            if intent == "reset":
                self.load_preset(self.preset)
                self.emit("result", {"ok": True, "message": f"场景 {self.preset} 已重置完成。"})
                return

            if target_id is None:
                self.emit("thinking", {"phase": "LA_PARSE", "title": "未找到目标物体", "detail": "当前场景中没有可操作物体。"})
                self.emit("result", {"ok": False, "message": "未找到目标物体"})
                return

            obj = next(o for o in self.scene.objects if o.id == target_id)
            self.emit(
                "thinking",
                {
                    "phase": "LA_PARSE",
                    "title": f"任务理解：intent={intent} · 目标={target_id}",
                    "detail": (
                        f"锁定物体 `{obj.id}`（几何={obj.geometry}，尺寸={[round(v*100,1) for v in obj.dimensions]} cm，"
                        f"空心={obj.hollow}，静态障碍数={len(self.scene.obstacles)}）。"
                    ),
                },
            )

            # Direct push primitive shortcut
            if intent == "push":
                sk_push = self.registry.get_skill("push")
                assert sk_push is not None
                self.status_phase = "executing"
                self.status_text = f"执行推动原语 push → {target_id}"
                self.emit(
                    "thinking",
                    {
                        "phase": "EXEC_LIVE",
                        "title": "检索命中原子技能：push v1.0",
                        "detail": "调用安全闭指平面推动技能，将物体沿 -Y 方向推离。",
                        "code": sk_push.read_code(),
                    },
                )
                out = self._execute_code_live_in_studio(sk_push.read_code(), target_id, {"direction_xy": [0.0, -1.0], "push_distance_m": 0.08})
                self.status_phase = "idle"
                self.status_text = "执行完成" if out.ok else f"执行失败：{out.message}"
                self.emit("result", {"ok": out.ok, "message": out.message, "skill": "push"})
                return

            # Grasp flow: Step 1 -> Retrieve existing skills
            retrieved = self.registry.retrieve_for_grasp(self.scene, target_id)
            self.emit(
                "thinking",
                {
                    "phase": "SKILL_RETRIEVE",
                    "title": f"技能库检索完成（命中 {len(retrieved)} 个候选）",
                    "detail": "排序列表：" + (", ".join(f"{s.skill_name} v{s.version}" for s in retrieved) or "无匹配技能"),
                },
            )

            # Step 2 -> Run SkyDiscover-style retrieval + multi-branch evolution
            self.status_phase = "evolving"
            self.status_text = f"MuJoCo 沙盒评估与自进化中（后端：{backend}）..."
            llm = self._make_llm_backend(
                backend,
                model,
                reasoning_effort=reasoning_effort,
                fast_mode=fast_mode,
            )
            engine = SelfEvolutionEngine(
                self.registry,
                llm,
                max_rounds=3,
                n_branches=2,
                n_perturbations=1,
            )
            evo = engine.run(cmd, deepcopy(self.scene), target_id, auto_register=True)

            # Stream every evaluated candidate in the archive as rich thinking cards
            for c in evo.archive:
                rep = c.eval_report
                tag = "SIM_EVAL" if c.round_idx == 0 else "LLM_EVOLVE"
                verdict = "通过" if rep.ok else "未通过"
                self.emit(
                    "thinking",
                    {
                        "phase": tag,
                        "title": f"[Round {c.round_idx}] {c.skill_name} · {verdict}（得分 J={rep.score:.2f}，成功率 {rep.success_rate*100:.0f}%）",
                        "detail": (
                            f"假设：{c.hypothesis}\n"
                            f"平均抬升：{rep.mean_lift_m*100:.1f} cm · 耗时：{rep.mean_duration_s:.2f} s"
                            + (f"\n失败诊断：{'; '.join(rep.failure_modes)}" if rep.failure_modes else "")
                        ),
                        "code": c.code,
                        "eval": rep.summary_dict(),
                    },
                )

            if not evo.ok or evo.best_candidate is None:
                self.status_phase = "idle"
                self.status_text = "仿真验证未通过（已阻止上机）"
                self.emit("result", {"ok": False, "message": "所有候选策略在 MuJoCo 门控中均未通过，已安全中止。"})
                return

            if evo.evolved and evo.registered_record is not None:
                self.emit(
                    "thinking",
                    {
                        "phase": "SKILL_REGISTER",
                        "title": f"自进化成功 · 新技能已入库：{evo.selected_skill_name} v{evo.selected_version}",
                        "detail": "已通过 AST 沙盒校验与 MuJoCo 扰动验证，写入 SQLite 技能谱系库，后续同类场景将零 LLM 直接复用。",
                    },
                )

            # Step 3 -> Execute winning skill live in the Studio MuJoCo camera view!
            self.status_phase = "executing"
            self.status_text = f"正在实时执行胜出策略：{evo.selected_skill_name} v{evo.selected_version}"
            self.emit(
                "thinking",
                {
                    "phase": "EXEC_LIVE",
                    "title": f"开始实时执行：{evo.selected_skill_name} v{evo.selected_version}",
                    "detail": "通过安全门控，正在驱动 Franka 机械臂执行并同步推送实时摄像头画面...",
                },
            )
            # Reset live scene before playing back winning skill cleanly
            with self._env_lock:
                assert self.env is not None
                self.env.reset(Q_READY, gripper_width_m=0.08)
                self.refresh_cameras(force=True)
            out = self._execute_code_live_in_studio(evo.best_candidate.code, target_id)
            self.status_phase = "idle"
            self.status_text = f"完成：{evo.selected_skill_name}（{'成功' if out.ok else out.message}）"
            self.emit(
                "result",
                {
                    "ok": out.ok,
                    "evolved": evo.evolved,
                    "skill": evo.selected_skill_name,
                    "version": evo.selected_version,
                    "message": out.message,
                },
            )
        except Exception as exc:  # noqa: BLE001
            self.status_phase = "idle"
            self.status_text = f"错误：{exc}"
            self.emit(
                "thinking",
                {
                    "phase": "ERROR",
                    "title": f"执行异常：{type(exc).__name__}",
                    "detail": str(exc),
                },
            )
            self.emit("result", {"ok": False, "message": f"{type(exc).__name__}: {exc}"})
        finally:
            self._busy = False
