"""Direct USB Intel RealSense D435 / D435i RGB-D streaming manager (`pyrealsense2`).

Features:
  - Lazy `pyrealsense2` import so environments without hardware drivers still work cleanly.
  - Background capture thread with depth-to-color alignment (`rs.align(rs.stream.color)`).
  - Automatic USB3 -> USB2 stream profile fallback (`640x480@30` -> `640x480@15` -> `424x240@15`).
  - Thread-safe latest frame snapshot: aligned RGB `(H,W,3)` uint8, depth `(H,W)` float32 (meters),
    pseudo-color depth visualization `(H,W,3)` uint8 RGB, and pinhole intrinsic matrix `K (3,3)`.
  - Calibrated extrinsic `T_base_cam` loader (`OpenCV optical -> panda_link0`) with automatic
    conversion to `ultra-lavira` USD world-camera matrix (`T_world_cam_usd`) for Real2Sim.
  - Supports deterministic frame injection (`inject_frame(...)`) for offline testing without hardware.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from franka_rsi.core.frames import Q_READY, T_world_base

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CUSTOM_EXTRINSIC = REPO_ROOT / "config" / "T_base_cam.txt"
DEFAULT_TEMPLATE_EXTRINSIC = REPO_ROOT / "third_party" / "ultra-lavira-code" / "config" / "T_base_cam.example.txt"


@dataclass
class RealSenseFrame:
    color_rgb: np.ndarray          # (H, W, 3) uint8 RGB
    depth_m: np.ndarray            # (H, W) float32 meters, invalid -> np.inf
    depth_vis_rgb: np.ndarray      # (H, W, 3) uint8 RGB pseudo-color depth
    intrinsic_matrix: np.ndarray   # (3, 3) float64
    timestamp: float
    serial: str
    device_name: str


def depth_to_colormap_rgb(
    depth_m: np.ndarray,
    *,
    min_m: float = 0.20,
    max_m: float = 1.50,
    show_legend: bool = True,
) -> np.ndarray:
    """Convert metric depth `(H, W)` float32 (meters) into a clean TURBO RGB pseudo-color image."""
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0.01) & (d < 10.0)
    h, w = d.shape[:2]
    norm = np.zeros((h, w), dtype=np.uint8)
    if np.any(valid):
        clipped = np.clip(d[valid], float(min_m), float(max_m))
        # Closer objects -> warm/bright, farther -> cool blue (invert for intuitive robotics view)
        scaled = (1.0 - (clipped - float(min_m)) / max(float(max_m - min_m), 1e-4)) * 255.0
        norm[valid] = np.clip(scaled, 0.0, 255.0).astype(np.uint8)

    cmap_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    # Render invalid / occluded depth pixels as dark slate instead of harsh red/black
    cmap_bgr[~valid] = (32, 24, 18)

    if show_legend and w >= 220 and h >= 120:
        bar_w = min(140, w // 3)
        bar_h = 10
        x0 = w - bar_w - 12
        y0 = h - bar_h - 18
        grad = np.linspace(255, 0, bar_w, dtype=np.uint8)[None, :]
        grad_bar = cv2.applyColorMap(np.repeat(grad, bar_h, axis=0), cv2.COLORMAP_TURBO)
        cv2.rectangle(cmap_bgr, (x0 - 4, y0 - 14), (x0 + bar_w + 4, y0 + bar_h + 14), (14, 18, 28), -1)
        cmap_bgr[y0 : y0 + bar_h, x0 : x0 + bar_w] = grad_bar
        cv2.putText(
            cmap_bgr,
            f"{min_m:.1f}m",
            (x0 - 2, y0 - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (220, 235, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            cmap_bgr,
            f"{max_m:.1f}m",
            (x0 + bar_w - 30, y0 - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (220, 235, 255),
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)


def _validate_se3_matrix(mat: np.ndarray, source: Path) -> None:
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 extrinsic matrix in {source}, got shape {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"Non-finite values in extrinsic matrix: {source}")
    if not np.allclose(mat[3], [0.0, 0.0, 0.0, 1.0], atol=1e-4):
        raise ValueError(f"Invalid homogeneous bottom row in extrinsic matrix {source}: {mat[3].tolist()}")
    R = mat[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-2) or float(np.linalg.det(R)) < 0.98:
        raise ValueError(f"Rotation block of extrinsic matrix {source} is not valid SO(3)")


def load_extrinsic_matrix(path: str | Path | None = None) -> tuple[np.ndarray, Path, bool]:
    """Load and validate 4x4 `T_base_cam` (`OpenCV optical -> panda_link0`).

    Returns `(T_base_cam, resolved_path, is_template_fallback)`.
    """
    candidates: list[Path] = []
    if path is not None and str(path).strip():
        candidates.append(Path(path))
    else:
        candidates.extend([DEFAULT_CUSTOM_EXTRINSIC, DEFAULT_TEMPLATE_EXTRINSIC])

    tpl_resolved = DEFAULT_TEMPLATE_EXTRINSIC.resolve()
    for p in candidates:
        if p.is_file():
            rp = p.resolve()
            if rp.suffix.lower() == ".npy":
                mat = np.asarray(np.load(str(rp)), dtype=np.float64)
            else:
                mat = np.asarray(np.loadtxt(str(rp)), dtype=np.float64)
            _validate_se3_matrix(mat, rp)
            is_tpl = (rp == tpl_resolved) or ("example" in rp.name.lower()) or ("template" in rp.name.lower())
            if not is_tpl and tpl_resolved.is_file():
                is_tpl = np.allclose(mat, np.loadtxt(tpl_resolved))
            return mat, rp, is_tpl

    raise FileNotFoundError("No T_base_cam extrinsic matrix file found.")


def list_realsense_devices() -> list[dict[str, str]]:
    """Enumerate currently attached Intel RealSense USB devices without opening video streams."""
    try:
        import pyrealsense2 as rs
    except ImportError:
        return []
    out: list[dict[str, str]] = []
    try:
        ctx = rs.context()
        for dev in ctx.query_devices():
            info: dict[str, str] = {}
            for key, ci in (
                ("name", rs.camera_info.name),
                ("serial", rs.camera_info.serial_number),
                ("product_line", rs.camera_info.product_line),
                ("firmware", rs.camera_info.firmware_version),
                ("usb_type", rs.camera_info.usb_type_descriptor),
            ):
                try:
                    info[key] = dev.get_info(ci)
                except Exception:  # noqa: BLE001
                    info[key] = ""
            out.append(info)
    except Exception:  # noqa: BLE001
        return []
    return out


class RealSenseD435Manager:
    """Thread-safe USB RealSense D435/D435i manager with live aligned RGB-D streaming."""

    def __init__(
        self,
        *,
        serial: str | None = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        extrinsic_path: str | Path | None = None,
        table_z_in_base: float = 0.0,
        depth_min_m: float = 0.20,
        depth_max_m: float = 1.50,
    ):
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._pipe = None

        self.requested_serial = (serial or "").strip()
        if self.requested_serial.startswith("<") and self.requested_serial.endswith(">"):
            self.requested_serial = ""
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.table_z_in_base = float(table_z_in_base)
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)

        self.T_base_cam, self.extrinsic_path, self.extrinsic_is_template = load_extrinsic_matrix(extrinsic_path)

        self._connected = False
        self._active_serial = ""
        self._device_name = ""
        self._usb_type = ""
        self._stream_profile = ""
        self._last_error = ""
        self._latest_frame: RealSenseFrame | None = None
        self._frame_count = 0
        self._measured_fps = 0.0
        self._fps_t0 = time.monotonic()
        self._fps_n0 = 0
        self._injected_mode = False

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._connected or self._injected_mode

    def set_extrinsic(self, extrinsic_path: str | Path, *, table_z_in_base: float | None = None) -> dict[str, Any]:
        mat, p, is_tpl = load_extrinsic_matrix(extrinsic_path)
        with self._lock:
            self.T_base_cam = mat
            self.extrinsic_path = p
            self.extrinsic_is_template = is_tpl
            if table_z_in_base is not None:
                self.table_z_in_base = float(table_z_in_base)
        return self.get_status()

    def sdk_available(self) -> bool:
        try:
            import pyrealsense2  # noqa: F401
            return True
        except ImportError:
            return False

    def connect(
        self,
        *,
        serial: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
    ) -> dict[str, Any]:
        """Attempt to open a USB RealSense D435/D435i stream and start the background reader."""
        if serial is not None:
            self.requested_serial = serial.strip()
        if width is not None:
            self.width = int(width)
        if height is not None:
            self.height = int(height)
        if fps is not None:
            self.fps = int(fps)

        self.disconnect()
        if not self.sdk_available():
            with self._lock:
                self._connected = False
                self._last_error = "pyrealsense2 未安装，请先运行 pip install pyrealsense2"
            return {"ok": False, "error": self._last_error, **self.get_status()}

        import pyrealsense2 as rs

        devices = list_realsense_devices()
        if not devices:
            with self._lock:
                self._connected = False
                self._last_error = "未检测到 USB 直连的 Intel RealSense D435 设备（请检查 USB 3.0 线缆连接）"
            return {"ok": False, "error": self._last_error, **self.get_status()}

        chosen = None
        if self.requested_serial:
            for d in devices:
                if d.get("serial") == self.requested_serial:
                    chosen = d
                    break
            if chosen is None:
                with self._lock:
                    self._last_error = f"未找到指定序列号的 RealSense 设备：{self.requested_serial}"
                return {"ok": False, "error": self._last_error, **self.get_status()}
        else:
            # Prefer D435/D435i if multiple cameras are attached
            for d in devices:
                if "435" in d.get("name", ""):
                    chosen = d
                    break
            chosen = chosen or devices[0]

        serial_use = chosen.get("serial", "")
        profiles_to_try = [
            (self.width, self.height, self.fps),
            (640, 480, 30),
            (640, 480, 15),
            (424, 240, 15),
        ]
        seen_profiles: set[tuple[int, int, int]] = set()
        pipe = rs.pipeline()
        prof = None
        last_exc: Exception | None = None
        active_profile = (self.width, self.height, self.fps)

        for pw, ph, pfps in profiles_to_try:
            key = (pw, ph, pfps)
            if key in seen_profiles:
                continue
            seen_profiles.add(key)
            try:
                cfg = rs.config()
                if serial_use:
                    cfg.enable_device(serial_use)
                cfg.enable_stream(rs.stream.color, pw, ph, rs.format.rgb8, pfps)
                cfg.enable_stream(rs.stream.depth, pw, ph, rs.format.z16, pfps)
                prof = pipe.start(cfg)
                active_profile = key
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                try:
                    pipe.stop()
                except Exception:  # noqa: BLE001
                    pass
                pipe = rs.pipeline()

        if prof is None:
            with self._lock:
                self._connected = False
                self._last_error = f"RealSense 打开数据流失败：{last_exc}"
            return {"ok": False, "error": self._last_error, **self.get_status()}

        scale = float(prof.get_device().first_depth_sensor().get_depth_scale())
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        align = rs.align(rs.stream.color)

        with self._lock:
            self._latest_frame = None
            self._pipe = pipe
            self._connected = True
            self._injected_mode = False
            self._active_serial = serial_use
            self._device_name = chosen.get("name", "Intel RealSense")
            self._usb_type = chosen.get("usb_type", "")
            self._stream_profile = f"{active_profile[0]}x{active_profile[1]}@{active_profile[2]}fps"
            self._last_error = ""
            self._frame_count = 0
            self._measured_fps = 0.0
            self._fps_t0 = time.monotonic()
            self._fps_n0 = 0

        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(pipe, align, scale, K, serial_use, self._device_name),
            daemon=True,
            name="realsense-d435-capture",
        )
        self._thread.start()

        # Wait briefly for first frame so UI immediately sees live RGB + Depth
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if self.get_latest_frame() is not None:
                break
            time.sleep(0.04)

        return {"ok": True, **self.get_status()}

    def _capture_loop(
        self,
        pipe: Any,
        align: Any,
        depth_scale: float,
        K: np.ndarray,
        serial: str,
        device_name: str,
    ) -> None:
        consecutive_errors = 0
        while not self._stop_evt.is_set():
            try:
                frames = pipe.wait_for_frames(timeout_ms=1500)
                aligned = align.process(frames)
                c_frame = aligned.get_color_frame()
                d_frame = aligned.get_depth_frame()
                if not c_frame or not d_frame:
                    continue

                color_rgb = np.asanyarray(c_frame.get_data()).copy()
                depth_raw = np.asanyarray(d_frame.get_data()).astype(np.float32) * depth_scale
                depth_raw[depth_raw <= 0.0] = np.inf
                depth_vis = depth_to_colormap_rgb(
                    depth_raw,
                    min_m=self.depth_min_m,
                    max_m=self.depth_max_m,
                )
                fr = RealSenseFrame(
                    color_rgb=color_rgb,
                    depth_m=depth_raw,
                    depth_vis_rgb=depth_vis,
                    intrinsic_matrix=K.copy(),
                    timestamp=time.time(),
                    serial=serial,
                    device_name=device_name,
                )
                now = time.monotonic()
                with self._lock:
                    if self._pipe is not pipe or self._stop_evt.is_set():
                        break
                    self._latest_frame = fr
                    self._frame_count += 1
                    self._last_error = ""
                    dt = now - self._fps_t0
                    if dt >= 1.0:
                        self._measured_fps = (self._frame_count - self._fps_n0) / dt
                        self._fps_t0 = now
                        self._fps_n0 = self._frame_count
                consecutive_errors = 0
            except Exception as exc:  # noqa: BLE001
                consecutive_errors += 1
                with self._lock:
                    if self._pipe is not pipe:
                        break
                    self._last_error = f"读帧异常 ({consecutive_errors}): {exc}"
                    if consecutive_errors >= 5:
                        self._latest_frame = None
                        self._connected = False
                        self._last_error = f"RealSense 连接中断：{exc}"
                        break
                time.sleep(0.1)

        try:
            pipe.stop()
        except Exception:  # noqa: BLE001
            pass

    def disconnect(self) -> dict[str, Any]:
        self._stop_evt.set()
        thr = self._thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=2.0)
        self._thread = None
        with self._lock:
            if self._pipe is not None:
                try:
                    self._pipe.stop()
                except Exception:  # noqa: BLE001
                    pass
                self._pipe = None
            self._connected = False
            self._injected_mode = False
            self._latest_frame = None
            self._measured_fps = 0.0
        return {"ok": True, **self.get_status()}

    def inject_frame(
        self,
        color_rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsic_matrix: np.ndarray,
        *,
        serial: str = "MOCK-D435",
        device_name: str = "Intel RealSense D435 (Injected)",
    ) -> RealSenseFrame:
        """Inject a real/synthetic RGB-D frame for offline testing or `.npz` replay."""
        color = np.ascontiguousarray(color_rgb[..., :3], dtype=np.uint8)
        depth = np.asarray(depth_m, dtype=np.float32).copy()
        depth[depth <= 0.0] = np.inf
        vis = depth_to_colormap_rgb(depth, min_m=self.depth_min_m, max_m=self.depth_max_m)
        fr = RealSenseFrame(
            color_rgb=color,
            depth_m=depth,
            depth_vis_rgb=vis,
            intrinsic_matrix=np.asarray(intrinsic_matrix, dtype=np.float64).copy(),
            timestamp=time.time(),
            serial=serial,
            device_name=device_name,
        )
        with self._lock:
            self._latest_frame = fr
            self._injected_mode = True
            self._active_serial = serial
            self._device_name = device_name
            self._stream_profile = f"{color.shape[1]}x{color.shape[0]}@injected"
            self._last_error = ""
            self._frame_count += 1
        return fr

    def get_latest_frame(self) -> RealSenseFrame | None:
        with self._lock:
            return self._latest_frame

    def build_perception_obs(
        self,
        *,
        q_arm: np.ndarray | None = None,
        gripper_width_m: float = 0.08,
        max_frame_age_s: float = 5.0,
    ) -> tuple[dict[str, Any], RealSenseFrame]:
        """Package the latest D435 aligned RGB-D frame into an `obs` dict for `perceive_to_scene_graph`.

        P1-02: Rejects disconnected cameras, missing frames, or stale frames older than `max_frame_age_s`.
        """
        with self._lock:
            is_conn = bool(self._connected or self._injected_mode)
            fr = self._latest_frame
            T_bc = self.T_base_cam.copy()
            tz = float(self.table_z_in_base)

        if not is_conn or fr is None:
            raise RuntimeError("RealSense D435 当前未连接或无有效图像帧，请先连接 D435 相机。")
        age_s = time.time() - float(fr.timestamp)
        if not 0 <= age_s <= float(max_frame_age_s):
            raise RuntimeError(f"RealSense D435 图像帧已过期（{age_s:.1f}s > {max_frame_age_s:.1f}s），拒绝用于 Real2Sim。")

        # ultra-lavira detector convention: extrinsic_matrix is T_world_cam_usd
        # where T_world_cam_cv = T_world_base @ T_base_cam_cv, and T_usd = T_cv @ diag(1, -1, -1, 1)
        T_wb = T_world_base(tz)
        T_w_usd = T_wb @ T_bc @ np.diag([1.0, -1.0, -1.0, 1.0])

        q = Q_READY.copy() if q_arm is None else np.asarray(q_arm, dtype=float).ravel()[:7]
        g_norm = float(np.clip(gripper_width_m / 0.08, 0.0, 1.0))

        obs = {
            "vision": {
                "cam_head": {
                    "color": fr.color_rgb.copy(),
                    "depth": fr.depth_m.copy(),
                    "intrinsic_matrix": fr.intrinsic_matrix.copy(),
                    "extrinsic_matrix": T_w_usd,
                }
            },
            "state": {
                "right_arm_joint_state": q,
                "left_arm_joint_state": Q_READY.copy(),
                "right_ee_joint_state": np.array([g_norm], dtype=float),
            },
        }
        return obs, fr

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            has_frame = self._latest_frame is not None
            age_s = round(time.time() - self._latest_frame.timestamp, 2) if self._latest_frame else None
            return {
                "sdk_available": self.sdk_available(),
                "connected": bool(self._connected or self._injected_mode),
                "hardware_connected": bool(self._connected),
                "injected_mode": bool(self._injected_mode),
                "has_frame": has_frame,
                "frame_age_s": age_s,
                "serial": self._active_serial,
                "device_name": self._device_name,
                "usb_type": self._usb_type,
                "profile": self._stream_profile,
                "fps": round(self._measured_fps, 1),
                "frame_count": self._frame_count,
                "extrinsic_path": str(self.extrinsic_path),
                "extrinsic_is_template": bool(self.extrinsic_is_template),
                "table_z_in_base": self.table_z_in_base,
                "last_error": self._last_error,
            }
