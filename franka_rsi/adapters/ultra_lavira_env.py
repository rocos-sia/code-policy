"""Adapter wrapping `ultra-lavira-code` (`TabletopRealEnv` / `FrankaRealEnv` + `SafetyLayer`)
into the unified `RobotEnv` interface without modifying any file inside `ultra_lavira/`.

Hardening guarantees (P0/P1):
  - P0-01: Real-robot mode (`shadow=False, no_robot=False`) constructs upstream `FrankaRealEnv`
    via `runtime.make_env(...)` and starts its real-time loop instead of bypassing it.
  - P0-02: Synchronous motion verification checks driver errors, dropped/throttled sends,
    joint/TCP tracking convergence, and never logs dropped commands as accepted in `cmd_stream`.
  - P0-03: Explicit latched E-STOP (`_estop_latched`), checked on every interpolation tick,
    and revokes the hardware session permanently. Only Shadow allows `clear_estop()`.
  - P0-04: Enforces explicit gripper force contract (`[1.0, 70.0] N`) and passes requested force
    through to force-capable actuators (returning `False` on unsupported force hardware in real mode).
  - P0-07: Strict real-robot cell preflight rejecting `*.example.json`, placeholder IPs,
    mismatched TCP offsets, and initial joint state divergence.
  - P1-09: Continuous telemetry capture (`joint_states`, `tcp_poses`, `gripper_states`,
    `external_torques`, `action_log`) on every accepted motion tick and gripper event.
"""

from __future__ import annotations

from contextlib import contextmanager

import ipaddress
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp

from franka_rsi.adapters.pin_ik_solver import PinIKSolver, UltraLaViRAPinIK
from franka_rsi.core.frames import (
    DEFAULT_TCP_OFFSET,
    Q_READY,
    make_T,
    pose_error,
    world_vlink_to_base_tcp,
)
from franka_rsi.core.robot_env import RobotEnv
from franka_rsi.core.types import MotionResult, RobotState

REPO_ROOT = Path(__file__).resolve().parents[2]
ULTRA_ROOT = REPO_ROOT / "third_party" / "ultra-lavira-code"
DEFAULT_CELL_PATH = ULTRA_ROOT / "config" / "franka_cell.example.json"

MIN_GRIPPER_FORCE_N = 1.0
MAX_GRIPPER_FORCE_N = 70.0


def _ensure_ultra_on_path() -> None:
    s = str(ULTRA_ROOT)
    if s not in sys.path:
        sys.path.insert(0, s)


def validate_real_cell_config(cell_path: str | Path, cell: dict[str, Any]) -> None:
    """Reject template/example or malformed workstation cell configs before real-robot deployment."""
    p = Path(cell_path).resolve()
    if p == DEFAULT_CELL_PATH.resolve() or "example" in p.name.lower():
        raise ValueError(
            f"Refusing real-robot deployment with template/example cell config: {p}. "
            "Provide a validated workstation cell JSON via --cell."
        )
    if not p.is_file():
        raise FileNotFoundError(f"Real-robot cell config does not exist: {p}")

    if not isinstance(cell, dict) or any(
        not isinstance(cell.get(k, {}), dict) for k in ("robot", "safety", "stream", "gripper", "cameras")
    ):
        raise ValueError("Invalid workstation configuration")
    robot_cfg = cell.get("robot") or {}
    ip = robot_cfg.get("ip")
    if not isinstance(ip, str):
        raise ValueError("Invalid Franka FCI IP")
    try:
        addr = ipaddress.IPv4Address(ip)
        if addr.is_loopback or addr.is_unspecified or addr.is_multicast or addr.is_reserved or ip.startswith("0."):
            raise ValueError
    except ValueError as exc:
        raise ValueError(f"Invalid or placeholder Franka FCI IP in cell config ({p}): {ip!r}") from exc

    def number(cfg, key):
        value = cfg.get(key)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Missing or invalid {key}")
        return float(value)

    tcp_off = number(cell, "tcp_offset")
    number(cell, "table_z_in_base")
    if abs(tcp_off - DEFAULT_TCP_OFFSET) > 0.002:
        raise ValueError(
            f"Cell tcp_offset ({tcp_off:.4f} m) diverges from pin_ik URDF tcp_offset "
            f"({DEFAULT_TCP_OFFSET:.4f} m) by > 2 mm. Align URDF and cell config first."
        )

    sc = cell.get("safety") or {}
    for key in ("min_tip_clear", "min_tcp_clear", "body_table_clear"):
        if number(sc, key) <= 0:
            raise ValueError(f"Invalid safety clearance {key}")
    if sc.get("use_tip_slack") is not False or sc["min_tcp_clear"] < 0.028:
        raise ValueError("Explicit strict TCP and fingertip safety settings required")
    for key in ("box_lo_world", "box_hi_world"):
        if not isinstance(sc.get(key), list) or any(type(v) not in (int, float) for v in sc[key]):
            raise ValueError("Invalid safety workspace")
    bounds = np.asarray([sc.get("box_lo_world"), sc.get("box_hi_world")], float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("Invalid safety workspace")
    stream = cell.get("stream") or {}
    for key in ("duration_ms", "n_stages"):
        if key in stream and type(stream[key]) is not int:
            raise ValueError(f"Expected integer {key}")
    if type(stream.get("adapt_period", True)) is not bool or stream.get("legacy", False) is not False:
        raise ValueError("Invalid stream flags")
    if stream.get("control") not in ("velocity", "position"):
        raise ValueError("Explicit non-legacy stream control required")
    for cfg, keys in (
        (stream, ("vmax", "kp", "duration_ms", "smooth_tau", "ramp_k", "n_stages", "dynamics")),
        (sc, ("max_dq_tick_deg", "vel_brake_band", "vel_brake_gain", "vel_horizon_s")),
        (robot_cfg, ("dynamics_factor", "dynamics_factor_max")),
        (cell.get("gripper") or {}, ("speed", "force")),
        (cell, ("fingertip_past_tcp", "time_scale", "max_body_grasp")),
    ):
        for key in keys:
            if key in cfg and number(cfg, key) <= 0:
                raise ValueError(f"Invalid {key}")
    for key in ("lookahead_s", "vff_tau"):
        if key in stream and number(stream, key) < 0:
            raise ValueError(f"Invalid {key}")
    if not 0 < robot_cfg.get("dynamics_factor", 0.3) <= robot_cfg.get("dynamics_factor_max", 0.8) <= 1:
        raise ValueError("Invalid dynamics limits")
    if not 1 <= cell.get("gripper", {}).get("force", 25) <= 70:
        raise ValueError("Invalid gripper force")
    for key, minimum in (("vel_brake_band", 0.01), ("vel_brake_gain", 0.5), ("vel_horizon_s", 0.02)):
        if sc.get(key, minimum) < minimum:
            raise ValueError(f"Upstream would clamp {key}")
    _ensure_ultra_on_path()
    from ultra_lavira.franka import robot_spec as RS
    from franka_rsi.adapters.realsense_camera import load_extrinsic_matrix

    cameras = cell.get("cameras") or {}
    for name in ("cam_head", "cam_right_wrist"):
        if name != "cam_head" and name not in cameras:
            continue
        cam = cameras.get(name) or {}
        if not isinstance(cam, dict) or not isinstance(cam.get("serial"), str):
            raise ValueError(f"Invalid {name} camera serial")
        serial = cam["serial"]
        if not serial.isalnum() or serial.lower() in ("none", "example", "todo", "unknown"):
            raise ValueError(f"Invalid {name} camera serial")
        key = "extrinsic_path" if name == "cam_head" else "handeye_path"
        if not isinstance(cam.get(key), str) or not cam[key]:
            raise ValueError(f"Invalid {name} calibration path")
        path = Path(RS.resolve(cam[key])).resolve()
        if not path.is_file() or any(t in path.name.lower() for t in ("example", "template")):
            raise ValueError(f"Missing/template calibration for {name}")
        if name == "cam_head":
            mat, _, template = load_extrinsic_matrix(path)
            if template or not np.isfinite(RS.T_base_cam(cell)).all() or np.allclose(mat, np.eye(4)):
                raise ValueError("Invalid or template head extrinsic")
        elif not np.isfinite(RS.wrist_T_vlink6_cam_cv(cell)).all():
            raise ValueError("Invalid wrist extrinsic")


def _make_hand(ip, config):
    from ultra_lavira.franka.hw import FrankaHand

    return FrankaHand(ip, speed=config.get("speed", 0.1), force=config.get("force", 25.0), eps_outer=0.08)


class _StreamArm:
    """Observe the upstream loop's hardware writes. take_action must never drive the hand."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.driver = adapter._arm_hw

    def __getattr__(self, name):
        return getattr(self.driver, name)

    def estop(self):
        # FrankyArm.stop takes the send lock and swallows SDK errors.
        self.adapter._interrupt_device("arm", self.driver.robot)

    def send_gripper(self, width):
        # TabletopRealEnv emits a default width even for arm-only actions.
        # The synchronous FrankaHand path owns all hand commands.
        pass

    def send_q(self, q):
        self.adapter._stream_send(q)

    def send_qv(self, q, v_ff, **kwargs):
        self.adapter._stream_send(q, v_ff, **kwargs)


class UltraLaViRAEnvAdapter(RobotEnv):
    """Unified `RobotEnv` backed by `ultra-lavira-code` (`shadow=True` offline or `real=True` FCI)."""

    def __init__(
        self,
        cell_path: str | Path = DEFAULT_CELL_PATH,
        *,
        shadow: bool = True,
        no_robot: bool = True,
        ik_solver: PinIKSolver | None = None,
        q_init: np.ndarray = Q_READY,
        time_scale: float = 4.5,
        joint_tol_rad: float = 0.03,
        pos_tol_m: float = 0.015,
        rot_tol_rad: float = 0.10,
        settle_timeout_s: float = 0.25,
        scene_table_height_m: float | None = None,
        expected_cell: dict | None = None,
        expected_width_m: float | None = None,
        max_init_joint_diff_rad: float = 0.15,
    ):
        _ensure_ultra_on_path()
        from ultra_lavira.core import env_base, ra
        from ultra_lavira.core.env_base import FakeArm, FakeGripper
        from ultra_lavira.franka import env as FE, robot_spec as RS, runtime as RT

        if type(shadow) is not bool or type(no_robot) is not bool:
            raise ValueError("Explicit boolean mode flags required")
        self.shadow = bool(shadow)
        self.no_robot = bool(no_robot)
        self.is_real = (not self.shadow) and (not self.no_robot)
        self.cell_path = Path(cell_path)
        self.cell = RS.load_cell(str(self.cell_path))

        if expected_cell is not None and self.cell != expected_cell:
            raise ValueError("Workstation changed since preflight")
        if self.is_real:
            validate_real_cell_config(self.cell_path, self.cell)

        self.spec = RS.spec_from_cell(self.cell)
        self.table_z_in_base = float(self.cell.get("table_z_in_base", 0.0))
        self.tcp_offset = float(self.spec.tcp_offset)
        if self.is_real:
            if not math.isfinite(self.tcp_offset) or self.tcp_offset != float(self.cell["tcp_offset"]):
                raise ValueError("Constructed RobotSpec tcp_offset differs from validated cell")
            if expected_width_m is not None and (
                type(expected_width_m) not in (int, float) or not 0 <= expected_width_m <= 0.08
            ):
                raise ValueError("Invalid expected gripper width")
            if scene_table_height_m is not None and (
                type(scene_table_height_m) not in (int, float)
                or not math.isclose(self.table_z_in_base, scene_table_height_m, abs_tol=1e-6, rel_tol=0)
            ):
                raise ValueError("Scene and workstation table heights differ")
            for limit in (
                time_scale,
                joint_tol_rad,
                pos_tol_m,
                rot_tol_rad,
                settle_timeout_s,
                max_init_joint_diff_rad,
            ):
                if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
                    raise ValueError("Invalid motion limit")
        self.joint_tol_rad = float(joint_tol_rad)
        self.pos_tol_m = float(pos_tol_m)
        self.rot_tol_rad = float(rot_tol_rad)
        self.settle_timeout_s = float(settle_timeout_s)

        FE.install(self.spec, ik="dls", cell=self.cell)
        self.safety_cfg = RT.safety_cfg(self.cell)

        if self.is_real and (
            np.shape(q_init) != (7,)
            or any(
                isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                for v in q_init
            )
        ):
            raise ValueError("Invalid initial joint types")
        q0 = np.asarray(q_init, dtype=float).reshape(7)
        if not np.isfinite(q0).all():
            raise ValueError("Invalid initial joint state")
        if self.is_real:
            from ultra_lavira.franka.hw import FrankyArm

            rc = self.cell["robot"]
            self._arm_hw = FrankyArm(
                rc["ip"],
                control=False,
                dynamics=rc.get("dynamics_factor", 0.3),
                dynamics_max=rc.get("dynamics_factor_max", 0.8),
            )
            g = self.cell.get("gripper") or {}
            self._grip_hw = _make_hand(rc["ip"], g)
            # Preflight: ensure live robot state matches expected scene initial joints
            q_live = self._fresh_q()
            initial_width = self._grip_hw.width()
            if (
                getattr(self._arm_hw, "error", None) is not None
                or not 0 <= initial_width <= 0.08
                or (expected_width_m is not None and not abs(initial_width - expected_width_m) <= 0.006)
            ):
                raise RuntimeError("Invalid initial hardware feedback")
            diff = float(np.max(np.abs(q_live - q0)))
            if diff > float(max_init_joint_diff_rad):
                raise RuntimeError(
                    f"Real robot initial joints diverge from SceneGraph by {diff:.3f} rad "
                    f"(limit {max_init_joint_diff_rad:.3f} rad); aborting before control start."
                )
            arms = {"left": FakeArm(Q_READY), "right": _StreamArm(self)}
            grippers = {}
        else:
            self._arm_hw = FakeArm(q0)
            self._grip_hw = FakeGripper("right", held_width=None)
            arms = {"left": FakeArm(Q_READY), "right": self._arm_hw}
            grippers = {"left": FakeGripper("left"), "right": self._grip_hw}

        # Velocity streaming uses the upstream measured-state CBF floor guard.
        env_args = SimpleNamespace(
            real=self.is_real,
            time_scale=float(time_scale),
            instruction="franka_gpt",
            locked=("left",),
        )
        self._env = RT.make_env(env_args, self.cell, self.spec, arms, {}, grippers)

        self.safety = self._env.safety

        # Bind PinIKSolver with SafetyLayer collision guard and mount on ra._IK for compatibility
        self.ik = (
            ik_solver
            if ik_solver is not None
            else PinIKSolver(
                joint_margin_rad=float(self.safety.cfg.joint_margin),
                collision_fn=self._safety_collides,
            )
        )
        ra._IK = UltraLaViRAPinIK(
            self.ik,
            table_z_in_base=self.table_z_in_base,
            tcp_offset=self.tcp_offset,
            safety_layer=self.safety,
        )
        self._env_base = env_base
        self._chain = self._env.chain
        self._lock = threading.RLock()
        self._estop_latched = False
        self.cmd_stream: list[dict[str, Any]] = []
        self.telemetry: dict[str, list[dict[str, Any]]] = {
            "joint_states": [],
            "tcp_poses": [],
            "gripper_states": [],
            "external_torques": [],
            "action_log": [],
            "gripper_events": [],
        }
        self._grip_width_m = initial_width if self.is_real else 0.08
        self._grip_force_n = 30.0
        self._t0 = time.monotonic()
        self._prev_q: np.ndarray | None = None
        self._prev_q_t: float | None = None

        self.driver_fault = None
        self._endpoint_sent = False
        self._converged = False
        self._pending = []
        self._shutdown_done = threading.Event()
        self._hw_io_lock = threading.Lock() if self.is_real else threading.RLock()
        self._session_lock = threading.Lock()
        self._session_revoked = False
        self._inflight = None
        self.shutdown_confirmed = False
        self.shutdown_faults: list[str] = []
        self._target = None
        if self.is_real:
            from ultra_lavira.franka.real_env import FrankaRealEnv

            env = self._env
            writer = "send_qv" if self.cell["stream"]["control"] == "velocity" else "send_q"
            if (
                not isinstance(env, FrankaRealEnv)
                or env.control != self.cell["stream"]["control"]
                or not callable(getattr(env, "take_action", None))
                or not callable(getattr(self._arm_hw, writer, None))
                or env._thr is not None
            ):
                raise RuntimeError("Unsupported Franka control loop")
            stream = self.cell["stream"]
            if (
                env.duration_ms != stream.get("duration_ms", 120)
                or env.n_stages != stream.get("n_stages", 3)
                or not math.isfinite(env.dt_action)
                or env.dt_action <= 0
                or env.safety.cfg.min_tcp_clear < self.cell["safety"]["min_tcp_clear"]
            ):
                raise RuntimeError("Effective control configuration differs from preflight")
            # Keep the same read-only connection. Never implicitly recover a faulted robot.
            arm = self._arm_hw
            if arm.robot.has_errors is not False or self.safety.margin_violations("right", q_live):
                raise RuntimeError("Unsafe initial controller state")
            arm.set_dynamics(rc.get("dynamics_factor", 0.3))
            arm._apply_collision_behavior()
            arm.control = True
            self._tick = env.step_tick
            env.step_tick = self._observed_tick
            try:
                env.start()
                if not env._thr.is_alive() or self.estop_latched:
                    raise RuntimeError("Franka control thread unavailable")
            except BaseException:
                try:
                    self.stop()
                finally:
                    env.close()
                raise

    def _fresh_q(self):
        arm = self._arm_hw
        if self.is_real:
            before = getattr(arm, "_last_q_t", None)
            q = arm.read_q(max_age=0.0)
            if before is not None and not arm._last_q_t > before:
                raise RuntimeError("Stale joint feedback")
        else:
            q = arm.read_q()
        q = np.asarray(q, float).reshape(7).copy()
        if not np.isfinite(q).all():
            raise RuntimeError("Nonfinite joint feedback")
        return q

    def _observed_tick(self, t):
        # Serialize submission with the entire tick, including the upstream unlocked send.
        try:
            with self._lock:
                if not self._session_revoked and not self.estop_latched:
                    self._tick(t)
            if not self._session_revoked and (self._env.stopped or self.driver_fault or self.safety.n_reject):
                self.stop()
        except Exception as exc:
            if not self._session_revoked:
                self.driver_fault = str(exc)
                self.stop()

    @contextmanager
    def _send_permit(self, device, **command):
        # Lock order: tick/state lock -> I/O. Stop never takes the tick lock.
        with self._hw_io_lock:
            with self._session_lock:
                if self._session_revoked or self.estop_latched:
                    raise RuntimeError("estop")
                self._inflight = dict(t=time.monotonic() - self._t0, device=device, **command)
            try:
                yield self._inflight["t"]
            finally:
                with self._session_lock:
                    self._inflight = None

    def _stream_send(self, q, v_ff=None, **kwargs):
        if threading.current_thread() is not self._env._thr or self.estop_latched:
            raise RuntimeError("Invalid command writer")
        if self.safety.n_reject or self._target is None:
            return
        arm = self._arm_hw
        if not np.isfinite(q).all() or (v_ff is not None and not np.isfinite(v_ff).all()):
            raise RuntimeError("Nonfinite control command")
        start, goal = self._target
        residual = np.max(np.abs(q - goal))
        if v_ff is None and 0 < residual < 1e-4:
            # Reserve the driver's duplicate-suppression interval for the exact goal.
            return
        if v_ff is not None and time.time() >= self._env.t_goal and residual < 1e-4:
            # The velocity cascade is asymptotic. Recheck the exact endpoint
            # against the last safe reference before using it for feedback control.
            safe, why = self._env._filter(dict(self._env.q_safe, right=goal))
            if why or not np.array_equal(safe["right"], goal):
                raise RuntimeError("Unsafe velocity endpoint")
            q = goal
            v_ff = np.zeros_like(v_ff)
        with self._send_permit("arm", q_cmd=np.asarray(q).tolist()) as t:
            velocity = None
            if v_ff is None:
                before = getattr(arm, "_last_send", (0.0, None))[0]
                result = arm.send_q(q)
                stamp, sent = getattr(arm, "_last_send", (0.0, None))
                accepted = stamp > before and np.array_equal(sent, q)
            else:
                before = getattr(arm, "_last_v", 0.0)
                result = arm.send_qv(q, v_ff, **kwargs)
                # _last_v also advances on the idle (no robot.move) path.
                accepted = getattr(arm, "_last_v", 0.0) > before and getattr(arm, "_vel_active", False)
                if accepted:
                    velocity = np.asarray(arm.v_last, float).reshape(7).tolist()
            if getattr(arm, "error", None) is not None or result is False:
                raise RuntimeError("driver_error")
            if accepted:
                self._pending.append(self._joint_row(q, t, velocity))
        if (not self._pending and not self._endpoint_sent) or self.estop_latched:
            return
        if accepted and np.array_equal(q, goal):
            self._endpoint_sent = True
        # A fresh read after a throttled tick may confirm a previous send.
        error = np.linalg.norm(goal - self._fresh_q())
        distance = np.linalg.norm(goal - start)
        if error <= 0.5 * distance:
            if self._pending:
                self.cmd_stream.extend(self._pending)
                self._pending.clear()
                self.record_telemetry_snapshot("move_tick")
        self._converged = self._endpoint_sent and error <= min(self.joint_tol_rad, 0.1 * distance)

    def _joint_row(self, q, t, velocity=None):
        return dict(
            t=t,
            event="joint",
            q_cmd=np.asarray(q).tolist(),
            velocity=velocity,
            gripper_width_m=self._grip_width_m,
            gripper_force_n=self._grip_force_n,
        )

    def _submit_real(self, q, start):
        env = self._env
        with self._lock:
            if self._session_revoked or self.estop_latched or not env._thr.is_alive():
                return False, "estop", []
            target = (start, q)
            self._endpoint_sent = self._converged = False
            self._target = target
            self._pending.clear()
            env.take_action({"right_arm_joint_state": q.copy()}, block=False)
            if not np.array_equal(env.q_goal["right"], q):
                return False, "driver_dropped", []
        smoothing = 3 * env.smooth_tau if env.control == "velocity" else 0
        deadline = time.monotonic() + env.dt_action + smoothing + self.settle_timeout_s
        while time.monotonic() < deadline:
            if self.driver_fault or not env._thr.is_alive() or self.estop_latched:
                return False, "driver_error", []
            if self._converged and time.time() >= env.t_goal:
                if self._target is not target:
                    return False, "target_superseded", []
                return True, "ok", []
            time.sleep(0.002)
        return False, "tracking_error" if self._endpoint_sent else "driver_dropped", []

    @property
    def estop_latched(self) -> bool:
        return self._estop_latched or bool(self._env.stopped) or bool(self._env.hard_stopped)

    def clear_estop(self) -> None:
        """Explicit recovery hook to clear a latched software E-STOP (only for non-hard-stopped states)."""
        if self.is_real:
            return  # A revoked hardware session is terminal.
        with self._lock:
            self._shutdown_done.clear()
            self._session_revoked = False
            self._estop_latched = False
            if hasattr(self._env, "stopped") and not getattr(self._env, "hard_stopped", False):
                self._env.stopped = False

    def _safety_collides(self, q: np.ndarray) -> bool:
        with self._lock:
            if self.safety.table_clearance_margin("right", q) < 0.0:
                return True
            _, why = self.safety.filter({"right": q}, {"right": q})
            return bool(why)

    def _read_ext_feedback(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        robot = getattr(self._arm_hw, "robot", None)
        if robot is None:
            return None, None
        try:
            st = robot.state
            tau = np.asarray(st.tau_ext_hat_filtered, dtype=float)
            wrench = np.asarray(st.O_F_ext_hat_K, dtype=float)
            return tau, wrench
        except Exception:  # noqa: BLE001
            return None, None

    def get_state(self) -> RobotState:
        now = time.monotonic() - self._t0
        q = self._fresh_q()
        if self._prev_q is not None and self._prev_q_t is not None and (now - self._prev_q_t) > 1e-4:
            dq = (q - self._prev_q) / (now - self._prev_q_t)
        else:
            dq = np.zeros(7, dtype=float)
        self._prev_q = q.copy()
        self._prev_q_t = now

        T_world_vlink = self._chain.fk("right", q)
        T_base_tcp = world_vlink_to_base_tcp(
            T_world_vlink,
            table_z_in_base=self.table_z_in_base,
            tcp_offset=self.tcp_offset,
        )
        hand = self._grip_hw
        w = hand.width() if hasattr(hand, "g") else hand.read_width()
        width_m = float(self._grip_width_m if w is None else w)
        if not 0 <= width_m <= 0.08:
            raise RuntimeError("Invalid gripper feedback")
        tau_ext, wrench_ext = self._read_ext_feedback()
        return RobotState(
            timestamp=now,
            q=q,
            dq=dq,
            tcp_pose_base=T_base_tcp,
            gripper_width_m=width_m,
            gripper_is_grasped=(
                hand.is_grasped() if hasattr(hand, "g") else (self._grip_width_m < 0.015 and width_m > 0.004)
            ),
            tau_ext=tau_ext,
            wrench_ext=wrench_ext,
        )

    def record_telemetry_snapshot(self, tag: str) -> None:
        """Append a continuous telemetry sample (joint, TCP, gripper, torque, tag)."""
        with self._lock:
            self._record_state(tag, self.get_state())

    def _record_state(self, tag, st):
        t = st.timestamp
        self.telemetry["joint_states"].append({"t": t, "q": [round(float(v), 6) for v in st.q]})
        from franka_rsi.core.frames import T_to_pose_wxyz

        self.telemetry["tcp_poses"].append(
            {"t": t, "pose_wxyz": [round(float(v), 6) for v in T_to_pose_wxyz(st.tcp_pose_base)]}
        )
        self.telemetry["gripper_states"].append(
            {"t": t, "width_m": round(st.gripper_width_m, 5), "is_grasped": bool(st.gripper_is_grasped)}
        )
        tau = np.full(7, np.nan) if st.tau_ext is None else st.tau_ext
        self.telemetry["external_torques"].append(
            {
                "t": t,
                "tau_ext": [None if not np.isfinite(float(v)) else round(float(v), 4) for v in tau],
                "valid": st.tau_ext is not None,
            }
        )
        self.telemetry["action_log"].append({"t": t, "tag": tag})

    def get_rgbd(self, cam: str = "cam_head") -> dict[str, Any] | None:
        return None

    def _send_safe_q(self, q_want: np.ndarray) -> tuple[bool, str, list[str]]:
        """Filter `q_want` through `SafetyLayer`, transmit to driver, and verify acceptance.

        Returns `(accepted, reason, safety_reasons)`:
          - Never appends dropped/rejected/errored commands into `cmd_stream`.
        """
        if self.estop_latched:
            return False, "estop", ["estop_latched"]
        drv_err = getattr(self._arm_hw, "error", None)
        if drv_err is not None:
            return False, "driver_error", [f"driver_error:{drv_err}"]

        q_last = self._fresh_q()
        with self._lock:
            safe, why = self.safety.filter({"right": q_want}, {"right": q_last})
        if why:
            return False, "safety_reject", list(why)
        q_safe = np.asarray(safe["right"], dtype=float).reshape(7)
        if self.is_real:
            if not np.allclose(q_safe, q_want, atol=1e-10, rtol=0):
                return False, "safety_reject", ["clipped_target"]
            return self._submit_real(q_safe, q_last)

        arm = self._arm_hw
        feedback_time = getattr(arm, "_last_q_t", None)
        before = getattr(arm, "_last_send", (0.0, None))[0]
        t = time.monotonic() - self._t0
        with self._send_permit("arm", q_cmd=q_safe.tolist()):
            sent = arm.send_q(q_safe)
        if self.estop_latched:
            return False, "estop", []
        if getattr(arm, "error", None) is not None:
            return False, "driver_error", []
        if sent is False:
            return False, "driver_dropped", []
        if hasattr(arm, "_last_send"):
            stamp, target = arm._last_send
            if not stamp > before or not np.array_equal(target, q_safe):
                return False, "driver_dropped", []
        feedback = self._fresh_q()
        if (feedback_time is not None and not arm._last_q_t > feedback_time) or np.linalg.norm(
            feedback - q_safe
        ) > 0.5 * np.linalg.norm(q_last - q_safe):
            return False, "tracking_error", []
        self.cmd_stream.append(self._joint_row(q_safe, t))
        self.record_telemetry_snapshot("move_tick")
        return True, "ok", []

    def check_ik(
        self,
        T_base_tcp: np.ndarray,
        q_seed: np.ndarray | None = None,
        check_collision: bool = True,
    ) -> np.ndarray | None:
        seed = self.get_state().q if q_seed is None else np.asarray(q_seed, dtype=float).reshape(7)
        return self.ik.solve(
            T_base_tcp,
            q_seed=seed,
            check_collision=check_collision,
            collision_fn=self._safety_collides if check_collision else None,
            allow_branch_jump=True,
        )

    def move_joints(self, q_target: np.ndarray, speed_scale: float = 0.5) -> MotionResult:
        if self.estop_latched:
            return MotionResult(ok=False, reason="estop")
        if self.is_real and not self._env._thr.is_alive():
            self.stop()
            return MotionResult(ok=False, reason="driver_error")
        q_goal = np.asarray(q_target, dtype=float).reshape(7)
        if not np.all(np.isfinite(q_goal)):
            return MotionResult(ok=False, reason="invalid_target")
        if self._safety_collides(q_goal):
            return MotionResult(ok=False, reason="safety_reject", safety_rejects=1)

        if getattr(self._arm_hw, "error", None) is not None:
            self.driver_fault = "driver_error"
            if self.is_real:
                self.stop()
            return MotionResult(ok=False, reason="driver_error")
        q_start = self.get_state().q
        max_dq = float(np.max(np.abs(q_goal - q_start)))
        if max_dq <= 1e-10:
            return MotionResult(ok=True, reason="already_at_target", steps=0)
        step_dq = min(
            float(self.safety.cfg.max_dq_tick) * 0.9,
            0.04 * float(np.clip(speed_scale, 0.1, 2.0)),
        )
        n_steps = max(1, int(np.ceil(max_dq / max(step_dq, 1e-4))))

        accepted_steps = 0
        for i in range(1, n_steps + 1):
            # P0-03: Check E-STOP on EVERY single interpolation tick
            if self.estop_latched:
                return MotionResult(ok=False, reason="estop", steps=accepted_steps)
            f = i / n_steps
            q_i = q_start * (1.0 - f) + q_goal * f
            try:
                ok, reason, _why = self._send_safe_q(q_i)
            except Exception as exc:
                self.driver_fault = str(exc)
                ok, reason = False, "driver_error"
            if not ok:
                if reason != "safety_reject":
                    self.driver_fault = reason
                if self.is_real:
                    self.stop()
                return MotionResult(
                    final_tcp_err_m=pose_error(self._chain.fk("right", q_goal), self._chain.fk("right", q_start))[
                        0
                    ],
                    ok=False,
                    reason=reason,
                    steps=accepted_steps,
                    safety_rejects=1 if reason == "safety_reject" else 0,
                )
            accepted_steps += 1

        # P0-02: Verify real/feedback convergence against tolerances (never report ok=True if arm did not move)
        T_goal = world_vlink_to_base_tcp(
            self._chain.fk("right", q_goal),
            table_z_in_base=self.table_z_in_base,
            tcp_offset=self.tcp_offset,
        )
        deadline = time.monotonic() + (self.settle_timeout_s if self.is_real else 0.02)
        dp, dr, dq_err = 1e9, 1e9, 1e9
        while True:
            if self.estop_latched:
                return MotionResult(ok=False, reason="estop", steps=accepted_steps)
            if self.is_real and (
                self.driver_fault
                or not self._env._thr.is_alive()
                or getattr(self._arm_hw, "error", None) is not None
            ):
                self.stop()
                return MotionResult(ok=False, reason="driver_error", steps=accepted_steps)
            st = self.get_state()
            dq_err = float(np.max(np.abs(st.q - q_goal)))
            dp, dr = pose_error(T_goal, st.tcp_pose_base)
            if dq_err <= self.joint_tol_rad and dp <= self.pos_tol_m and dr <= self.rot_tol_rad:
                return MotionResult(
                    ok=True,
                    reason="ok",
                    final_tcp_err_m=dp,
                    final_rot_err_rad=dr,
                    steps=accepted_steps,
                )
            if time.monotonic() >= deadline:
                break
            time.sleep(0.005)

        self.driver_fault = "tracking_error"
        if self.is_real:
            self.stop()
        return MotionResult(
            ok=False,
            reason="tracking_error",
            final_tcp_err_m=dp,
            final_rot_err_rad=dr,
            steps=accepted_steps,
        )

    def move_tcp(
        self,
        T_base_tcp: np.ndarray,
        mode: str = "line",
        speed_scale: float = 0.5,
    ) -> MotionResult:
        if self.estop_latched:
            return MotionResult(ok=False, reason="estop")
        T_goal = np.asarray(T_base_tcp, dtype=float).reshape(4, 4)
        st0 = self.get_state()

        if mode == "joint":
            q_goal = self.check_ik(T_goal, q_seed=st0.q, check_collision=True)
            if q_goal is None:
                return MotionResult(ok=False, reason="ik_fail")
            return self.move_joints(q_goal, speed_scale=speed_scale)

        T_start = st0.tcp_pose_base
        dp_total, dr_total = pose_error(T_goal, T_start)
        step_p = 0.015 * float(np.clip(speed_scale, 0.2, 2.0))
        step_r = np.radians(5.0) * float(np.clip(speed_scale, 0.2, 2.0))
        n_wp = max(1, int(np.ceil(dp_total / step_p)), int(np.ceil(dr_total / step_r)))
        slerp = Slerp([0.0, 1.0], Ro.from_matrix([T_start[:3, :3], T_goal[:3, :3]]))

        q_seed = st0.q.copy()
        waypoints: list[np.ndarray] = []
        for i in range(1, n_wp + 1):
            if self.estop_latched:
                return MotionResult(ok=False, reason="estop", steps=0)
            f = i / n_wp
            T_i = make_T(slerp(f).as_matrix(), T_start[:3, 3] * (1.0 - f) + T_goal[:3, 3] * f)
            q_i = self.ik.solve(
                T_i,
                q_seed=q_seed,
                check_collision=True,
                collision_fn=self._safety_collides,
                allow_branch_jump=False,
            )
            if q_i is None:
                return MotionResult(ok=False, reason="ik_fail", steps=i - 1)
            waypoints.append(q_i)
            q_seed = q_i

        total_steps = 0
        for q_wp in waypoints:
            if self.estop_latched:
                return MotionResult(ok=False, reason="estop", steps=total_steps)
            res = self.move_joints(q_wp, speed_scale=speed_scale)
            total_steps += res.steps
            if not res.ok:
                return res

        dp, dr = pose_error(T_goal, self.get_state().tcp_pose_base)
        ok = dp <= self.pos_tol_m and dr <= self.rot_tol_rad
        return MotionResult(
            ok=ok,
            reason="ok" if ok else "tracking_error",
            final_tcp_err_m=dp,
            final_rot_err_rad=dr,
            steps=total_steps,
        )

    def set_gripper(self, width_m: float, force_n: float = 30.0) -> bool:
        """P0-04: Enforce explicit force contract `[1.0, 70.0] N` and log gripper command event."""
        if self.estop_latched:
            return False
        if self.is_real and (not self._env._thr.is_alive() or getattr(self._arm_hw, "error", None) is not None):
            self.stop()
            return False
        if not (math.isfinite(float(width_m)) and math.isfinite(float(force_n))):
            return False
        if float(force_n) < MIN_GRIPPER_FORCE_N or float(force_n) > MAX_GRIPPER_FORCE_N:
            return False

        if not 0 <= width_m <= 0.08:
            return False
        w = float(width_m)
        f_req = float(force_n)
        hand = self._grip_hw
        # The minimum force is the position-only convention for unloaded push preparation.
        closing = w < 0.015 and f_req > MIN_GRIPPER_FORCE_N
        try:
            with self._send_permit("gripper", requested_width_m=w, requested_force_n=f_req) as t:
                if hasattr(hand, "g"):
                    hand._last_target = None
                    hand.force = f_req
                    if not (hand.grasp(w) if closing else hand.move(w)):
                        raise RuntimeError("gripper_command_failed")
                    measured = hand.width()  # bypass read_width's stale cache fallback
                    if not 0 <= measured <= 0.08 or hand.is_grasped() != closing:
                        raise RuntimeError("gripper_feedback_failed")
                    if (closing and not 0.00035 < measured < 0.08) or (not closing and abs(measured - w) > 0.006):
                        raise RuntimeError("gripper_width_error")
                    hand._last_target = "close" if closing else w
                elif not self.is_real and hand.send(w) is not False:
                    measured = float(hand.width)
                else:
                    raise RuntimeError("unsupported_gripper")
        except Exception as exc:
            self.driver_fault = str(exc)
            if self.is_real:
                self.stop()
            return False
        if self.estop_latched:
            return False
        with self._lock:
            self._grip_width_m, self._grip_force_n = w, f_req
            row = self._joint_row(self._fresh_q(), t)
            row["event"] = "gripper"
            # A blocking hand operation may span many control ticks.
            for tick in self.cmd_stream + self._pending:
                if tick["t"] >= t:
                    tick.update(gripper_width_m=w, gripper_force_n=f_req)
            self.cmd_stream.append(row)
            self.cmd_stream.sort(key=lambda item: item["t"])
            self.telemetry["gripper_events"].append(
                dict(
                    t=t,
                    requested_width_m=w,
                    requested_force_n=f_req,
                    accepted_force_n=f_req if closing and hasattr(hand, "g") else None,
                    measured_force_n=None,
                    measured_width_m=measured,
                )
            )
        self.record_telemetry_snapshot("gripper_cmd")
        return True

    def _interrupt_device(self, name, device):
        # Independent of both the adapter permit and FrankyArm._robot_lock.
        try:
            if device.stop() is False:
                raise RuntimeError("stop rejected")
        except Exception as exc:
            self.shutdown_faults.append(f"{name}_stop_failed")
            self.telemetry["action_log"].append(
                dict(t=time.monotonic() - self._t0, tag=f"{name}_stop_failed", error=str(exc))
            )

    def stop(self) -> None:
        # Concurrent callers must all observe the drain. A control thread must
        # never block on a caller that is joining it.
        writer = threading.current_thread() is self._env._thr
        with self._session_lock:
            first = not self._session_revoked or not self._estop_latched
            self._session_revoked = self._estop_latched = True
            pending = self._inflight
        if not first:
            if writer:
                with self._hw_io_lock:
                    return
            self._shutdown_done.wait()
            return
        try:
            if self.is_real:
                self._env._stop.set()
                if pending is not None:
                    tag = "inflight_" + pending["device"]
                    self.shutdown_faults.append(tag)
                    self.telemetry["action_log"].append(dict(pending, tag=tag))
                    if pending["device"] == "gripper":
                        self._interrupt_device("gripper", self._grip_hw.g)
                    self._interrupt_device("arm", self._arm_hw.robot)
            # A sender already past the check may still enter the SDK after
            # interruption. Drain it unconditionally, then issue final stops.
            with self._hw_io_lock:
                pass
            try:
                self._env.estop(hard=self.is_real, why="adapter_stop")
            except Exception:
                self.shutdown_faults.append("env_stop_failed")
                if self.is_real:
                    self._interrupt_device("arm", self._arm_hw.robot)
            if self.is_real:
                thread = self._env._thr
                if thread is not None and thread.is_alive():
                    self.shutdown_faults.append(
                        "control_thread_unconfirmed" if writer else "control_thread_timeout"
                    )
                self._interrupt_device("gripper", self._grip_hw.g)
            self.shutdown_confirmed = all(fault.startswith("inflight_") for fault in self.shutdown_faults)
            if not self.shutdown_confirmed:
                self.driver_fault = self.driver_fault or "shutdown_unconfirmed"
        finally:
            self._shutdown_done.set()

    def finish_stream(self) -> None:
        """Quiesce the writer before telemetry is persisted."""
        with self._session_lock:
            self._session_revoked = True
        self._env.close()
        if self._env._thr.is_alive():
            self.shutdown_faults.append("control_thread_timeout")
            raise RuntimeError("Control loop did not stop")
        with self._hw_io_lock:
            self._interrupt_device("arm", self._arm_hw.robot)
        self.shutdown_confirmed = not self.shutdown_faults
        if not self.shutdown_confirmed:
            raise RuntimeError("Hardware stop failed")

    def close(self) -> None:
        if self.is_real and (self._env._thr.is_alive() or not self._session_revoked):
            self.stop()
        self._env.close()
