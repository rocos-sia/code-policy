"""MuJoCo simulation backend implementing the unified `RobotEnv` interface.

Uses MuJoCo Menagerie's `franka_emika_panda/panda.xml` (or any auto-generated `world.xml`
from P1 Real2Sim that includes Franka Panda) in the canonical `panda_link0` base frame.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import threading
from typing import Any, Callable

# Default to headless EGL offscreen rendering on Linux if unset
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp

from franka_rsi.adapters.pin_ik_solver import PinIKSolver
from franka_rsi.core.frames import (
    DEFAULT_TCP_OFFSET,
    PANDA_Q_HI,
    PANDA_Q_LO,
    Q_READY,
    T_hand_tcp,
    make_T,
    pose_error,
)
from franka_rsi.core.robot_env import RobotEnv
from franka_rsi.core.types import MotionResult, RobotState

REPO_ROOT = Path(__file__).resolve().parents[2]
MENAGERIE_PANDA_DIR = REPO_ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda"
MENAGERIE_SCENE_XML = MENAGERIE_PANDA_DIR / "scene.xml"
MENAGERIE_PANDA_XML = MENAGERIE_PANDA_DIR / "panda.xml"

ARM_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINT_NAMES = ("finger_joint1", "finger_joint2")

_TICKS = ContextVar("physical_ticks", default=None)


@contextmanager
def measure_sim_steps():
    """Count integrations across scenes, including an episode aborted by IK."""
    counter = [0]
    token = _TICKS.set(counter)
    try:
        yield counter
    finally:
        _TICKS.reset(token)


def integrate_step(model, data):
    mujoco.mj_step(model, data)
    counter = _TICKS.get()
    if counter is not None:
        counter[0] += 1


class MuJoCoEnv(RobotEnv):
    """Deterministic MuJoCo Franka Panda environment sharing the unified `RobotEnv` contract."""

    def __init__(
        self,
        xml_path: str | Path = MENAGERIE_SCENE_XML,
        *,
        ik_solver: PinIKSolver | None = None,
        safety_layer=None,
        tcp_offset: float = DEFAULT_TCP_OFFSET,
        table_z_in_base: float = 0.0,
        min_tcp_z_clear: float = 0.028,
        joint_margin_rad: float = float(np.radians(5.0)),
        max_dq_step: float = 0.04,
        sim_substeps: int = 10,
    ):
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.tcp_offset = float(tcp_offset)
        self.table_z_in_base = float(table_z_in_base)
        self.min_tcp_z_clear = float(min_tcp_z_clear)
        self.joint_margin_rad = float(joint_margin_rad)
        self.max_dq_step = float(max_dq_step)
        self.sim_substeps = max(1, int(sim_substeps))
        self.safety_layer = safety_layer

        self.arm_qpos_ids = np.array(
            [
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                for n in ARM_JOINT_NAMES
            ],
            dtype=int,
        )
        self.arm_qvel_ids = np.array(
            [
                self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                for n in ARM_JOINT_NAMES
            ],
            dtype=int,
        )
        self.finger_qpos_ids = np.array(
            [
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                for n in FINGER_JOINT_NAMES
            ],
            dtype=int,
        )
        self.finger_qvel_ids = np.array(
            [
                self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                for n in FINGER_JOINT_NAMES
            ],
            dtype=int,
        )
        self.hand_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.link0_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link0")
        self.arm_act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}") for i in range(1, 8)],
            dtype=int,
        )
        self.grip_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8")

        # Separate scratch MjData + lock for thread-safe collision checks without perturbing live sim
        self._chk_data = mujoco.MjData(self.model)
        self._chk_lock = threading.Lock()
        self._robot_body_ids = self._collect_robot_bodies()
        self._hand_body_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in ("hand", "left_finger", "right_finger")
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) >= 0
        }
        self._static_world_body_ids = {
            b
            for b in range(self.model.nbody)
            if b not in self._robot_body_ids and int(self.model.body_jntnum[b]) == 0
        }

        self.ik = (
            ik_solver
            if ik_solver is not None
            else PinIKSolver(
                joint_margin_rad=self.joint_margin_rad,
                collision_fn=self.check_collision,
            )
        )
        self.cmd_stream: list[dict[str, Any]] = []
        self.safety_rejects = 0
        self._stopped = False
        self._estop_latched = False
        self._grip_cmd_width = 0.08
        self._grip_force_n = 0.0
        self.grip_force_scale = 1.0
        self._renderer: mujoco.Renderer | None = None
        self._renderer_hw: tuple[int, int] | None = None
        self.on_step_callback: Callable[["MuJoCoEnv"], None] | None = None
        self.reset(Q_READY, gripper_width_m=0.08, clear_estop=True)

    def _collect_robot_bodies(self) -> set[int]:
        ids = {self.link0_body_id}
        changed = True
        while changed:
            changed = False
            for b in range(self.model.nbody):
                if b not in ids and int(self.model.body_parentid[b]) in ids:
                    ids.add(b)
                    changed = True
        return ids

    @property
    def estop_latched(self) -> bool:
        return bool(self._estop_latched)

    def clear_estop(self) -> None:
        """Explicit operator recovery clearing a latched E-STOP."""
        self._estop_latched = False
        self._stopped = False

    def reset(
        self,
        q: np.ndarray = Q_READY,
        gripper_width_m: float = 0.08,
        *,
        clear_estop: bool = False,
    ) -> RobotState:
        mujoco.mj_resetData(self.model, self.data)
        q = np.asarray(q, dtype=float).reshape(7)
        half_w = float(np.clip(gripper_width_m, 0.0, 0.08)) * 0.5
        self.data.qpos[self.arm_qpos_ids] = q
        self.data.qpos[self.finger_qpos_ids] = half_w
        self.data.qvel[:] = 0.0
        self.data.ctrl[self.arm_act_ids] = q
        self.data.ctrl[self.grip_act_id] = self._width_to_ctrl(gripper_width_m)
        self._grip_cmd_width = float(np.clip(gripper_width_m, 0.0, 0.08))
        self._grip_force_n = 0.0
        # P0-06: reset() MUST NOT silently clear a latched E-STOP unless clear_estop=True is explicit
        if clear_estop:
            self._estop_latched = False
            self._stopped = False
        else:
            self._stopped = bool(self._estop_latched)
        self.cmd_stream.clear()
        self.safety_rejects = 0
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    @staticmethod
    def _width_to_ctrl(width_m: float) -> float:
        return float(np.clip(width_m, 0.0, 0.08) / 0.08 * 255.0)

    def _T_base_hand(self, data: mujoco.MjData) -> np.ndarray:
        T_w_l0 = make_T(data.xmat[self.link0_body_id].reshape(3, 3), data.xpos[self.link0_body_id])
        T_w_hand = make_T(data.xmat[self.hand_body_id].reshape(3, 3), data.xpos[self.hand_body_id])
        return np.linalg.inv(T_w_l0) @ T_w_hand

    def fk_tcp(self, q: np.ndarray) -> np.ndarray:
        """Pure kinematic MuJoCo FK returning `T_{panda_link0 <- panda_hand_tcp}` without stepping live sim."""
        with self._chk_lock:
            self._chk_data.qpos[:] = self.data.qpos
            self._chk_data.qpos[self.arm_qpos_ids] = np.asarray(q, dtype=float).reshape(7)
            mujoco.mj_kinematics(self.model, self._chk_data)
            return self._T_base_hand(self._chk_data) @ T_hand_tcp(self.tcp_offset)

    def check_collision(self, q: np.ndarray, *, check_floor: bool = True) -> bool:
        """Return True if candidate `q` violates joint margins, tabletop floor, SafetyLayer, or MuJoCo contact."""
        q = np.asarray(q, dtype=float).reshape(7)
        lo = PANDA_Q_LO + self.joint_margin_rad
        hi = PANDA_Q_HI - self.joint_margin_rad
        if not np.all(np.isfinite(q)) or np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
            return True

        if self.safety_layer is not None:
            if self.safety_layer.table_clearance_margin("right", q) < 0.0:
                return True
            _, why = self.safety_layer.filter({"right": q}, {"right": q})
            if why:
                return True

        with self._chk_lock:
            self._chk_data.qpos[:] = self.data.qpos
            self._chk_data.qpos[self.arm_qpos_ids] = q
            mujoco.mj_forward(self.model, self._chk_data)

            if check_floor:
                T_tcp = self._T_base_hand(self._chk_data) @ T_hand_tcp(self.tcp_offset)
                if float(T_tcp[2, 3]) < self.table_z_in_base + self.min_tcp_z_clear:
                    return True

            # Check robot self-collision or robot-vs-static-world/floor penetration (> 2 mm)
            for i in range(self._chk_data.ncon):
                c = self._chk_data.contact[i]
                if c.dist >= -0.002:
                    continue
                b1 = int(self.model.geom_bodyid[c.geom1])
                b2 = int(self.model.geom_bodyid[c.geom2])
                r1 = b1 in self._robot_body_ids
                r2 = b2 in self._robot_body_ids
                if r1 and r2:
                    # Ignore internal gripper finger-to-finger / finger-to-hand contacts during grasping
                    if b1 in self._hand_body_ids and b2 in self._hand_body_ids:
                        continue
                    return True
                if (r1 or r2) and (b1 in self._static_world_body_ids or b2 in self._static_world_body_ids):
                    # Penetrating worldbody (floor/table/static walls/obstacles)
                    return True
            return False

    def get_object_names(self) -> list[str]:
        """List dynamic (freejoint) scene object body names in the loaded MuJoCo model."""
        names: list[str] = []
        for b in range(1, self.model.nbody):
            if b in self._robot_body_ids or b in self._static_world_body_ids:
                continue
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b)
            if name:
                names.append(name)
        return names

    def get_object_pose(self, obj_id: str) -> np.ndarray:
        """Return 4x4 homogeneous pose of `obj_id` in `panda_link0` base frame."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, str(obj_id))
        if bid < 0:
            raise KeyError(f"Object body not found in MuJoCo model: {obj_id!r}")
        T_w_l0 = make_T(self.data.xmat[self.link0_body_id].reshape(3, 3), self.data.xpos[self.link0_body_id])
        T_w_obj = make_T(self.data.xmat[bid].reshape(3, 3), self.data.xpos[bid])
        return np.linalg.inv(T_w_l0) @ T_w_obj

    def get_object_pos(self, obj_id: str) -> np.ndarray:
        """Return 3D position `[x, y, z]` of `obj_id` in `panda_link0` base frame."""
        return self.get_object_pose(obj_id)[:3, 3].copy()

    def holds_object(self, target_id: str) -> bool:
        """Both fingers must contact the same dynamic target."""
        if target_id not in self.get_object_names():
            return False
        target = self.model.body(target_id).id
        fingers = {self.model.body(name).id for name in ("left_finger", "right_finger")}
        contacts = set()
        for c in self.data.contact:
            bodies = set(self.model.geom_bodyid[[c.geom1, c.geom2]])
            if target in bodies and c.dist <= 0:
                contacts.update(bodies & fingers)
        return contacts == fingers

    def get_state(self) -> RobotState:
        q = self.data.qpos[self.arm_qpos_ids].copy()
        dq = self.data.qvel[self.arm_qvel_ids].copy()
        T_tcp = self._T_base_hand(self.data) @ T_hand_tcp(self.tcp_offset)
        width_m = float(np.sum(self.data.qpos[self.finger_qpos_ids]))
        is_grasped = width_m > 0.002 and any(self.holds_object(oid) for oid in self.get_object_names())
        tau_ext = self.data.qfrc_constraint[self.arm_qvel_ids].copy()
        return RobotState(
            timestamp=float(self.data.time),
            q=q,
            dq=dq,
            tcp_pose_base=T_tcp,
            gripper_width_m=width_m,
            gripper_is_grasped=is_grasped,
            tau_ext=tau_ext,
            wrench_ext=None,
        )

    def get_rgbd(self, cam: str = "cam_head_sim", width: int = 640, height: int = 480) -> dict[str, Any] | None:
        """Render an offscreen RGB frame from a MuJoCo camera (falls back to default free camera)."""
        try:
            hw = (int(height), int(width))
            if self._renderer is None or self._renderer_hw != hw:
                if self._renderer is not None:
                    self._renderer.close()
                self._renderer = mujoco.Renderer(self.model, height=hw[0], width=hw[1])
                self._renderer_hw = hw
            cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, str(cam))
            if cam_id >= 0:
                self._renderer.update_scene(self.data, camera=cam_id)
            else:
                vcam = mujoco.MjvCamera()
                vcam.lookat[:] = [0.45, 0.0, 0.10]
                vcam.distance = 1.05
                vcam.azimuth = 145.0
                vcam.elevation = -28.0
                self._renderer.update_scene(self.data, camera=vcam)
            rgb = self._renderer.render()
            return {"color": rgb, "camera": cam, "width": hw[1], "height": hw[0]}
        except Exception:  # noqa: BLE001
            return None

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:  # noqa: BLE001
                pass
            self._renderer = None

    def _step_control(self, q_cmd: np.ndarray, grip_width_m: float, substeps: int | None = None) -> None:
        if self.estop_latched:
            return
        q_cmd = np.asarray(q_cmd, dtype=float).reshape(7)
        self.data.ctrl[self.arm_act_ids] = q_cmd
        self.data.ctrl[self.grip_act_id] = self._width_to_ctrl(grip_width_m)
        self._grip_cmd_width = float(np.clip(grip_width_m, 0.0, 0.08))
        self.cmd_stream.append(
            {
                "t": round(float(self.data.time), 5),
                "q_cmd": [round(float(v), 6) for v in q_cmd],
                "gripper_width_m": round(self._grip_cmd_width, 5),
            }
        )
        self.step_sim(self.sim_substeps if substeps is None else substeps)
        if not self.estop_latched and self.on_step_callback is not None:
            self.on_step_callback(self)

    def _physics_step(self) -> None:
        if self.estop_latched:
            return
        # P1-06: Scale finger closing force cleanly while enforcing hard physical stop at q_finger >= 0.0
        base_closing_f = (
            -0.18 * self._grip_force_n if self._grip_cmd_width < 0.015 and self._grip_force_n > 0.0 else 0.0
        )
        # Mirror Franka FCI's internal 1 kHz gravity & Coriolis compensation
        self.data.qfrc_applied[self.arm_qvel_ids] = self.data.qfrc_bias[self.arm_qvel_ids]
        # Ramp extra closing squeeze to zero near the q=0 mechanical stop so empty close never penetrates < 0
        for q_idx, v_idx in zip(self.finger_qpos_ids, self.finger_qvel_ids):
            qf = float(self.data.qpos[q_idx])
            if base_closing_f < 0.0 and qf > 0.0005:
                ramp = min(1.0, (qf - 0.0005) / 0.0015)
                self.data.qfrc_applied[v_idx] = base_closing_f * ramp
            else:
                self.data.qfrc_applied[v_idx] = 0.0
        integrate_step(self.model, self.data)
        # Enforce mechanical end-stops [0.0, 0.04] m per finger (preventing negative width artifacts)
        clamped = False
        for q_idx, v_idx in zip(self.finger_qpos_ids, self.finger_qvel_ids):
            if self.data.qpos[q_idx] < 0.0:
                self.data.qpos[q_idx] = 0.0
                if self.data.qvel[v_idx] < 0.0:
                    self.data.qvel[v_idx] = 0.0
                clamped = True
            elif self.data.qpos[q_idx] > 0.04:
                self.data.qpos[q_idx] = 0.04
                if self.data.qvel[v_idx] > 0.0:
                    self.data.qvel[v_idx] = 0.0
                clamped = True
        if clamped:
            mujoco.mj_forward(self.model, self.data)

    def step_sim(self, n_steps: int = 1) -> None:
        for _ in range(int(n_steps)):
            if self.estop_latched:
                return
            self._physics_step()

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
            collision_fn=self.check_collision if check_collision else None,
            allow_branch_jump=True,
        )

    def move_joints(self, q_target: np.ndarray, speed_scale: float = 0.5) -> MotionResult:
        if self._stopped:
            return MotionResult(ok=False, reason="estop")
        q_goal = np.asarray(q_target, dtype=float).reshape(7)
        if self.check_collision(q_goal):
            self.safety_rejects += 1
            return MotionResult(ok=False, reason="safety_reject", safety_rejects=1)

        q_start = self.get_state().q
        max_dq = float(np.max(np.abs(q_goal - q_start)))
        step_dq = max(0.005, self.max_dq_step * float(np.clip(speed_scale, 0.1, 2.0)))
        n_steps = max(1, int(np.ceil(max_dq / step_dq)))

        for i in range(1, n_steps + 1):
            if self._stopped:
                return MotionResult(ok=False, reason="estop", steps=i)
            f = i / n_steps
            q_i = q_start * (1.0 - f) + q_goal * f
            if self.check_collision(q_i):
                self.safety_rejects += 1
                return MotionResult(ok=False, reason="collision", steps=i, safety_rejects=1)
            self._step_control(q_i, self._grip_cmd_width)

        # Brief settle
        for _ in range(5):
            if self.estop_latched:
                return MotionResult(ok=False, reason="estop", steps=n_steps)
            self._step_control(q_goal, self._grip_cmd_width)

        if self.estop_latched:
            return MotionResult(ok=False, reason="estop", steps=n_steps)
        T_goal = self.fk_tcp(q_goal)
        dp, dr = pose_error(T_goal, self.get_state().tcp_pose_base)
        return MotionResult(ok=True, reason="ok", final_tcp_err_m=dp, final_rot_err_rad=dr, steps=n_steps)

    def move_tcp(
        self,
        T_base_tcp: np.ndarray,
        mode: str = "line",
        speed_scale: float = 0.5,
    ) -> MotionResult:
        if self._stopped:
            return MotionResult(ok=False, reason="estop")
        T_goal = np.asarray(T_base_tcp, dtype=float).reshape(4, 4)
        if float(T_goal[2, 3]) < self.table_z_in_base + self.min_tcp_z_clear:
            self.safety_rejects += 1
            return MotionResult(ok=False, reason="safety_reject", safety_rejects=1)

        st0 = self.get_state()
        if mode == "joint":
            q_goal = self.check_ik(T_goal, q_seed=st0.q, check_collision=True)
            if q_goal is None:
                return MotionResult(ok=False, reason="ik_fail")
            return self.move_joints(q_goal, speed_scale=speed_scale)

        T_start = st0.tcp_pose_base
        dp_total, dr_total = pose_error(T_goal, T_start)
        step_p = 0.02 * float(np.clip(speed_scale, 0.2, 2.0))
        step_r = np.radians(6.0) * float(np.clip(speed_scale, 0.2, 2.0))
        n_wp = max(1, int(np.ceil(dp_total / step_p)), int(np.ceil(dr_total / step_r)))
        slerp = Slerp([0.0, 1.0], Ro.from_matrix([T_start[:3, :3], T_goal[:3, :3]]))

        waypoints: list[np.ndarray] = []
        q_seed = st0.q.copy()
        for i in range(1, n_wp + 1):
            f = i / n_wp
            p_i = T_start[:3, 3] * (1.0 - f) + T_goal[:3, 3] * f
            R_i = slerp(f).as_matrix()
            T_i = make_T(R_i, p_i)
            q_i = self.ik.solve(
                T_i,
                q_seed=q_seed,
                check_collision=True,
                collision_fn=self.check_collision,
                allow_branch_jump=False,
            )
            if q_i is None:
                return MotionResult(ok=False, reason="ik_fail", steps=i - 1)
            waypoints.append(q_i)
            q_seed = q_i

        for idx, q_i in enumerate(waypoints, start=1):
            if self._stopped or self._estop_latched:
                return MotionResult(ok=False, reason="estop", steps=idx)
            self._step_control(q_i, self._grip_cmd_width)
        for _ in range(25):
            if self._stopped or self._estop_latched:
                return MotionResult(ok=False, reason="estop", steps=len(waypoints))
            self._step_control(waypoints[-1], self._grip_cmd_width)
            dp, dr = pose_error(T_goal, self.get_state().tcp_pose_base)
            if dp < 0.003 and dr < np.radians(1.5):
                break

        dp, dr = pose_error(T_goal, self.get_state().tcp_pose_base)
        if self.estop_latched:
            return MotionResult(ok=False, reason="estop", steps=len(waypoints))
        ok = dp < 0.008 and dr < np.radians(3.0)
        return MotionResult(
            ok=ok,
            reason="ok" if ok else "stall",
            final_tcp_err_m=dp,
            final_rot_err_rad=dr,
            steps=len(waypoints),
        )

    def set_gripper(self, width_m: float, force_n: float = 30.0) -> bool:
        if self._stopped or self._estop_latched:
            return False
        if not (np.isfinite(width_m) and np.isfinite(force_n)) or float(force_n) < 0.0 or float(force_n) > 70.0:
            return False
        w = float(np.clip(width_m, 0.0, 0.08))
        self._grip_force_n = float(np.clip(force_n * self.grip_force_scale, 0.0, 70.0)) if w < 0.015 and force_n > 1.0 else 0.0
        q_hold = self.get_state().q
        for _ in range(25):
            if self._stopped or self._estop_latched:
                return False
            self._step_control(q_hold, w, substeps=8)
        return not self.estop_latched

    def stop(self) -> None:
        self._stopped = True
        self._estop_latched = True
        q_now = self.data.qpos[self.arm_qpos_ids].copy()
        self.data.ctrl[self.arm_act_ids] = q_now
