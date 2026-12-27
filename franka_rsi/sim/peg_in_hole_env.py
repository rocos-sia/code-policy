"""Headless Panda insertion. Only reset initializes joints; all motion uses actuators."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from franka_rsi.adapters.pin_ik_solver import PinIKSolver
from franka_rsi.core.frames import DEFAULT_TCP_OFFSET, Q_READY, top_down_tcp_pose
from franka_rsi.sim.mujoco_env import MENAGERIE_PANDA_XML, integrate_step

DT = 0.005
RADIUS = 0.012
LENGTH = 0.065
RIM_Z = 0.060
BORE_DEPTH = 0.032
TARGET_DEPTH = 0.022
MAX_STEPS = 480
FORCE_LIMIT = 18.0
ACTION_LIMIT = np.array([0.0025, 0.0025, 0.003])
OBS_KEYS = ("rx", "ry", "rz", "fx", "fy", "fz", "tx", "ty", "tz", "history", "velocity")


@dataclass(frozen=True, slots=True)
class PegHoleSpec:
    layout_id: str = "default"
    hole_xy_m: tuple[float, float] = (0.47, 0.0)
    pos_error_xy_m: tuple[float, float] = (0.003, 0.0)
    clearance_m: float = 0.0012
    friction: float = 0.60
    tilt_rad: float = 0.0
    force_noise_std: float = 0.0

    def __post_init__(self):
        if type(self.layout_id) is not str or not self.layout_id.strip():
            raise ValueError("Expected a layout ID")
        for field in ("hole_xy_m", "pos_error_xy_m"):
            pair = getattr(self, field)
            if type(pair) not in (list, tuple) or len(pair) != 2:
                raise ValueError("Expected a planar vector")
            object.__setattr__(self, field, tuple(pair))
        values = (
            *self.hole_xy_m,
            *self.pos_error_xy_m,
            self.clearance_m,
            self.friction,
            self.tilt_rad,
            self.force_noise_std,
        )
        if not all(type(x) in (float, int) and -10 < x < 10 for x in values) or not (
            0 < self.clearance_m < 0.01
            and self.friction >= 0
            and self.force_noise_std >= 0
            and abs(self.tilt_rad) <= 0.1
            and math.hypot(*self.pos_error_xy_m) < 0.02
        ):
            raise ValueError("Invalid geometry or sensor settings")


def _split(heldout: bool) -> tuple[PegHoleSpec, ...]:
    # Different grids and angular sectors. Error magnitude is independent of angle.
    rng = np.random.default_rng(734 if heldout else 127)
    specs = []
    for i in range(12):
        angle = (i + (0.5 if heldout else 0)) * math.pi / 6
        radius = rng.uniform(0.0026, 0.0042) if heldout else rng.uniform(0.0022, 0.004)
        specs.append(
            PegHoleSpec(
                f"{'heldout' if heldout else 'train'}_{i:02d}",
                (0.425 + 0.025 * (i % 4) + 0.011 * heldout, (i // 4 - 1) * 0.08 + 0.023 * heldout),
                (radius * math.cos(angle), radius * math.sin(angle)),
                (0.0007, 0.0012, 0.0007)[i % 3] if heldout else (0.0012, 0.002, 0.0007)[i % 3],
                (0.85, 0.60, 0.85, 0.85)[i % 4] if heldout else (0.30, 0.60, 0.85, 0.60)[i % 4],
                float(rng.uniform(-0.006, 0.006)),
                0.015,
            )
        )
    return tuple(specs)


def train_peg_specs() -> tuple[PegHoleSpec, ...]:
    return _split(False)


def heldout_peg_specs() -> tuple[PegHoleSpec, ...]:
    return _split(True)


def _vec(values):
    return " ".join(map(str, values))


@lru_cache(maxsize=32)
def _model(spec: PegHoleSpec):
    root = ET.parse(MENAGERIE_PANDA_XML).getroot()
    root.remove(root.find("keyframe"))
    root.find("compiler").set("meshdir", str(MENAGERIE_PANDA_XML.parent / "assets"))
    root.find("option").attrib.update(timestep=str(DT), cone="elliptic", impratio="10")
    world = root.find("worldbody")
    asset = root.find("asset")
    # Skip rendering meshes only. Keep Menagerie's inertias, joint/torque limits and collisions.
    for body in world.iter("body"):
        body.set("gravcomp", "1")
        for geom in body.findall("geom[@class='visual']"):
            body.remove(geom)
    used = {g.get("mesh") for g in world.iter("geom")}
    for mesh in asset.findall("mesh"):
        if mesh.get("name") not in used:
            asset.remove(mesh)
    for motor in root.find("actuator")[:7]:
        kp = float(motor.get("gainprm"))
        motor.set("biasprm", f"0 {-kp} {-kp * 0.025}")

    contact = dict(
        friction=f"{spec.friction} 0.001 0.0001", solref="0.01 1", solimp="0.97 0.998 0.0003", condim="4"
    )
    hand = world.find(".//body[@name='hand']")
    peg = ET.SubElement(hand, "body", name="peg", pos=f"0 0 {DEFAULT_TCP_OFFSET}", gravcomp="1")
    # A convex, 64-sided cylindrical tool with a 0.8 mm x 45 degree lead-in.
    vertices = []
    for z, radius in ((0, RADIUS), (LENGTH - 0.0008, RADIUS), (LENGTH, RADIUS - 0.0008)):
        for j in range(64):
            a = j * math.tau / 64
            vertices.extend((radius * math.cos(a), radius * math.sin(a), z))
    ET.SubElement(asset, "mesh", name="tool", vertex=_vec(vertices))
    ET.SubElement(peg, "geom", name="pin", type="mesh", mesh="tool", mass="0.078", **contact)
    ET.SubElement(peg, "site", name="tip", pos=f"0 0 {LENGTH}", size="0.001")
    ET.SubElement(peg, "site", name="root", size="0.001")
    sensors = ET.SubElement(root, "sensor")
    for kind in ("force", "torque"):
        ET.SubElement(sensors, kind, name=kind, site="root")

    ET.SubElement(world, "geom", type="box", pos="0.45 0 -0.02", size="0.33 0.5 0.02")
    socket = ET.SubElement(world, "body", name="socket", pos=_vec((*spec.hole_xy_m, RIM_Z)))
    outer = 0.045
    floor = (RIM_Z - BORE_DEPTH) / 2
    ET.SubElement(
        socket,
        "geom",
        name="bottom",
        type="box",
        pos=f"0 0 {-floor - BORE_DEPTH}",
        size=_vec((outer, outer, floor)),
        **contact,
    )
    inner = RADIUS + spec.clearance_m
    # Tangent inner faces define the inradius. Adjacent boxes overlap outside the bore.
    for i in range(16):
        angle = math.tau * i / 16
        r = (outer + inner) / 2
        ET.SubElement(
            socket,
            "geom",
            name=f"wall{i}",
            type="box",
            pos=_vec((r * math.cos(angle), r * math.sin(angle), -BORE_DEPTH / 2)),
            euler=f"0 0 {angle}",
            size=_vec(((outer - inner) / 2, 0.009, BORE_DEPTH / 2)),
            **contact,
        )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


@dataclass(frozen=True, slots=True)
class InsertionResult:
    success: bool
    jammed: bool
    steps: int
    peak_force_n: float
    max_depth_m: float
    depth_m: float
    contact_steps: int


class PegInHoleEnv:
    """Cartesian displacement setpoints at 200 Hz, in base-parallel object axes."""

    def __init__(self, spec: PegHoleSpec = PegHoleSpec(), *, allow_privileged: bool = False, seed: int = 0):
        if type(allow_privileged) is not bool:
            raise ValueError("Expected a privilege flag")
        self._allow_privileged = allow_privileged
        self._spec = spec
        self._seed = seed
        self._hole = np.array([*spec.hole_xy_m, RIM_Z])
        self._estimate = self._hole + [*spec.pos_error_xy_m, 0]
        self._model = copy.copy(_model(spec))
        self._data = mujoco.MjData(self._model)
        self._tip_id = self._model.site("tip").id
        self._pin_id = self._model.geom("pin").id
        self._ik = PinIKSolver(pool_size=1, eps=1e-6, max_branch_jump=0.04, speed_timeout_s=0.01)
        self._pose = top_down_tcp_pose(self._estimate)
        c, s = math.cos(spec.tilt_rad), math.sin(spec.tilt_rad)
        self._pose[:3, :3] = self._pose[:3, :3] @ [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        self._offset = self._pose[:3, 2] * LENGTH
        self.reset()

    @property
    def allow_privileged(self):
        return self._allow_privileged

    @property
    def _tip(self):
        return self._data.site_xpos[self._tip_id]

    def _solve(self, *, initial=False):
        # Predict a nearby seed with the tip Jacobian. This keeps both native
        # PinIK workers on the same redundant-arm branch. Scratch FK only.
        m = self._model
        fk = self._scratch
        fk.qpos[:7] = Q_READY if initial else self._data.qpos[:7]
        jac = np.empty((6, m.nv))
        for _ in range(16 if initial else 4):
            mujoco.mj_kinematics(m, fk)
            mujoco.mj_comPos(m, fk)
            tcp = self._ik.fk(fk.qpos[:7])
            r = self._pose[:3, :3] @ tcp[:3, :3].T
            dr = (r - r.T) * 0.5
            err = np.empty(6)
            err[:3] = self._pose[:3, 3] + self._offset - tcp[:3, 3] - tcp[:3, 2] * LENGTH
            err[3:] = dr[2, 1], dr[0, 2], dr[1, 0]
            if np.max(np.abs(err)) < 2e-7:
                break
            mujoco.mj_jac(m, fk, jac[:3], jac[3:], tcp[:3, 3] + tcp[:3, 2] * LENGTH, m.body("peg").id)
            j = jac[:, :7]
            fk.qpos[:7] += j.T @ np.linalg.solve(j @ j.T, err)
        return self._ik.solve(self._pose, fk.qpos[:7])

    def reset(self):
        self._rng = np.random.default_rng(self._seed)
        d = self._data
        mujoco.mj_resetData(self._model, d)
        self._pose[:3, 3] = self._estimate + [0, 0, 0.006] - self._offset
        self._scratch = mujoco.MjData(self._model)
        q = self._solve(initial=True)
        if q is None:
            raise ValueError("Unreachable start pose")
        d.qpos[:7] = d.ctrl[:7] = q
        d.qpos[7:] = 0.04
        d.ctrl[7] = 255
        mujoco.mj_forward(self._model, d)
        self.steps = self._stable = self._blocked = self._contacts = 0
        self.peak_force_n = self.max_depth_m = 0.0
        self.jammed = self.success = False
        if d.ncon:
            raise ValueError("Start pose must be contact-free for sensor tare")
        self._tare = self._data.sensordata.copy()
        self._history = np.zeros((4, 9))
        self._sample(self._tip.copy())
        self._history[:] = self._frame
        return self.student_obs()

    def _sample(self, previous):
        # Sensor reads wrench on the parent, in the site frame. Use reaction on the tool.
        rot = self._data.site_xmat[self._tip_id].reshape(3, 3)
        self._wrench = ((self._tare - self._data.sensordata).reshape(2, 3) @ rot.T).ravel()
        self._velocity = (self._tip - previous) / DT
        noise = self._rng.normal(size=6) * self._spec.force_noise_std
        noise[3:] *= LENGTH
        self._frame = np.concatenate((self._tip - self._estimate, self._wrench + noise))

    def student_obs(self) -> dict:
        return {
            **dict(zip(OBS_KEYS[:9], self._frame.tolist())),
            "history": self._history.copy(),
            "velocity": self._velocity.copy(),
        }

    def privileged_state(self) -> dict:
        if not self.allow_privileged:
            raise PermissionError("Ground truth disabled")
        return {"tip_relative_m": self._tip - self._hole, "tilt_rad": self._spec.tilt_rad}

    def fork(self) -> PegInHoleEnv:
        """Copy integration and controller state, leaving the live trajectory untouched."""
        if not self.allow_privileged:
            raise PermissionError("Branch search disabled")
        flag = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self._model, flag))
        mujoco.mj_getState(self._model, self._data, state, flag)
        child = copy.copy(self)
        child._data = mujoco.MjData(self._model)
        child._scratch = mujoco.MjData(self._model)
        mujoco.mj_setState(self._model, child._data, state, flag)
        mujoco.mj_forward(self._model, child._data)
        child._pose = self._pose.copy()
        child._history = self._history.copy()
        child._rng = copy.deepcopy(self._rng)
        return child

    def project_action(self, delta_xyz):
        action = np.asarray(delta_xyz)
        if action.shape != (3,) or action.dtype.kind not in "iuf" or not np.isfinite(action).all():
            raise ValueError("Expected three finite Cartesian increments")
        action = np.clip(action, -ACTION_LIMIT, ACTION_LIMIT)
        # Limit approach velocity in the rim contact band using only measured z.
        if -0.0005 < self._frame[2] < 0.0028:
            action[2] = max(action[2], -0.00032)
        if self._frame[2] < -0.0003:
            # Avoid side impacts at the much tighter bore wall.
            action[:2] = np.clip(action[:2], -0.0004, 0.0004)
        force = np.linalg.norm(self._wrench[:3])
        if force >= FORCE_LIMIT:
            action[:2] = 0.0003 * self._wrench[:2] / force
            action[2] = max(action[2], 0.0005)
        for k in range(3):
            if abs(self._frame[k]) > (0.03 if k == 2 else 0.012) and action[k] * self._frame[k] > 0:
                action[k] = 0
        return action

    @property
    def done(self):
        return self.success or self.steps >= MAX_STEPS

    def result(self) -> InsertionResult:
        return InsertionResult(
            self.success,
            self.jammed,
            self.steps,
            self.peak_force_n,
            self.max_depth_m,
            max(0.0, float(RIM_Z - self._tip[2])),
            self._contacts,
        )

    def step(self, delta_xyz) -> dict:
        if self.done:
            raise RuntimeError("Episode finished")
        d = self._data
        previous = self._tip.copy()
        self._pose[:3, 3] = previous + self.project_action(delta_xyz) - self._offset
        q = self._solve()
        if q is None or np.max(np.abs(q - d.qpos[:7])) > 0.04:
            raise RuntimeError(f"Unsafe IK step at tick {self.steps}")
        d.ctrl[:7] = q
        integrate_step(self._model, d)
        applied_force = float(np.linalg.norm(d.sensordata[:3] - self._tare[:3]))
        mujoco.mj_forward(self._model, d)
        self.steps += 1
        self._history[:-1] = self._history[1:]
        self._history[-1] = self._frame
        self._sample(previous)
        force = float(np.linalg.norm(self._wrench[:3]))
        depth = float(RIM_Z - self._tip[2])
        radius = np.linalg.norm((self._tip - self._hole)[:2])
        if d.warning.number.any() or not math.isfinite(force + applied_force + depth):
            raise FloatingPointError("MuJoCo warning or non-finite physical state")
        self.last_peak_force_n = max(force, applied_force)
        self.peak_force_n = max(self.last_peak_force_n, self.peak_force_n)
        self.max_depth_m = max(depth, self.max_depth_m)
        self._contacts += int(self._pin_id in d.contact.geom)
        # Count repeated rim strikes as well as sustained static contact.
        if depth > 0.001 or depth < -0.0005:
            self._blocked = 0
        elif force > 1:
            self._blocked += 1
        self.jammed |= self._blocked >= 12
        stable = (
            depth >= TARGET_DEPTH
            and radius < self._spec.clearance_m + 0.0005
            and np.linalg.norm(self._velocity) < 0.008
        )
        self._stable = self._stable + 1 if stable else 0
        self.success = self._stable >= 8
        return self.student_obs()
