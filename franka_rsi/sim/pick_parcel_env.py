"""Headless conveyor experiment. Only actuators can move the robot or pick up a box."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import root
from scipy.spatial.transform import Rotation

from franka_rsi.adapters.pin_ik_solver import PinIKSolver
from franka_rsi.cerebellum.clock import SimulationClock
from franka_rsi.cerebellum.protocol import (
    BrainDirective,
    Cerebellum,
    CerebellumObs,
    GuardEvent,
    ObservedObject,
    ShortActionChunk,
    TimingMode,
)
from franka_rsi.core.frames import T_to_pose_wxyz, top_down_tcp_pose
from franka_rsi.sim.mujoco_env import MENAGERIE_PANDA_XML, MuJoCoEnv

BELT_X, BELT_Z = 0.48, 0.045
BELT_HALF = np.array([0.075, 0.65])
BOX_HALF = np.array([0.019, 0.030, 0.025])
BASKET = np.array([0.30, 0.155, 0.012])  # center of the inner floor
INNER, RIM = 0.085, 0.098
YAW = math.pi / 2  # fingers close across the belt
PARCELS = ("parcel_0", "parcel_1")


def _finite(value) -> bool:
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # Integers outside the simulator's floating-point range.
        return False


@dataclass(frozen=True)
class LayoutSpec:
    """Initial conditions, sensor offsets and actuator dynamics fixed by the host."""

    layout_id: str = "default"
    target_x_m: float = BELT_X
    target_y_m: float = -0.10
    distractor_y_m: float = -0.33
    basket_xy_m: tuple[float, float] = tuple(BASKET[:2].tolist())
    belt_speed_m_s: float = 0.022
    brain_latency_s: float = 2.0
    camera_bias_xy_m: tuple[float, float] = (0.0, 0.0)
    extra_gripper_delay_s: float = 0.0
    belt_accel_m_s2: float = 0.0

    def __post_init__(self):
        if not isinstance(self.layout_id, str) or not self.layout_id.strip():
            raise ValueError("Invalid layout ID")
        if not isinstance(self.basket_xy_m, (tuple, list)) or len(self.basket_xy_m) != 2:
            raise ValueError("Expected two basket coordinates")
        if not isinstance(self.camera_bias_xy_m, (tuple, list)) or len(self.camera_bias_xy_m) != 2:
            raise ValueError("Expected two camera offsets")
        object.__setattr__(self, "basket_xy_m", tuple(self.basket_xy_m))
        object.__setattr__(self, "camera_bias_xy_m", tuple(self.camera_bias_xy_m))
        x, y = self.basket_xy_m
        positions = (self.target_x_m, self.target_y_m, self.distractor_y_m, x, y)
        dynamics = (self.belt_speed_m_s, self.brain_latency_s, self.extra_gripper_delay_s, self.belt_accel_m_s2)
        if not all(map(_finite, (*positions, *self.camera_bias_xy_m, *dynamics))):
            raise ValueError("Expected finite layout coordinates, offsets, speed, acceleration and delays")
        outer = INNER + 0.01
        if not (
            -0.1 <= self.belt_speed_m_s <= 0.1
            and -0.2 <= self.target_y_m <= 0.10
            and abs(self.target_x_m - BELT_X) + BOX_HALF[0] <= BELT_HALF[0]
            and abs(self.distractor_y_m) + BOX_HALF[1] <= BELT_HALF[1]
            # Keep a 20 mm gap along the belt even for laterally offset parcels.
            and abs(self.target_y_m - self.distractor_y_m) >= 2 * BOX_HALF[1] + 0.02
            and 0.10 + outer <= x <= BELT_X - BELT_HALF[0] - outer
            and abs(y) + outer <= 1.0
            and self.brain_latency_s >= 0
            and 0 <= self.extra_gripper_delay_s <= 160
        ):
            raise ValueError("Invalid belt, layout or latency")


def train_layouts() -> tuple[LayoutSpec, ...]:
    return (LayoutSpec("train_0"), LayoutSpec("train_1", target_y_m=-0.14))


def heldout_layout_split() -> tuple[LayoutSpec, ...]:
    """Unseen initial geometries at the training speed."""
    return (
        LayoutSpec("layout_0", 0.470, -0.080, -0.30, (0.295, 0.145)),
        LayoutSpec("layout_1", 0.490, -0.120, -0.36, (0.305, 0.160)),
        LayoutSpec("layout_2", 0.465, -0.150, -0.39, (0.290, 0.150)),
        LayoutSpec("layout_3", 0.495, -0.060, -0.28, (0.298, 0.170)),
    )


def heldout_speed_split() -> tuple[LayoutSpec, ...]:
    """Unseen initial geometries and speeds on both sides of the training speed."""
    return (
        LayoutSpec("speed_0", 0.475, -0.090, -0.32, (0.297, 0.148), 0.015),
        LayoutSpec("speed_1", 0.485, -0.130, -0.37, (0.303, 0.157), 0.028),
        LayoutSpec("speed_2", 0.472, -0.110, -0.35, (0.292, 0.162), 0.040),
    )


def _xyz(values):
    return " ".join(map(str, values))


def _build_scene(path: Path, layout: LayoutSpec):
    """Extend a private copy. Menagerie assets are opened read-only in their original directory."""
    tree = ET.parse(MENAGERIE_PANDA_XML)
    root = tree.getroot()
    root.remove(root.find("keyframe"))
    root.find("compiler").set("meshdir", str(MENAGERIE_PANDA_XML.parent / "assets"))
    root.find("option").attrib.update(timestep="0.005", cone="elliptic", impratio="20")
    world = root.find("worldbody")

    def box(body, name, center, half, color, **attrs):
        ET.SubElement(
            body,
            "geom",
            name=name,
            type="box",
            pos=_xyz(center),
            size=_xyz(half),
            rgba=color,
            solref="0.01 1",
            **attrs,
        )

    box(world, "table", [0.44, 0, -0.02], [0.34, 1.0, 0.02], "0.65 0.56 0.46 1")
    belt = ET.SubElement(world, "body", name="belt", pos=_xyz([BELT_X, 0, BELT_Z - 0.02]))
    ET.SubElement(belt, "joint", name="drive", type="slide", axis="0 1 0")
    box(belt, "surface", [0, 0, 0], [*BELT_HALF, 0.02], "0.17 0.19 0.21 1", mass="60")
    ET.SubElement(root.find("actuator"), "velocity", name="motor", joint="drive", kv="3000")
    for name, x, y, color in (
        ("parcel_0", layout.target_x_m, layout.target_y_m, "0.9 0.5 0.1 1"),
        ("parcel_1", BELT_X, layout.distractor_y_m, "0.1 0.5 0.9 1"),
    ):
        body = ET.SubElement(world, "body", name=name, pos=_xyz([x, y, BELT_Z + BOX_HALF[2]]))
        ET.SubElement(body, "freejoint", name=name)
        box(body, name, [0, 0, 0], BOX_HALF, color, mass="0.055", condim="4", friction="1.4 0.01 0.001")

    basket = ET.SubElement(world, "body", name="basket", pos=_xyz([*layout.basket_xy_m, BASKET[2]]))
    color = "0.2 0.6 0.4 1"
    box(basket, "floor", [0, 0, -0.006], [INNER + 0.01, INNER + 0.01, 0.006], color)
    height = (RIM - BASKET[2]) / 2
    for sign in (-1, 1):
        edge = sign * (INNER + 0.005)
        box(basket, f"wall_x{sign}", [edge, 0, height], [0.005, INNER, height], color)
        box(basket, f"wall_y{sign}", [0, edge, height], [INNER + 0.01, 0.005, height], color)
    tree.write(path)


@dataclass
class EpisodeResult:
    mode: str
    wall_budget_s: float
    score: int = 0
    success: bool = False
    at_score: float = 0.0
    first_action_sim_time_s: float | None = None
    grasp_attempt_sim_time_s: float | None = None
    intercept_error_vec_m: list[float] | None = None
    along_belt_error_m: float | None = None
    lifted: bool = False
    released_stable: bool = False
    distractor_on_belt: bool = False
    milestones_wall_s: dict[int, float] = field(default_factory=dict)
    telemetry: list[dict] = field(default_factory=list)
    final_positions_m: dict[str, list[float]] = field(default_factory=dict)
    final_speeds_m_s: dict[str, float] = field(default_factory=dict)
    termination: str = "budget"
    in_basket: bool = False


class PickParcelEnv(MuJoCoEnv):
    def __init__(
        self,
        mode: TimingMode = TimingMode.OFFLINE,
        *,
        layout: LayoutSpec | None = None,
        layout_id: str = LayoutSpec.layout_id,
        target_x_m: float = LayoutSpec.target_x_m,
        target_y_m: float = LayoutSpec.target_y_m,
        distractor_y_m: float = LayoutSpec.distractor_y_m,
        basket_xy_m: tuple[float, float] = LayoutSpec.basket_xy_m,
        belt_speed_m_s: float = LayoutSpec.belt_speed_m_s,
        brain_latency_s: float = LayoutSpec.brain_latency_s,
        camera_bias_xy_m: tuple[float, float] = LayoutSpec.camera_bias_xy_m,
        extra_gripper_delay_s: float = LayoutSpec.extra_gripper_delay_s,
        belt_accel_m_s2: float = LayoutSpec.belt_accel_m_s2,
        virtual: bool = True,
        budget_s: float = 12.0,
        target_slot: int = 0,
        measure_contacts: bool = False,
    ):
        if type(target_slot) is not int or target_slot not in (0, 1):
            raise ValueError("Expected one of two labelled parcel slots")
        self.target_slot = target_slot
        self.measure_contacts = measure_contacts
        self.mode = TimingMode(mode)
        if not _finite(budget_s) or not 0 < budget_s <= 160:
            raise ValueError("Invalid simulation budget")
        params = LayoutSpec(
            layout_id, target_x_m, target_y_m, distractor_y_m, basket_xy_m, belt_speed_m_s, brain_latency_s,
            camera_bias_xy_m, extra_gripper_delay_s, belt_accel_m_s2,
        )
        if layout is not None and not isinstance(layout, LayoutSpec):
            raise ValueError("Expected a LayoutSpec")
        if layout is not None and params != LayoutSpec():
            raise ValueError("Supply either layout or individual layout parameters")
        self._fixed_latency = layout is not None
        self.layout = layout if layout is not None else params
        self.belt_speed_m_s = self.layout.belt_speed_m_s
        self.basket_xyz = np.array([*self.layout.basket_xy_m, BASKET[2]])
        self.budget_s = budget_s
        self.virtual = virtual
        with TemporaryDirectory(prefix="pick_parcel_") as td:
            path = Path(td) / "scene.xml"
            _build_scene(path, self.layout)
            # One caller, with a bounded solve budget inside the 50 ms command period.
            solver = PinIKSolver(
                pool_size=1,
                speed_timeout_s=0.005,
                distance_timeout_s=0.015,
                collision_fn=self.check_collision,
            )
            super().__init__(path, ik_solver=solver)
        # For collision rejection the powered surface is infrastructure, not a graspable object.
        self._static_world_body_ids.add(self.model.body("belt").id)
        self.start_q = self._top_down_ik([BELT_X, -0.10, 0.15])
        self._geom = {name: self.model.geom(name).id for name in (*PARCELS, "surface", "floor")}
        self._robot_geoms = np.isin(self.model.geom_bodyid, list(self._robot_body_ids))
        self._rays = np.column_stack((-np.ones(2401), np.linspace(-1.5, 1.5, 2401), np.zeros(2401)))
        self.reset_episode()

    def _reject(self, reason):
        self.stop()
        raise ValueError(f"{self.mode.value} at {self.data.time:.3f}s safety rejection: {reason}")

    def _top_down_ik(self, pos, seed=None):
        """Resolve the redundant DoF on a consistent local branch for paired trials.

        Native PinIK races two solvers. Even tiny null-space differences can change
        frictional contact. Polish its solution at the same elbow posture for this
        workcell, and apply the same safety and branch checks to the refined goal.
        """
        pose = top_down_tcp_pose(pos, YAW)
        q = self.ik.solve(pose, seed, allow_branch_jump=seed is None)
        if q is None:
            self._reject(f"PinIK found no admissible solution for {pos}")

        def residual(joints):
            actual = self.ik.fk(joints)
            rot = Rotation.from_matrix(actual[:3, :3] @ pose[:3, :3].T).as_rotvec()
            return [*(actual[:3, 3] - pose[:3, 3]), *rot, joints[2] + 0.33]

        sol = root(residual, q, tol=1e-11)
        goal = sol.x.round(9)
        if not sol.success or np.max(np.abs(residual(goal))) > 1e-6:
            self._reject(f"IK refinement failed for {pos}: {sol.message}")
        if seed is not None and np.max(np.abs(goal - seed)) > self.ik.max_branch_jump:
            self._reject("IK branch jump")
        if self.check_collision(goal):
            self._reject("unsafe refined IK goal")
        return goal

    def reset_episode(self):
        if self.estop_latched:
            raise RuntimeError("E-STOP latched")
        self.reset(self.start_q)
        self.data.actuator("motor").ctrl[0] = self.belt_speed_m_s
        self.data.joint("drive").qvel[0] = self.belt_speed_m_s
        # Initial conditions in the moving belt frame. No writes to boxes after reset.
        for name in PARCELS:
            self.data.joint(name).qvel[1] = self.belt_speed_m_s
        mujoco.mj_forward(self.model, self.data)
        self._grip_force_n = 8
        self.peak_contact_force_n = 0.0
        self._rest_steps = self._stable_steps = 0
        self._closing = False
        # Use the same nanosecond resolution as SimulationClock. Round a partial tick up.
        delay_ns = round(self.layout.extra_gripper_delay_s * 1e9)
        step_ns = round(self.model.opt.timestep * 1e9)
        self._grip_delay_steps = (delay_ns + step_ns - 1) // step_ns
        self._grip_queue: deque[tuple[int, float]] = deque()
        self.result = EpisodeResult(self.mode.value, self.budget_s / (self.mode.realtime_factor or 1))
        self.clock = SimulationClock(self.mode, virtual=self.virtual)

    def capture(self) -> tuple[ObservedObject, ...]:
        """Calibrated horizontal depth scan just above the belt, with labelled returns.

        Infer front-face center from the nearest-depth strip and known carton dimensions.
        Missing/occluded parcels can disappear. Basket location is a fixed calibration.
        """
        self.clock.capture()
        origin = np.array([0.86, 0.0, BELT_Z + 0.006])
        ids = np.empty(len(self._rays), dtype=np.int32)
        depth = np.empty(len(self._rays))
        groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)
        mujoco.mj_multiRay(
            self.model, self.data, origin, self._rays.ravel(), groups, 1, -1, ids, depth, len(ids), 1.0
        )
        objects = [ObservedObject("basket", self.basket_xyz.tolist())]
        # Randomize the public target identity independently of the referee's
        # private body names. Keep the camera output in public label order.
        for i, label in enumerate(PARCELS):
            name = PARCELS[i ^ self.target_slot]
            hits = ids == self._geom[name]
            if not hits.any():
                continue
            near = float(depth[hits].min())
            strip = hits & (depth < near + 0.0005)
            y = float(np.mean(self._rays[strip, 1]) * near)
            dx, dy = self.layout.camera_bias_xy_m
            center = (float(origin[0] - near - BOX_HALF[0] + dx), float(y + dy), float(BELT_Z + BOX_HALF[2]))
            objects.append(ObservedObject(label, center))
        return tuple(objects)

    def observe(self, frame: tuple[ObservedObject, ...]) -> CerebellumObs:
        st = self.get_state()
        return CerebellumObs(
            self.clock.sim_time_s,
            self.clock.captured_sim_time_s,
            self.clock.wall_time_s,
            st.q.tolist(),
            st.dq.tolist(),
            T_to_pose_wxyz(st.tcp_pose_base).tolist(),
            st.gripper_width_m,
            frame,
        )

    def _contacts(self, name):
        target = self._geom[name]
        return {int(b if a == target else a) for a, b in self.data.contact.geom if target == a or target == b}

    def _extent(self, name):
        return np.abs(self.data.body(name).xmat.reshape(3, 3)) @ BOX_HALF

    def _grade(self):
        r = self.result
        pos = self.data.body("parcel_0").xpos
        contacts = self._contacts("parcel_0")
        touching = any(self._robot_geoms[i] for i in contacts)
        if self._closing and r.intercept_error_vec_m is None:
            # First physical contact or empty closure past the expected carton aperture.
            if touching or self.data.qpos[self.finger_qpos_ids].sum() <= 2 * BOX_HALF[0]:
                err = self.get_state().tcp_pose_base[:3, 3] - pos
                r.grasp_attempt_sim_time_s = self.clock.sim_time_s
                r.intercept_error_vec_m = err.tolist()
                r.along_belt_error_m = float(err[1])
        extent = self._extent("parcel_0")
        if not r.lifted and pos[2] - extent[2] > BELT_Z + 0.015 and self.holds_object("parcel_0"):
            r.lifted = True
        other = self._contacts("parcel_1")
        delta = self.data.body("parcel_1").xpos - self.data.body("belt").xpos
        r.distractor_on_belt = bool(
            self._geom["surface"] in other
            and not any(self._robot_geoms[i] for i in other)
            and np.all(np.abs(delta[:2]) + self._extent("parcel_1")[:2] <= BELT_HALF)
        )
        r.in_basket = bool(
            np.all(np.abs(pos[:2] - self.basket_xyz[:2]) + extent[:2] <= INNER)
            and pos[2] + extent[2] <= RIM
            and pos[2] - extent[2] >= BASKET[2] - 0.002
        )
        if not r.lifted:
            return
        v = self.data.joint("parcel_0").qvel
        settled = (
            r.in_basket
            and not touching
            and self._geom["floor"] in contacts
            and np.linalg.norm(v[:3]) < 0.01
            and np.linalg.norm(v[3:]) < 0.1
        )
        self._rest_steps = self._rest_steps + 1 if settled else 0
        r.released_stable = self._rest_steps >= 20
        v1 = self.data.joint("parcel_1").qvel
        belt_speed = self.data.joint("drive").qvel[0] if self.layout.belt_accel_m_s2 else self.belt_speed_m_s
        stable = (
            settled
            and r.distractor_on_belt
            and np.linalg.norm(v1[3:]) < 0.1
            and np.linalg.norm(v1[:3] - [0, belt_speed, 0]) < 0.005
        )
        self._stable_steps = self._stable_steps + 1 if stable else 0
        r.score = 60 if r.in_basket else 35
        if r.released_stable:
            r.score = 90 if r.distractor_on_belt else 75
            if self._stable_steps >= 60:
                r.score = 100
        # Running maximum for AT only. Losing a physical condition reduces final Score.
        best = max(r.milestones_wall_s, default=0)
        for level in (35, 60, 75, 90, 100):
            if best < level <= r.score:
                t = min(self.clock.wall_time_s, r.wall_budget_s)
                r.milestones_wall_s[level] = t
                r.at_score += (level - best) * (1 - t / r.wall_budget_s)
                best = level

    def _physics_step(self):
        if self.estop_latched:
            return
        if self.layout.belt_accel_m_s2:
            speed = self.belt_speed_m_s + self.layout.belt_accel_m_s2 * self.data.time
            self.data.actuator("motor").ctrl[0] = min(0.1, max(-0.1, speed))
        if self._grip_queue:
            # Delay both opening and closing in physics ticks, including time spent
            # waiting for a decision. The squeeze and the referee follow the actuator.
            tick = round(self.data.time / self.model.opt.timestep)
            while self._grip_queue and self._grip_queue[0][0] <= tick:
                _, width = self._grip_queue.popleft()
                self._closing = width < 2 * BOX_HALF[0]
                self._grip_cmd_width = width
                self.data.ctrl[self.grip_act_id] = self._width_to_ctrl(width)
        super()._physics_step()

    def physics_step(self):
        self._physics_step()
        if self.measure_contacts:
            # Peak resultant at any individual robot/external contact, before
            # mj_forward replaces the solver forces for this integration tick.
            wrench = np.empty(6)
            for i, (a, b) in enumerate(self.data.contact.geom):
                if self._robot_geoms[a] != self._robot_geoms[b]:
                    mujoco.mj_contactForce(self.model, self.data, i, wrench)
                    force = float(np.linalg.norm(wrench[:3]))
                    if not math.isfinite(force):
                        raise FloatingPointError("Non-finite grasp force")
                    self.peak_contact_force_n = max(self.peak_contact_force_n, force)
            if self.data.warning.number.any():
                raise FloatingPointError("MuJoCo warning during grasp")
        mujoco.mj_forward(self.model, self.data)
        self._grade()

    def execute_chunk(self, chunk: ShortActionChunk):
        for row in chunk.actions:
            if self.estop_latched:
                raise RuntimeError("E-STOP latched")
            if self.clock.wall_time_s + 0.05 / (self.mode.realtime_factor or 1) > self.result.wall_budget_s:
                return
            start = self.data.ctrl[self.arm_act_ids].copy()
            if chunk.mode == "joint_abs":
                goal = np.array(row[:7])
                if self.check_collision(goal):
                    self._reject("unsafe joint goal")
            else:
                pos = np.array(row[:3])
                if chunk.mode == "tcp_delta":
                    pos += self.get_state().tcp_pose_base[:3, 3]
                goal = self._top_down_ik(pos, start)
            delta = goal - start
            delta *= min(1.0, self.max_dq_step / max(1e-9, float(np.max(np.abs(delta)))))
            if self.check_collision(start + delta):
                self._reject("unsafe intermediate command")
            if self.result.first_action_sim_time_s is None:
                self.result.first_action_sim_time_s = self.clock.sim_time_s
            tick = round(self.data.time / self.model.opt.timestep)
            self._grip_queue.append((tick + self._grip_delay_steps, row[-1]))
            i = 0

            def interpolate():
                nonlocal i
                i += 1
                self.data.ctrl[self.arm_act_ids] = start + delta * (i / 10)
                self.physics_step()

            self.clock.advance_control(interpolate)

    def run(
        self, policy: Cerebellum, *, brain_latency_s: float | None = None, decision_latency_s: float = 0.01
    ) -> EpisodeResult:
        """Run one fresh rollout. The first camera exposure precedes any brain delay."""
        if brain_latency_s is None:
            brain_latency_s = self.layout.brain_latency_s
        elif self._fixed_latency and brain_latency_s != self.layout.brain_latency_s:
            raise ValueError("Cannot override the startup latency of a fixed layout")
        if not all(_finite(x) and x >= 0 for x in (brain_latency_s, decision_latency_s)):
            raise ValueError("Invalid latency")
        policy.reset(BrainDirective(target_id=PARCELS[self.target_slot]))
        self.reset_episode()
        r = self.result
        control_s = 0.05 / (self.mode.realtime_factor or 1)
        while self.clock.wall_time_s + control_s <= r.wall_budget_s:
            start = self.clock.wall_time_s
            frame = self.capture()
            delay = decision_latency_s + (brain_latency_s if not r.telemetry else 0)
            self.clock.advance_wall(min(delay, r.wall_budget_s - start), self.physics_step)
            if self.clock.wall_time_s >= r.wall_budget_s:
                break
            try:
                obs = self.observe(frame)
                step = policy.tick(obs)
            except Exception:
                self.stop()
                raise
            if not self.virtual:
                self.clock.advance_wall(0, self.physics_step)
            observed = {item.object_id: list(item.position_m) for item in obs.objects}
            r.telemetry.append(
                dict(
                    sim_time_s=obs.sim_time_s,
                    wall_time_s=obs.wall_time_s,
                    captured_sim_time_s=obs.captured_sim_time_s,
                    frame_age_s=obs.frame_age_s,
                    tcp_xyz=list(obs.tcp_pose_wxyz[:3]),
                    gripper_width_m=obs.gripper_width_m,
                    parcel_0_xyz=observed.get(PARCELS[self.target_slot]),
                    basket_xyz=observed.get("basket"),
                    decision_latency_s=self.clock.wall_time_s - start,
                    clock_lag_s=self.clock.clock_lag_s,
                    phase=step.phase,
                    event=step.event.value,
                )
            )
            if self.clock.wall_time_s > r.wall_budget_s:
                break
            if step.event != GuardEvent.RUNNING:
                r.termination = step.event.value
                if step.event == GuardEvent.ABORT:
                    self.stop()
                break
            self.execute_chunk(step.chunk)
        r.success = r.score == 100 and r.termination == GuardEvent.DONE.value
        for name in PARCELS:
            r.final_positions_m[name] = self.get_object_pos(name).tolist()
            r.final_speeds_m_s[name] = float(np.linalg.norm(self.data.joint(name).qvel[:3]))
        return r
