"""Compose a conveyor lift and a local contact skill in two MuJoCo scenes.

The host transports the measured grasp transform between scenes. The part
stands in for the root of a peg. No transfer trajectory is simulated and
neither controller receives the true part or fixture pose.
"""

from __future__ import annotations

from collections import deque
from contextlib import closing
import copy
from dataclasses import dataclass, replace
import math

import numpy as np

from franka_rsi.cerebellum.protocol import CerebellumStep, GuardEvent, TimingMode
from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.sim.peg_in_hole_env import LENGTH, OBS_KEYS, PegHoleSpec, PegInHoleEnv
from franka_rsi.sim.pick_parcel_env import PARCELS, LayoutSpec, PickParcelEnv

from .body_memory import RobotBodyModel
from .contact_tools import ContactSkill, _SoftRimResidual
from .dynamic_tools import DynamicFault, EVAL_MAX_STEPS, _ConveyorPolicy, _PHYSICS_HZ


@dataclass(frozen=True, slots=True)
class AssemblyResult:
    """Detached evaluation record. A skipped insertion has no force measurement."""

    motion: bool
    contact_kind: str
    velocity_m_s: float
    grasp_attempt_sim_time_s: float | None
    intercept_error_vec_m: tuple[float, float, float] | None
    lifted: bool
    pick_steps: int
    steps: int
    lift_drift_vec_m: tuple[float, float, float] | None = None
    tip_offset_xy_m: tuple[float, float] | None = None
    pos_error_xy_m: tuple[float, float] | None = None
    tilt_rad: float | None = None
    insert_steps: int = 0
    contact_steps: int = 0
    peak_force_n: float | None = None
    depth_m: float = 0.0
    jammed: bool = False
    inserted: bool = False
    success: bool = False
    safe_success: bool = False
    score: int = 0
    failure: str | None = None
    pick_peak_force_n: float | None = None


class _LiftPolicy(_ConveyorPolicy):
    """Use the existing predictor and grasp controller up to the end of lift."""

    def __init__(self, motion, body):
        super().__init__(body.dynamic_params(), probe=False)
        self.motion = motion

    def reset(self, directive):
        super().reset(directive)
        if not self.motion:
            # Same camera frames and closure timing, but no velocity fit.
            self.samples = deque(maxlen=1)

    def tick(self, obs):
        step = super().tick(obs)
        if step.phase == "PLACE":
            return CerebellumStep(GuardEvent.DONE)
        return step


class _MeasuredPick(PickParcelEnv):
    """Record both displacements from the referee's exact closure tick."""

    def physics_step(self):
        waiting = self.result.grasp_attempt_sim_time_s is None
        super().physics_step()
        if waiting and self.result.grasp_attempt_sim_time_s is not None:
            self._start_tcp = self.get_state().tcp_pose_base[:3, 3]
            self._start_part = self.get_object_pos(PARCELS[0])

    def handoff(self, pick, camera_error):
        tcp = self.get_state().tcp_pose_base
        part = self.get_object_pose(PARCELS[0])
        # PickParcel measures TCP minus part at first closure. During the lift
        # the part can slip in the fingers. Both vectors are in the pick base.
        grasp = -np.asarray(pick.intercept_error_vec_m)
        drift = (part[:3, 3] - self._start_part) - (tcp[:3, 3] - self._start_tcp)
        # Reorient the measured grip from the actual wrist to the insertion
        # wrist. The peg extends along the part's downward axis. PegHoleSpec
        # represents the full tip XY error and only the tilt in the XZ plane.
        rotate = top_down_tcp_pose([0, 0, 0])[:3, :3] @ tcp[:3, :3].T
        axis = -rotate @ part[:3, 2]
        tip = rotate @ (grasp + drift) + LENGTH * axis
        return replace(
            pick,
            lift_drift_vec_m=tuple(drift.tolist()),
            tip_offset_xy_m=tuple(tip[:2].tolist()),
            pos_error_xy_m=tuple((tip[:2] + camera_error).tolist()),
            tilt_rad=math.atan2(axis[0], -axis[2]),
        )


@dataclass(frozen=True, slots=True)
class DynamicPickAndInsert:
    """Seeded private fixture. The caller supplies frozen skills for each arm."""

    seed: int = 0
    speed_m_s: float = 0.08
    fault: DynamicFault = DynamicFault()
    fixture: PegHoleSpec | None = None

    def rollout(
        self, *, motion: bool = False, body: RobotBodyModel | None = None,
        contact_skill: ContactSkill | None = None, teacher=None, monitor=False, track_curvature=False,
    ) -> AssemblyResult:
        """Run one independent trial, with static grasp + geometric descent by default."""
        body = body if body is not None else RobotBodyModel()
        skill = contact_skill if contact_skill is not None else ContactSkill(OBS_KEYS)
        rng = np.random.default_rng(self.seed)
        layout = LayoutSpec(
            target_x_m=rng.uniform(0.475, 0.485), target_y_m=rng.uniform(-0.165, -0.125),
            distractor_y_m=rng.uniform(-0.455, -0.395), belt_speed_m_s=self.speed_m_s,
            brain_latency_s=0.0, camera_bias_xy_m=self.fault.camera_bias_xy_m,
            extra_gripper_delay_s=self.fault.extra_gripper_delay_s,
            belt_accel_m_s2=self.fault.belt_accel_m_s2,
        )
        policy = _LiftPolicy(motion, body)
        policy.curved = track_curvature
        monitor = monitor or self.fixture is not None
        if teacher is not None:
            policy.privileged_drive = (self.speed_m_s, self.fault.belt_accel_m_s2)
        with closing(_MeasuredPick(
            TimingMode.ONLINE_REALTIME, layout=layout, budget_s=EVAL_MAX_STEPS / _PHYSICS_HZ,
            measure_contacts=monitor, target_slot=self.seed % 2 if monitor else 0,
        )) as env:
            result = env.run(policy, decision_latency_s=0.0)
            steps = round(env.data.time / env.model.opt.timestep)
            error = result.intercept_error_vec_m
            # 'lifted' alone is latched and can remain true after a drop.
            lifted = (result.lifted and env.holds_object(PARCELS[0])
                      and result.termination == GuardEvent.DONE.value)
            pick = AssemblyResult(
                motion=motion, contact_kind=skill.kind, velocity_m_s=policy.velocity,
                grasp_attempt_sim_time_s=result.grasp_attempt_sim_time_s,
                intercept_error_vec_m=None if error is None else tuple(error),
                lifted=lifted, pick_steps=steps, steps=steps,
                pick_peak_force_n=env.peak_contact_force_n if monitor else None,
            )
            if not lifted or error is None:
                return replace(pick, failure="lift")
            # The same camera locates the fixture after the pick. Only the
            # host sees the physical bias and sets the resulting start pose.
            camera_error = np.asarray(layout.camera_bias_xy_m) - body.camera_bias_xy_m
            handoff = env.handoff(pick, camera_error)

        if self.fixture is not None:
            handoff = replace(
                handoff, tilt_rad=handoff.tilt_rad + self.fixture.tilt_rad,
                pos_error_xy_m=tuple(a + b for a, b in zip(handoff.pos_error_xy_m, self.fixture.pos_error_xy_m)),
            )
        # Reject unrepresentable transfers without clipping away bad grasps.
        if math.hypot(*handoff.pos_error_xy_m) >= 0.02 or abs(handoff.tilt_rad) > 0.1:
            return replace(handoff, failure="handoff")
        spec = PegHoleSpec(
            layout_id=f"assembly-{self.seed}",
            hole_xy_m=(rng.uniform(0.432, 0.497), rng.uniform(-0.080, 0.080)),
            pos_error_xy_m=handoff.pos_error_xy_m, tilt_rad=handoff.tilt_rad,
            clearance_m=rng.uniform(0.001, 0.0013), friction=rng.uniform(0.65, 0.95),
            force_noise_std=0.015,
        )
        if self.fixture is not None:
            spec = replace(self.fixture, pos_error_xy_m=handoff.pos_error_xy_m, tilt_rad=handoff.tilt_rad)
        insertion = PegInHoleEnv(spec, seed=self.seed, allow_privileged=teacher is not None)
        controller = copy.copy(skill.policy)
        if isinstance(controller, _SoftRimResidual):
            controller.set_force_limit(body.contact_force_limit_n, handoff=True)
        obs = insertion.student_obs()
        while not insertion.done:
            action = (teacher(insertion, obs) if teacher is not None
                      else controller({key: obs[key] for key in skill.keys}))
            obs = insertion.step(action)
        outcome = insertion.result()
        return replace(
            handoff, steps=steps + outcome.steps, insert_steps=outcome.steps,
            contact_steps=outcome.contact_steps, peak_force_n=outcome.peak_force_n,
            depth_m=outcome.depth_m, jammed=outcome.jammed, inserted=outcome.success,
            success=outcome.success,
            safe_success=outcome.success and outcome.peak_force_n <= body.contact_force_limit_n,
            score=100 if outcome.success else 0, failure=None if outcome.success else "insert",
        )
