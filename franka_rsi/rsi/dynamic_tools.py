"""Conveyor probes and independent contact-based evaluation on a fresh MuJoCo scene."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math

import numpy as np

from franka_rsi.cerebellum.protocol import (
    BrainDirective,
    CerebellumObs,
    CerebellumStep,
    GuardEvent,
    ShortActionChunk,
    TimingMode,
)
from franka_rsi.sim.pick_parcel_env import LayoutSpec, PickParcelEnv

PROBE_MAX_STEPS = 360
EVAL_MAX_STEPS = 1400
PROBE_SPEEDS_M_S = (0.0, 0.03, 0.06, 0.09)
_PHYSICS_HZ = 200
_STATIONARY_TOLERANCE_M_S = 0.001


@dataclass(frozen=True, slots=True)
class DynamicFault:
    """Private configuration used only to construct the scene."""

    camera_bias_xy_m: tuple[float, float] = (0.0, 0.0)
    extra_gripper_delay_s: float = 0.0
    belt_accel_m_s2: float = 0.0


@dataclass(frozen=True, slots=True)
class DynamicTrial:
    """Detached public measurements. Velocity is estimated from timestamped frames."""

    success: bool
    score: int
    steps: int
    velocity_m_s: float
    error_x_m: float | None
    error_y_m: float | None
    grasp_attempt_sim_time_s: float | None
    peak_contact_force_n: float | None = None


_PROBE_AUDIT = ContextVar("probe_audit", default=None)


@contextmanager
def probe_audit(observer):
    """Measure every calibration closure without changing the historical target slot."""
    token = _PROBE_AUDIT.set(observer)
    try:
        yield
    finally:
        _PROBE_AUDIT.reset(token)


def visual_travel(samples, horizon):
    """Fit a signed quadratic trajectory relative to the last public camera frame."""
    times, y = np.asarray(samples).T
    t = times - times[-1]
    # The shared public speed control is bounded in either direction.
    _, velocity, half_accel = np.linalg.lstsq(
        np.column_stack((np.ones_like(t), t, t*t)), y, rcond=None)[0]
    velocity = float(np.clip(velocity, -.1, .1))
    accel = float(2 * half_accel)
    cap = math.copysign(.1, accel)
    ramp = min(horizon, (cap - velocity) / accel) if accel else horizon
    return (velocity + accel * ramp / 2) * ramp + cap * (horizon - ramp)


class _ConveyorPolicy:
    """Use the same observation-only controller for probes and full transfers."""

    def __init__(self, params: Mapping[str, float], probe: bool):
        self.dx = params.get("correction_x_m", 0.0)
        self.dy = params.get("correction_y_m", 0.0)
        self.lead_s = params.get("lead_s", 0.0)
        self.probe = probe
        self.curved = bool(params.get("track_curvature"))
        self.privileged_drive = None

    def _travel(self, stamp, horizon):
        if self.privileged_drive is None:
            if self.curved and len(self.samples) >= 6:
                return visual_travel(self.samples, horizon)
            return self.velocity * horizon
        # Upper bound only. Integrate the known motor ramp up to saturation.
        speed, accel = self.privileged_drive
        if not accel:
            return speed * horizon
        cap = math.copysign(0.1, accel)
        ramp = min(horizon, max(0, (cap - speed) / accel - stamp))
        return (speed + accel * (stamp + ramp / 2)) * ramp + cap * (horizon - ramp)

    def reset(self, directive: BrainDirective) -> None:
        self.directive = directive
        self.samples = []
        self.velocity = 0.0
        self.lift_at = None

    def tick(self, obs: CerebellumObs) -> CerebellumStep:
        objects = {item.object_id: item.position_m for item in obs.objects}
        if self.directive.basket_id not in objects:
            return CerebellumStep(GuardEvent.NEED_BRAIN)
        bx, by, bz = objects[self.directive.basket_id]
        t = obs.sim_time_s
        close_at = 0.70
        target = objects.get(self.directive.target_id)
        if target is not None and t <= (0.55 if self.curved else 0.40):
            x, y, z = target
            stamp = obs.captured_sim_time_s
            self.samples.append((stamp, y))
            if len(self.samples) > 1:
                times, positions = np.asarray(self.samples).T
                centered = times - times.mean()
                self.velocity = float(centered @ (positions - positions.mean()) / (centered @ centered))
            # The nominal jaws take 60 ms to reach a parcel. Only the extra
            # horizon is fitted, and the current velocity comes from the camera.
            horizon = close_at + 0.06 + self.lead_s - stamp
            self.pick = (x + self.dx, y + self.dy + self._travel(stamp, horizon), z)
        if not self.samples:
            return CerebellumStep(GuardEvent.NEED_BRAIN)
        x, y, z = self.pick

        def command(phase, pos, width):
            return CerebellumStep(
                GuardEvent.RUNNING, ShortActionChunk("tcp_abs", [[*pos, width]]), phase
            )

        if t < 0.25:
            return command("PREGRASP", (x, y, z + 0.08), 0.08)
        if t < close_at:
            return command("DESCEND", self.pick, 0.08)
        if self.probe:
            if obs.gripper_width_m < 0.039 or t >= 1.70:
                return CerebellumStep(GuardEvent.DONE)
            return command("GRASP", self.pick, 0.0)
        if obs.gripper_width_m < 0.015:
            return CerebellumStep(GuardEvent.ABORT)
        # Lift promptly after the measured jaws have stopped on a carton.
        # Holding the carton against a moving surface for too long can overturn it.
        if self.lift_at is None and obs.gripper_width_m < 0.041:
            self.lift_at = t + 0.1
        if self.lift_at is None or t < self.lift_at:
            return command("GRASP", self.pick, 0.0)
        t -= self.lift_at
        if t < 0.85:
            return command("LIFT", (x, y, 0.205), 0.0)
        if t < 2.25:
            if self.velocity < 0:
                # On a reversed belt the loaded hand starts farther from the
                # bin. Split the transfer to stay on the same IK branch.
                frac = min(1., (t - .80) / .85)
                return command("PLACE", (x + frac * (bx - x), y + frac * (by - y), .205), 0.)
            return command("PLACE", (bx, by, 0.205), 0.0)
        if t < 3.15:
            return command("LOWER", (bx, by, bz + 0.052), 0.0)
        if t < 4.25:
            return command("RELEASE", (bx, by, bz + 0.052), 0.08)
        if t < 4.85:
            return command("RETRACT", (bx, by, 0.205), 0.08)
        return CerebellumStep(GuardEvent.DONE)


def _rollout(fault, speed_m_s, seed, params, *, probe, monitor=False, privileged=False):
    rng = np.random.default_rng(seed)
    layout = LayoutSpec(
        target_x_m=float(rng.uniform(0.475, 0.485)),
        target_y_m=float(rng.uniform(-0.165, -0.125)),
        distractor_y_m=float(rng.uniform(-0.455, -0.395)),
        basket_xy_m=(float(rng.uniform(0.295, 0.305)), float(rng.uniform(0.145, 0.165))),
        belt_speed_m_s=speed_m_s,
        brain_latency_s=0.0,
        camera_bias_xy_m=fault.camera_bias_xy_m,
        extra_gripper_delay_s=fault.extra_gripper_delay_s,
        # A stationary probe locks the conveyor for the entire measurement.
        belt_accel_m_s2=0.0 if probe and speed_m_s == 0 else fault.belt_accel_m_s2,
    )
    cap = PROBE_MAX_STEPS if probe else EVAL_MAX_STEPS
    policy = _ConveyorPolicy(params or {}, probe)
    if privileged:
        policy.privileged_drive = (speed_m_s, fault.belt_accel_m_s2)
    audit = _PROBE_AUDIT.get() if probe else None
    with closing(PickParcelEnv(TimingMode.ONLINE_REALTIME, layout=layout, budget_s=cap / _PHYSICS_HZ,
                               target_slot=seed % 2 if monitor else 0,
                               measure_contacts=monitor or audit is not None)) as env:
        result = env.run(policy, decision_latency_s=0.0)
        steps = round(env.data.time / env.model.opt.timestep)
    err = result.intercept_error_vec_m
    trial = DynamicTrial(
        result.success,
        result.score,
        steps,
        policy.velocity,
        None if err is None else err[0],
        None if err is None else err[1],
        result.grasp_attempt_sim_time_s,
        env.peak_contact_force_n if monitor else None,
    )
    if audit is not None:
        audit(dict(success=err is not None, steps=steps, peak_force_n=env.peak_contact_force_n))
    return trial


def dynamic_probe(fault: DynamicFault, speed_m_s: float, *, seed: int = 0, params=None) -> DynamicTrial:
    """One closure probe. End after closing without attempting a transfer."""
    return _rollout(fault, speed_m_s, seed, params, probe=True)


def evaluate_dynamic(fault: DynamicFault, speed_m_s: float, *, seed: int = 0, params=None,
                     monitor=False) -> DynamicTrial:
    """Run a transfer with frozen parameters and no probe feedback."""
    return _rollout(fault, speed_m_s, seed, params, probe=False, monitor=monitor)


def calibrate_spatial_bias(probe: DynamicTrial, params=None) -> dict[str, float]:
    """Correct the residual signed offset measured at rest."""
    if (
        not abs(probe.velocity_m_s) <= _STATIONARY_TOLERANCE_M_S
        or probe.error_x_m is None
        or probe.error_y_m is None
        or not math.isfinite(probe.error_x_m)
        or not math.isfinite(probe.error_y_m)
    ):
        raise ValueError("A stationary closure measurement is required")
    out = dict(params or {})
    out["correction_x_m"] = out.get("correction_x_m", 0.0) - probe.error_x_m
    out["correction_y_m"] = out.get("correction_y_m", 0.0) - probe.error_y_m
    return out


def identify_timing_model(probes: Sequence[DynamicTrial], params=None) -> dict[str, float]:
    """Fit an intercept and slope so a spatial bias cannot masquerade as lag."""
    if len(probes) < len(PROBE_SPEEDS_M_S) or any(
        p.error_y_m is None or not math.isfinite(p.error_y_m) or not math.isfinite(p.velocity_m_s)
        for p in probes
    ):
        raise ValueError("Four complete closure measurements are required")
    v = np.array([p.velocity_m_s for p in probes])
    err = np.array([p.error_y_m for p in probes])
    if np.count_nonzero(np.diff(np.sort(v)) > _STATIONARY_TOLERANCE_M_S) < len(PROBE_SPEEDS_M_S) - 1:
        raise ValueError("Four distinct observed speeds are required")
    dv = v - v.mean()
    slope = float(dv @ (err - err.mean()) / (dv @ dv))
    out = dict(params or {})
    out["lead_s"] = max(0.0, out.get("lead_s", 0.0) - slope)
    return out
