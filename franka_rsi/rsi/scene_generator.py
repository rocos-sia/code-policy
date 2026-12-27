"""Sample host-owned MuJoCo layouts and quarantine held-out physical settings."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from hashlib import sha256
import json
import math
from numbers import Real
from random import Random

from .task_registry import (
    CAPABILITY_AXES,
    DOMAIN_FAMILIES,
    UnifiedTaskSpec,
    external_blind_benchmark_specs,
)


# Per-coordinate exclusion radii in SI units. A normalized max distance <= 1
# excludes the entire box, including simultaneous small changes in every field.
# Seeds, scoring limits and observation masks cannot make a held-out layout new.
_PICK_RADII = (0.005, 0.003, 0.001, 0.004, 0.040)
_INSERT_RADII = (0.0005, 0.0005, 0.003, 0.00015, 0.15)


def _stages(spec: UnifiedTaskSpec):
    # Resolve omitted fields exactly as MuJoCoTaskEnv does before comparing.
    p = spec.params
    if spec.domain_family in ("moving_grasp", "assembly"):
        yield "pick", (
            p.get("belt_speed_m_s", 0.07), p.get("belt_accel_m_s2", 0.0),
            *p.get("camera_bias_xy_m", (0.0, 0.0)), p.get("extra_gripper_delay_s", 0.0),
        ), _PICK_RADII
    if spec.domain_family in ("insertion", "assembly"):
        default = (0.0, 0.0) if spec.domain_family == "assembly" else (0.003, 0.0)
        yield "insert", (
            *p.get("pos_error_xy_m", default), p.get("tilt_rad", 0.0),
            p.get("clearance_m", 0.0012), p.get("friction", 0.60),
        ), _INSERT_RADII


def internal_scene(spec: UnifiedTaskSpec) -> bool:
    """Only content-addressed generator output can enter the sealed training split."""
    if spec.is_external_blind or spec.source != "auto_generated" or "seed" not in spec.params:
        return False
    identity = json.dumps((spec.domain_family, spec.capability_axes, spec.difficulty_tier,
                           spec.to_dict()["params"], spec.safe_peak_force_n), sort_keys=True)
    return spec.task_id == "auto-" + sha256(identity.encode()).hexdigest()[:20]


def overlaps_blind(spec: UnifiedTaskSpec, *, reference=None) -> bool:
    """Check both stages independently, including standalone vs composed scenes."""
    candidate = {stage: values for stage, values, _ in _stages(spec)}
    for blind in external_blind_benchmark_specs() if reference is None else reference:
        for stage, values, radii in _stages(blind):
            if stage in candidate and all(
                abs(x - y) <= radius + 1e-12
                for x, y, radius in zip(candidate[stage], values, radii, strict=True)
            ):
                return True
    return False


def _family(axes):
    pick = bool({"target_selection", "motion_prediction"}.intersection(axes))
    insert = bool({"precise_execution", "reactive_control"}.intersection(axes))
    if "long_horizon_compositional" in axes or (pick and insert):
        return "assembly"
    return "moving_grasp" if pick else "insertion"


def _priorities(axes, deficits):
    """Normalize either named deficits or a vector in registry order."""
    if deficits is None:
        deficits = {}
    elif not isinstance(deficits, Mapping):
        deficits = dict(zip(CAPABILITY_AXES, deficits, strict=True))
    if set(deficits).difference(CAPABILITY_AXES) or any(
        not isinstance(v, Real) or isinstance(v, bool) or not math.isfinite(v) or v < 0
        for v in deficits.values()
    ):
        raise ValueError("Expected finite nonnegative deficits by capability axis")
    scale = max(1.0, float(max(deficits.values(), default=0)))
    return {axis: 0.15 * (axis in axes) + 0.55 * float(deficits.get(axis, 0)) / scale
            for axis in CAPABILITY_AXES}


class AutoSceneGenerator:
    """Replayable scene proposals. Physical screening belongs to the evaluator."""

    def __init__(
        self, seed: int = 0,
        on_reject: Callable[[UnifiedTaskSpec, str], None] | None = None,
        *, internal_only: bool = False,
    ):
        if type(seed) is not int or seed < 0:
            raise ValueError("Expected a nonnegative integer seed")
        self._rng = Random(seed)
        self.on_reject = on_reject
        self.internal_only = internal_only
        self.rejected: list[tuple[UnifiedTaskSpec, str]] = []

    @staticmethod
    def overlaps_blind(spec: UnifiedTaskSpec) -> bool:
        return overlaps_blind(spec)

    def generate(
        self, capability_axes: Iterable[str], difficulty_tier: int, *, count: int = 1,
        deficits: Mapping[str, float] | Iterable[float] | None = None,
        domain_family: str | None = None,
    ) -> tuple[UnifiedTaskSpec, ...]:
        axes = (capability_axes,) if isinstance(capability_axes, str) else tuple(capability_axes)
        if not axes or len(set(axes)) != len(axes) or set(axes).difference(CAPABILITY_AXES):
            raise ValueError("Expected distinct capability axes")
        if type(difficulty_tier) is not int or not 1 <= difficulty_tier <= 5:
            raise ValueError("Expected a difficulty tier from 1 through 5")
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive scene count")
        family = _family(axes) if domain_family is None else domain_family
        if family not in DOMAIN_FAMILIES:
            raise ValueError("Unknown domain family")
        priority = _priorities(axes, deficits)
        accepted = []
        for _ in range(count):
            for _attempt in range(64):
                spec = self._sample(axes, difficulty_tier, family, priority)
                allowed = internal_scene(spec) if self.internal_only else not self.overlaps_blind(spec)
                if allowed:
                    accepted.append(spec)
                    break
                self.rejected.append((spec, "blind_overlap"))
                if self.on_reject is not None:
                    self.on_reject(spec, "blind_overlap")
                else:
                    # Standalone sampling also leaves a durable rejection trail.
                    from .capability_kb import FailureKnowledgeBase

                    FailureKnowledgeBase("logs/l5-curriculum/failure_kb.json").record(
                        "rejected_scene", spec, reason="blind_overlap")
            else:
                raise RuntimeError("Could not sample a scene outside the blind exclusion region")
        return tuple(accepted)

    def _sample(self, axes, tier, family, priority):
        rng = self._rng
        assembly = family == "assembly"
        chain = priority["long_horizon_compositional"] if assembly else 0.0

        def draw(axis, edges):
            # Adjacent edges bound each of the five tiers. Deficits move the
            # sample toward the harder end without changing the requested tier.
            lo, hi = edges[tier - 1:tier + 1]
            q = rng.uniform(max(chain, priority[axis]), 1.0)
            return lo + q * (hi - lo)

        # Sample in millimetres, milliradians and seconds. Convert to SI at the
        # spec boundary. The layout seed also randomizes the public target slot.
        params = {"seed": rng.getrandbits(31)}
        limit = 18.0
        if family in ("moving_grasp", "assembly"):
            reverse = rng.random() < 0.35
            speed = draw("motion_prediction", (30, 38, 46, 54, 62, 70) if reverse else
                         (45, 55, 66, 77, 87, 96))
            accel = draw("motion_prediction", (0, 0, 2, 5, 9, 18))
            dx = draw("target_selection", (0, 1, 2, 3, 4, 5))
            dy = draw("target_selection", (3, 14, 25, 32, 37, 40))
            # Bias opposes belt travel so latency and calibration errors add.
            params.update(
                belt_speed_m_s=(-speed if reverse else speed) * 0.001,
                belt_accel_m_s2=rng.choice((-1, 1)) * accel * (0.0005 if assembly else 0.001),
                camera_bias_xy_m=(rng.choice((-1, 1)) * dx * 0.001, (dy if reverse else -dy) * 0.001),
                extra_gripper_delay_s=draw("motion_prediction", (0, 0.13, 0.25, 0.36, 0.46, 0.55)),
            )
        if family in ("insertion", "assembly"):
            # Assembly errors are additive to the measured handoff residual.
            radius = draw("precise_execution", (1, 1.4, 1.8, 2.2, 2.6, 3) if assembly else
                          (2.2, 3, 4, 5, 6, 7)) * 0.001
            tilt = draw("precise_execution", (0, 2, 4, 6, 8, 9.5) if assembly else
                        (0, 3, 5, 7, 11, 40))
            angle = rng.uniform(0, math.tau)
            params.update(
                pos_error_xy_m=(radius * math.cos(angle), radius * math.sin(angle)),
                tilt_rad=rng.choice((-1, 1)) * tilt * 0.001,
                clearance_m=draw("precise_execution", (1.8, 1.5, 1.2, 0.95, 0.7, 0.3)) * 0.001,
                friction=draw("reactive_control", (0.25, 0.45, 0.7, 1.0, 1.35, 1.75)),
                missing_force=rng.random() < (tier - 1) * 0.12 + 0.4 * priority["reactive_control"],
            )
            limit = (18.0, 18.0, 16.0, 14.0, 10.0)[tier - 1]
        identity = json.dumps((family, axes, tier, params, limit), sort_keys=True)
        return UnifiedTaskSpec(
            task_id="auto-" + sha256(identity.encode()).hexdigest()[:20],
            source="auto_generated", capability_axes=axes, domain_family=family,
            difficulty_tier=tier, safe_peak_force_n=limit, params=params,
            is_external_blind=False,
        )
