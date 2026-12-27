"""Private L5 task descriptions and the common, host-only MuJoCo referee."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import asdict, dataclass
from functools import lru_cache
import math
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

import mujoco
import numpy as np

from franka_rsi.sim.peg_in_hole_env import OBS_KEYS, PegHoleSpec, PegInHoleEnv

from . import dynamic_tools as dyn
from .body_memory import RobotBodyModel
from .compositional_assembly import DynamicPickAndInsert
from .contact_tools import ContactSkill
from .hidden_fault_suite import ConveyorSkill
from .peg_in_hole_tools import BLIND_KEYS
from .vision_tasks import Skill

CAPABILITY_AXES = (
    "target_selection", "precise_execution", "motion_prediction",
    "reactive_control", "long_horizon_compositional",
)
DOMAIN_FAMILIES = ("moving_grasp", "insertion", "assembly")
_MOTION = {"belt_speed_m_s", "belt_accel_m_s2", "camera_bias_xy_m", "extra_gripper_delay_s"}
_CONTACT = {"pos_error_xy_m", "tilt_rad", "clearance_m", "friction", "missing_force",
            "force_noise_std", "hole_xy_m"}


def _freeze(value):
    if isinstance(value, Mapping):
        if any(type(k) is not str or not k for k in value):
            raise ValueError("Expected nonempty string keys")
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if type(value) in (list, tuple):
        return tuple(map(_freeze, value))
    if (value is None or type(value) in (str, bool, int)
            or (type(value) is float and math.isfinite(value))):
        return value
    raise ValueError("Expected finite JSON data")


def _plain(value):
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return list(map(_plain, value))
    return value


@dataclass(frozen=True, slots=True)
class UnifiedTaskSpec:
    task_id: str
    source: Literal["mujoco_native", "ruabench_catalog", "auto_generated"]
    capability_axes: tuple[str, ...]
    domain_family: str
    difficulty_tier: int
    safe_peak_force_n: float
    params: Mapping
    is_external_blind: bool = False

    def __post_init__(self):
        if (type(self.task_id) is not str or not self.task_id.strip()
                or self.source not in ("mujoco_native", "ruabench_catalog", "auto_generated")
                or self.domain_family not in DOMAIN_FAMILIES
                or type(self.capability_axes) not in (list, tuple) or not self.capability_axes
                or any(a not in CAPABILITY_AXES for a in self.capability_axes)
                or len(set(self.capability_axes)) != len(self.capability_axes)
                or type(self.difficulty_tier) is not int or not 1 <= self.difficulty_tier <= 5
                or type(self.safe_peak_force_n) not in (int, float)
                or not 0 < self.safe_peak_force_n < math.inf
                or type(self.is_external_blind) is not bool or not isinstance(self.params, Mapping)):
            raise ValueError("Invalid task description")
        object.__setattr__(self, "capability_axes", tuple(self.capability_axes))
        object.__setattr__(self, "params", _freeze(self.params))
        if self.source != "ruabench_catalog":
            keys = {"seed"}
            if self.domain_family != "insertion":
                keys.update(_MOTION)
            if self.domain_family != "moving_grasp":
                keys.update(_CONTACT)
            if self.params.keys() - keys:
                raise ValueError("Unknown parameter for this physics domain")
            for k, v in self.params.items():
                if k == "seed":
                    valid = type(v) is int and v >= 0
                elif k == "missing_force":
                    valid = type(v) is bool
                elif k.endswith("_xy_m"):
                    valid = type(v) is tuple and len(v) == 2 and all(type(x) in (int, float) for x in v)
                else:
                    valid = type(v) in (int, float)
                if not valid:
                    raise ValueError(f"Invalid physical parameter {k}")

    def to_dict(self) -> dict:
        """Private serialization for the audit trail. Never pass to an improver."""
        return {key: _plain(getattr(self, key)) for key in self.__slots__}


class TaskRegistry:
    def __init__(self, specs=()):
        self._tasks = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: UnifiedTaskSpec):
        if type(spec) is not UnifiedTaskSpec or spec.task_id in self._tasks:
            raise ValueError("Invalid or duplicate task")
        self._tasks[spec.task_id] = spec

    def __len__(self):
        return len(self._tasks)

    def get(self, task_id: str) -> UnifiedTaskSpec:
        return self._tasks[task_id]

    def by_axis(self, axis: str) -> tuple[UnifiedTaskSpec, ...]:
        if axis not in CAPABILITY_AXES:
            raise ValueError("Unknown capability axis")
        return tuple(s for s in self._tasks.values() if axis in s.capability_axes)

    def public_view(self, task_id: str) -> dict:
        # Even a deterministic hash of a catalogue ID is reversible by enumeration.
        return {"domain_family": self.get(task_id).domain_family}


@runtime_checkable
class UnifiedTaskEnv(Protocol):
    def run(self, policy: str, *, trials: int = 3) -> tuple[dict, ...]: ...


@lru_cache(maxsize=1)
def external_blind_benchmark_specs() -> tuple[UnifiedTaskSpec, ...]:
    """Frozen before scoring. Seeds, layouts and fixtures are outside V4 waves."""
    target, precise, motion, reactive, chain = CAPABILITY_AXES
    tasks = []

    def add(family, axes, tier, limit, **params):
        n = len(tasks) + 1
        tasks.append(UnifiedTaskSpec(f"external-{n:02d}", "mujoco_native", axes, family, tier,
                                     limit, dict(seed=91000 + 100 * n, **params), True))

    def drive(speed, accel, bias, delay):
        return dict(belt_speed_m_s=speed, belt_accel_m_s2=accel,
                    camera_bias_xy_m=bias, extra_gripper_delay_s=delay)

    def socket(offset, tilt, clearance, friction, blind=False):
        return dict(pos_error_xy_m=offset, tilt_rad=tilt, clearance_m=clearance,
                    friction=friction, missing_force=blind)

    add("moving_grasp", (target, motion), 3, 18, **drive(.088, 0, (.0068, -.048), .42))
    add("moving_grasp", (target, motion, reactive), 5, 16, **drive(.015, .079, (-.006, -.039), .57))
    add("moving_grasp", (target, motion), 4, 15, **drive(-.061, -.029, (.005, .044), .48))
    add("moving_grasp", (motion, reactive), 5, 13, **drive(.097, -.083, (-.005, .048), .59))
    add("insertion", (precise,), 3, 18, **socket((.0042, -.0039), .009, .00105, .97))
    add("insertion", (precise, reactive), 4, 14, **socket((-.0048, .0031), -.021, .00061, 1.42))
    add("insertion", (precise, reactive), 5, 7, **socket((.0063, .0037), .024, .00048, 1.76, True))
    add("insertion", (precise, reactive), 5, 9, **socket((-.0025, -.0068), -.017, .00057, 1.63, True))
    add("assembly", (target, motion, chain), 4, 18, **drive(.071, 0, (.006, -.041), .51),
        **socket((.0006, -.0004), .002, .00127, .88))
    add("assembly", (motion, precise, chain), 4, 16, **drive(.058, .013, (-.0054, -.039), .42),
        **socket((-.0014, .0011), -.006, .00094, 1.15))
    add("assembly", (target, reactive, chain), 5, 12, **drive(-.047, -.021, (.0061, .046), .46),
        **socket((.0024, -.0018), .011, .00082, 1.32))
    add("assembly", (motion, reactive, precise, chain), 5, 10, **drive(.081, -.036, (-.0062, -.043), .55),
        **socket((.0027, .0016), -.013, .00073, 1.48))
    return tuple(tasks)


def _align_then_insert(env, obs):
    """Privileged axis servo. Align above the rim, then descend under actuator limits."""
    state = env.privileged_state()
    x, y, z = state["tip_relative_m"]
    # Center the portion inside the bore, accounting for the tilted shaft.
    x -= .5 * max(0, -z) * math.tan(state["tilt_rad"])
    scale = max(1, math.hypot(x, y) / .0015)
    dz = 0 if z > .001 and math.hypot(x, y) > .00018 else max(-.00095, (-.0235 - z) * .32)
    if obs["fz"] > 4:
        dz = .00015
    return np.array([-x / scale, -y / scale, dz])


class MuJoCoTaskEnv:
    """One physical result per seed. All roles use identical resets and scoring."""

    def __init__(self, spec: UnifiedTaskSpec):
        if mujoco.__version__ != "3.3.6":
            raise RuntimeError("Requires MuJoCo 3.3.6")
        if spec.source == "ruabench_catalog":
            raise ValueError("Catalogue entries require an explicit physical mapping")
        self.spec = spec
        p = spec.params
        self.fault = dyn.DynamicFault(p.get("camera_bias_xy_m", (0., 0.)), p.get("extra_gripper_delay_s", 0.),
                                      p.get("belt_accel_m_s2", 0.))
        self.speed = p.get("belt_speed_m_s", .07)

    def _fixture(self, seed):
        p = self.spec.params
        rng = np.random.default_rng(seed)
        hole = p.get("hole_xy_m", (rng.uniform(.432, .497), rng.uniform(-.08, .08)))
        default = (0., 0.) if self.spec.domain_family == "assembly" else (.003, 0.)
        return PegHoleSpec(f"layout-{seed}", hole, p.get("pos_error_xy_m", default),
                           p.get("clearance_m", .0012), p.get("friction", .60),
                           p.get("tilt_rad", 0.), p.get("force_noise_std", .015))

    def _initial(self, oracle):
        body = RobotBodyModel(contact_force_limit_n=self.spec.safe_peak_force_n)
        if oracle:
            body = RobotBodyModel(self.fault.camera_bias_xy_m, self.fault.extra_gripper_delay_s,
                                  self.spec.safe_peak_force_n)
        keys = BLIND_KEYS if self.spec.params.get("missing_force") else OBS_KEYS
        return Skill(body, ContactSkill(keys), ConveyorSkill(body.dynamic_params()), motion=oracle)

    def _trial(self, skill, seed, teacher):
        if self.spec.domain_family == "moving_grasp":
            trial = asdict(dyn._rollout(self.fault, self.speed, seed, skill.conveyor.params,
                                        probe=False, monitor=True, privileged=teacher is not None))
            trial["peak_force_n"] = trial.pop("peak_contact_force_n")
            return trial
        fixture = self._fixture(seed)
        if self.spec.domain_family == "assembly":
            scene = DynamicPickAndInsert(seed, self.speed, self.fault, fixture)
            trial = asdict(scene.rollout(motion=skill.motion, body=skill.body,
                                         contact_skill=skill.contact, teacher=teacher,
                                         track_curvature=skill.conveyor.params.get("track_curvature", False)))
            trial["insert_peak_force_n"] = trial["peak_force_n"]
            trial["peak_force_n"] = max(trial["pick_peak_force_n"], trial["peak_force_n"] or 0)
            return trial
        env = PegInHoleEnv(fixture, seed=seed, allow_privileged=teacher is not None)
        controller = copy.copy(skill.contact.policy)
        obs = env.student_obs()
        while not env.done:
            if teacher is not None:
                action = teacher(env, obs)
            else:
                corrected = skill.body.correct_peg_obs(obs)
                action = controller({k: corrected[k] for k in skill.contact.keys})
            obs = env.step(action)
        return asdict(env.result())

    def iter_trials(self, policy: str | Skill, *, trials: int):
        """Stream completed trials so a later physics exception cannot erase evidence."""
        if type(trials) is not int or trials < 1:
            raise ValueError("Expected a positive trial count")
        if isinstance(policy, Skill):
            skill, teacher = policy, None
        elif policy in ("v0", "oracle"):
            skill = self._initial(policy == "oracle")
            teacher = _align_then_insert if policy == "oracle" else None
        else:
            raise ValueError("Expected v0, oracle or an independently adapted skill")
        for i in range(trials):
            seed = self.spec.params.get("seed", 0) + i
            trial = self._trial(skill, seed, teacher)
            trial["safe_success"] = trial["success"] and trial["peak_force_n"] <= self.spec.safe_peak_force_n
            yield dict(trial, seed=seed)

    def run(self, policy: str | Skill, *, trials: int = 3) -> tuple[dict, ...]:
        return tuple(self.iter_trials(policy, trials=trials))
