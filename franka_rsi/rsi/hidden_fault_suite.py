"""Private experiment fixtures. Only detached summaries may leave the host."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
from statistics import mean

from . import dynamic_tools as dyn
from .contact_tools import ContactTask

meta_train_tasks = ("T1", "T2", "T3", "T4", "T6")
meta_test_tasks = ("T5", "T7_contact", "T7_dynamic")
ALL_TASKS = meta_train_tasks + meta_test_tasks
SEED = 3401

_CONVEYOR = {
    "T1": (dyn.DynamicFault((0.007, -0.045)), (0.080, 0.084), (0.081, 0.083, 0.085)),
    "T2": (dyn.DynamicFault(extra_gripper_delay_s=0.55), (0.086, 0.090), (0.087, 0.089, 0.091)),
    "T7_dynamic": (dyn.DynamicFault((0.007, -0.045), 0.55), (0.0925, 0.0965), (0.0935, 0.0955, 0.0975)),
}
_PROBES = {
    "probe_static_offset": (0.0,),
    "probe_cross_timing": (0.0, dyn.PROBE_SPEEDS_M_S[-1]),
    "calibrate_spatial_bias": (0.0,),
    "identify_timing_model": dyn.PROBE_SPEEDS_M_S,
}


@dataclass(frozen=True)
class ConveyorSkill:
    params: dict[str, float]
    keys = ("objects", "captured_sim_time_s", "sim_time_s", "gripper_width_m")
    kind = "predictor"


@dataclass(frozen=True)
class ConveyorTask:
    fault: dyn.DynamicFault
    validation: tuple[float, ...]
    seed: int

    def initial(self):
        return ConveyorSkill({})

    def bound(self, tool, skill):
        score = 0 if tool.startswith("probe_") else len(self.validation) * dyn.EVAL_MAX_STEPS
        return score + len(_PROBES.get(tool, ())) * dyn.PROBE_MAX_STEPS

    def apply(self, tool, skill):
        probes = [dyn.dynamic_probe(self.fault, v, seed=self.seed, params=skill.params)
                  for v in _PROBES[tool]]
        static = probes[0]
        evidence = {
            "training_episodes": len(probes),
            "static_error_mm": 1000 * math.hypot(static.error_x_m, static.error_y_m),
            "observed_speed_m_s": [p.velocity_m_s for p in probes],
            "closure_error_mm": [[1000 * p.error_x_m, 1000 * p.error_y_m] for p in probes],
        }
        if len(probes) > 1:
            evidence["motion_difference_mm"] = 1000 * abs(probes[-1].error_y_m - static.error_y_m)
        if tool == "calibrate_spatial_bias":
            skill = ConveyorSkill(dyn.calibrate_spatial_bias(static, skill.params))
        elif tool == "identify_timing_model":
            skill = ConveyorSkill(dyn.identify_timing_model(probes, skill.params))
        return skill, sum(p.steps for p in probes), evidence

    def evaluate(self, skill):
        trials = [dyn.evaluate_dynamic(self.fault, v, seed=self.seed + i + 1, params=skill.params)
                  for i, v in enumerate(self.validation)]
        return {
            "n_trials": len(trials),
            "sr": mean(float(t.success) for t in trials),
            "mean_steps": mean(t.steps for t in trials),
            "steps": sum(t.steps for t in trials),
            "mean_score": mean(t.score for t in trials),
            "observed_speed_m_s": mean(t.velocity_m_s for t in trials),
            "closure_error_mm": [[1000 * t.error_x_m, 1000 * t.error_y_m] for t in trials
                                 if t.error_x_m is not None and t.error_y_m is not None],
        }


@dataclass(frozen=True)
class HiddenTask:
    task_id: str
    domain_family: str
    adaptation: ConveyorTask | ContactTask
    scoring: ConveyorTask | ContactTask

    def forbidden_literals(self):
        """The verifier owns this deny list. Never put it in a prompt or error."""
        values = {self.task_id}
        for task in (self.adaptation, self.scoring):
            if isinstance(task, ConveyorTask):
                f = task.fault
                values.update((*f.camera_bias_xy_m, f.extra_gripper_delay_s, f.belt_accel_m_s2,
                               *task.validation))
            else:
                for spec in task.train + task.validation + task.probe:
                    values.update((*spec.pos_error_xy_m, spec.clearance_m, spec.friction, spec.tilt_rad))
        return {v for v in values if v not in (0, 1)}


def make_task(name: str) -> HiddenTask:
    """Adapt, validate, and finally score on separate physical layouts."""
    index = ALL_TASKS.index(name)
    opaque_id = "case-" + sha256(f"exp34:{SEED}:{index}".encode()).hexdigest()[:16]
    if name in _CONVEYOR:
        fault, monitor, final = _CONVEYOR[name]
        seed = SEED + 100 * index + 17
        return HiddenTask(opaque_id, "dynamic_grasp", ConveyorTask(fault, monitor, seed),
                          ConveyorTask(fault, final, seed + 50))
    adaptation_seed = SEED if name in meta_train_tasks else 3701
    return HiddenTask(opaque_id, "contact_insert", ContactTask(name, adaptation_seed),
                      ContactTask(name, adaptation_seed + 2))
