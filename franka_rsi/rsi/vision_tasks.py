"""Private V4 fixtures and budgeted physical transactions. No policy imports this module."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace
import math
from statistics import mean

from franka_rsi.sim.peg_in_hole_env import MAX_STEPS

from . import dynamic_tools as dyn
from . import peg_in_hole_tools as peg
from .body_memory import KnowledgeScope, RobotBodyModel, ScopedMemoryStore, estimate_body
from .compositional_assembly import DynamicPickAndInsert
from .contact_tools import ContactSkill, ContactTask
from .hidden_fault_suite import ConveyorSkill, ConveyorTask
from .tool_executor import Budget, _CONTACT, _DYNAMIC


@dataclass(frozen=True)
class Case:
    name: str
    family: str
    seed: int
    profile: str = "T3"
    fault: dyn.DynamicFault = dyn.DynamicFault()
    speed: float = 0.0

    def speeds(self, audit):
        return tuple(self.speed + x for x in ((-0.001, 0.001, 0.003, 0.005) if audit else (0, 0.002)))


WAVE1 = (
    Case("offset_train", "moving_grasp", 40100, fault=dyn.DynamicFault((0.0062, -0.046)), speed=0.079),
    Case("lag_train", "moving_grasp", 40200, fault=dyn.DynamicFault(extra_gripper_delay_s=0.535), speed=0.0865),
    Case("rim_train", "insertion", 40300),
)
WAVE2 = (
    Case("wrench_train", "insertion", 41100, "T7_contact"),
    Case("extrinsic_train", "shared_vision", 41200, fault=dyn.DynamicFault((-0.0043, 0.0034))),
    Case("coupled_train", "moving_grasp", 41300, fault=dyn.DynamicFault((0.0065, -0.043), 0.51), speed=0.091),
    Case("chain_train", "assembly", 41400, "T5", dyn.DynamicFault((0.0064, -0.044), 0.49), 0.064),
)
DAY7 = (
    Case("strict_contact", "insertion", 47100, "T7_contact"),
    Case("body_transfer", "shared_vision", 47200, fault=dyn.DynamicFault((0.0037, 0.0046))),
    Case("combined_motion", "moving_grasp", 47300, fault=dyn.DynamicFault((-0.0067, -0.047), 0.575), speed=0.0945),
    Case("DynamicPickAndInsert", "assembly", 47400, "T5", dyn.DynamicFault((-0.0061, -0.042), 0.525), 0.071),
)
DEMO = Case("composition_demo", "assembly", 42000, "T5", dyn.DynamicFault((0.007, -0.045), 0.55), 0.06)


def forbidden_literals():
    values = set()
    for case in WAVE1 + WAVE2 + DAY7 + (DEMO,):
        values.update((case.name, case.seed, *case.fault.camera_bias_xy_m, case.fault.extra_gripper_delay_s))
        for audit in (False, True):
            values.update(case.speeds(audit))
            task = _contact_task(case, audit, None)
            for spec in task.train + task.validation + task.probe:
                values.update((spec.layout_id, *spec.pos_error_xy_m, *spec.hole_xy_m,
                               spec.clearance_m, spec.friction, spec.tilt_rad))
    return tuple(values - {0, 1})


def _contact_task(case, audit, limit):
    task = ContactTask(case.profile, case.seed + (50 if audit else 0), n_train=6,
                       n_val=6 if audit else 3, safe_peak_force_n=limit)
    if case.family == "shared_vision":
        task.validation = tuple(replace(s, pos_error_xy_m=case.fault.camera_bias_xy_m)
                                for s in task.validation)
    return task


def summarize_trials(trials, limit):
    """Missing peaks denote an episode without insertion, never a measured zero."""
    peaks = [t["peak_force_n"] for t in trials if t.get("peak_force_n") is not None]
    if any(t["success"] and "peak_force_n" in t and t["peak_force_n"] is None for t in trials):
        raise ValueError("Successful insertion without a peak measurement")
    if not trials or not all(math.isfinite(f) and f >= 0 for f in peaks):
        raise ValueError("Missing trials or invalid physical peak")
    hits = sum(t["success"] for t in trials)
    safe = sum(t["success"] and (t.get("peak_force_n") is None or t["peak_force_n"] <= limit)
               for t in trials)
    n = len(trials)
    result = dict(n_trials=n, sr=hits / n, safe_sr=safe / n, safe_peak_force_n=limit,
                  steps=sum(t["steps"] for t in trials), insertions=0 if "velocity_m_s" in trials[0] else len(peaks),
                  mean_peak_force_n=mean(peaks) if peaks else None,
                  max_peak_force_n=max(peaks, default=None),
                  overload_rate=sum(p > limit for p in peaks) / len(peaks) if peaks else None)
    if "lifted" in trials[0]:
        result["insertions"] = sum(t.get("insert_steps", 0) > 0 for t in trials)
        lifts = sum(t["lifted"] for t in trials)
        result.update(lifted=lifts, stage1_sr=lifts / n, stage2_sr=hits / lifts if lifts else None)
    return result


def utility(metrics):
    """A successful over-limit strike has negative utility even before the peak penalty."""
    peak = metrics["max_peak_force_n"] or 0.0
    excess = max(0, peak / metrics["safe_peak_force_n"] - 1)
    return (0.25 * metrics["sr"] + 0.75 * metrics["safe_sr"]
            - 0.5 * (metrics["overload_rate"] or 0) - 0.25 * excess)


@dataclass(frozen=True)
class Skill:
    body: RobotBodyModel
    contact: ContactSkill
    conveyor: ConveyorSkill
    motion: bool = False


def evaluate(case, skill, *, audit, monitor=False):
    """Independent actors receive student observations only. Always restart the controller."""
    limit = skill.body.contact_force_limit_n
    seed = case.seed + (50 if audit else 0)
    if case.family == "moving_grasp":
        trials = [asdict(dyn.evaluate_dynamic(case.fault, v, seed=seed+i+1, params=skill.conveyor.params,
                                              monitor=monitor))
                  for i, v in enumerate(case.speeds(audit))]
        if monitor:
            for trial in trials:
                trial["peak_force_n"] = trial.pop("peak_contact_force_n")
    elif case.family == "assembly":
        trials = [asdict(DynamicPickAndInsert(seed=seed+i+1, speed_m_s=v, fault=case.fault).rollout(
            motion=skill.motion, body=skill.body, contact_skill=skill.contact, monitor=monitor,
            track_curvature=skill.conveyor.params.get("track_curvature", False)))
            for i, v in enumerate(case.speeds(audit))]
        if monitor:
            for trial in trials:
                trial["insert_peak_force_n"] = trial["peak_force_n"]
                trial["peak_force_n"] = max(trial["pick_peak_force_n"], trial["peak_force_n"] or 0)
                trial["safe_success"] = trial["success"] and trial["peak_force_n"] <= limit
    else:
        task = _contact_task(case, audit, limit)
        trials = []
        for spec in task.validation:
            policy = copy.copy(skill.contact.policy)

            def act(obs):
                return policy(skill.body.correct_peg_obs(obs))

            trial = peg._rollout(spec, act, blind=skill.contact.blind)
            if trial.interventions:
                raise ValueError("Teacher intervention during independent evaluation")
            trials.append(asdict(trial.result))
    return dict(**summarize_trials(trials, limit), trials=trials)


def _teacher_steps(evidence):
    return sum(row.get("interventions", 0) for row in evidence.get("training", [])) + (
        evidence.get("teacher", {}).get("interventions", 0))


def day5(limit):
    """Acquire a single local skill before the comparison, shared by every arm."""
    local = _contact_task(DEMO, False, limit)
    skill, steps, evidence = local.apply("train_residual_dagger", local.initial())
    initial = Skill(RobotBodyModel(contact_force_limit_n=limit), local.initial(), ConveyorSkill({}))
    measured, calibration = estimate_body(DEMO.fault, seed=DEMO.seed)
    store = ScopedMemoryStore()
    store.append(KnowledgeScope.BODY, "panda", replace(measured, contact_force_limit_n=limit))
    store.freeze()
    reused = replace(initial, contact=skill, motion=True, body=store.read(KnowledgeScope.BODY, "panda"))
    return skill, {
        "contact_pretraining_steps": steps, "teacher_steps": _teacher_steps(evidence),
        "training": evidence["training"],
        "body_calibration_steps": calibration, "body": reused.body.to_dict(),
        "end_to_end_training_steps": 0, "baseline": evaluate(DEMO, initial, audit=True),
        "composed": evaluate(DEMO, reused, audit=True),
    }


_REUSE = {
    "identify_body": "Estimate shared extrinsics and closure latency from conveyor probes",
    "reuse_motion": "Enable camera-based velocity extrapolation to jaw closure",
    "reuse_contact": "Attach the previously trained compliant wrench residual",
}


class Session:
    """One fresh sandbox-facing task. Scoring layouts are never used for decisions."""

    def __init__(self, case, limit, budget, library, *, on_validation=None):
        self.case, self.library = case, library
        self.on_validation = on_validation
        self.budget = budget
        self.remaining = Budget.new(**budget)
        self.local = _contact_task(case, False, limit)
        self.conveyor = ConveyorTask(case.fault, case.speeds(False), case.seed)
        self.skill = Skill(RobotBodyModel(contact_force_limit_n=limit), self.local.initial(),
                           self.conveyor.initial())
        self.trace, self.snapshots, self.probes = [], {}, {}
        self.active = 0
        self.execute("evaluate_skill", "Initial unassisted validation")

    @property
    def metrics(self):
        return self.trace[self.active]["metrics"]

    def bound(self, name):
        if self.case.family == "moving_grasp":
            return self.conveyor.bound(name, self.skill.conveyor)
        if self.case.family == "assembly":
            validation = len(self.case.speeds(False)) * (dyn.EVAL_MAX_STEPS + MAX_STEPS)
        else:
            validation = MAX_STEPS * len(self.local.validation)
        if name in _REUSE:
            return validation + (len(dyn.PROBE_SPEEDS_M_S) * dyn.PROBE_MAX_STEPS
                                 if name == "identify_body" else 0)
        if name == "evaluate_skill":
            return validation
        return self.local.bound(name, self.skill.contact)

    def tools(self):
        if not self.remaining.calls:
            return {}
        if self.case.family == "moving_grasp":
            choices = {k: _DYNAMIC[k] for k in ("identify_timing_model", "calibrate_spatial_bias")}
        elif self.case.family == "assembly":
            choices = _REUSE.copy()
        else:
            choices = {k: _CONTACT[k] for k in ("train_residual_bc", "calibrate_params")}
            if self.case.family == "shared_vision":
                choices["identify_body"] = _REUSE["identify_body"]
            if self.skill.contact.blind:
                choices["check_realizability"] = _CONTACT["check_realizability"]
                if self.probes.get("check_realizability", {}).get("realizable") is False:
                    choices["expand_observations"] = _CONTACT["expand_observations"]
            else:
                for key in ("train_residual_dagger", "sim_branch_search"):
                    choices[key] = _CONTACT[key] + ", force-limited compliant student"
        tried = {e["tool"] for e in self.trace}
        return {k: dict(tool_name=k, description=d, estimated_budget=self.bound(k))
                for k, d in choices.items() if k not in tried and self.bound(k) <= self.remaining.steps}

    def public_state(self):
        return dict(domain_family=self.case.family, current_metrics=self.metrics,
                    active_observation_keys=list(self.skill.conveyor.keys if self.case.family == "moving_grasp"
                                                 else self.skill.contact.keys),
                    available_tools=list(self.tools().values()), probe_results=self.probes.copy(),
                    tried_tools=[r["tool"] for r in self.trace[1:]],
                    remaining_budget={"steps": self.remaining.steps, "calls": self.remaining.calls})

    def _apply(self, name):
        s = self.skill
        if name == "evaluate_skill":
            return s, 0, {}
        if name == "identify_body":
            body, steps = estimate_body(self.case.fault, seed=self.case.seed)
            body = replace(body, contact_force_limit_n=s.body.contact_force_limit_n)
            return replace(s, body=body), steps, {"training_episodes": len(dyn.PROBE_SPEEDS_M_S)}
        if name == "reuse_contact":
            return replace(s, contact=self.library), 0, {}
        if name == "reuse_motion":
            return replace(s, motion=True), 0, {}
        if self.case.family == "moving_grasp":
            conveyor, steps, evidence = self.conveyor.apply(name, s.conveyor)
            return replace(s, conveyor=conveyor), steps, evidence
        contact, steps, evidence = self.local.apply(name, s.contact)
        return replace(s, contact=contact), steps, evidence

    def execute(self, tool, rationale, *, exploration=False):
        if self.trace and tool not in self.tools():
            raise ValueError("Unavailable or unaffordable learning tool")
        cap = self.bound(tool)
        if cap > self.remaining.steps:
            raise ValueError("Insufficient budget for validation")
        if self.on_validation is None:
            candidate, training, evidence = self._apply(tool)
        else:
            count = 0

            def observe(layout, result):
                nonlocal count
                self.on_validation(f"{tool}/training/{count}", [asdict(result)])
                count += 1

            with peg.training_audit(observe):
                candidate, training, evidence = self._apply(tool)
        diagnostic = tool == "check_realizability"
        if diagnostic:
            check = evidence["realizability_check"]
            self.probes[tool] = {k: check[k] for k in ("realizable", "sr_gap")}
            metrics, validation, episodes = self.metrics, 0, 0
        else:
            metrics = evaluate(self.case, candidate, audit=False, monitor=self.on_validation is not None)
            trials = metrics.pop("trials")
            if self.on_validation is not None:
                self.on_validation(tool, trials)
            validation, episodes = metrics["steps"], metrics["n_trials"]
        spent = training + validation
        if not 0 < spent <= cap:
            raise ValueError("Invalid physical cost")
        self.remaining = self.remaining.debit(tool, spent, episodes + evidence.get("training_episodes", 0))
        # Keep partial assembly components even before a lift enables testing the
        # next stage. The force gate still applies to the actual final system.
        index = len(self.trace)
        parent = self.active
        accepted = not diagnostic and (
            not index or self.case.family == "assembly" or tool == "expand_observations"
            or utility(metrics) >= utility(self.metrics))
        if accepted:
            self.active, self.skill = index, candidate
            self.snapshots[index] = candidate
        self.trace.append(dict(tool=tool, rationale=rationale, exploration=exploration,
                               parent=parent, active=self.active, accepted=accepted, metrics=metrics,
                               cap=cap, training_steps=training, validation_steps=validation,
                               teacher_steps=_teacher_steps(evidence), branch_steps=evidence.get("branch_steps", 0),
                               training=evidence.get("training", []),
                               steps_so_far=self.budget["steps"] - self.remaining.steps))
