"""T0-owned learning transactions. Proposals name a tool, never its arguments."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path

from .contracts import BudgetLedger
from .hidden_fault_suite import HiddenTask
from .toolbox import (ImprovementHistory, LearningDecision, LearningToolSpec,
                      RealizabilityCheck, SkillEvaluation, SkillTuple)


_DYNAMIC = {
    "probe_static_offset": "Measure closure error at rest",
    "probe_cross_timing": "Compare closure at rest and in motion",
    "calibrate_spatial_bias": "Fit a position correction at rest",
    "identify_timing_model": "Fit a velocity-dependent lead from four trials",
}
_CONTACT = {
    "check_realizability": "Compare teacher and student on the active inputs",
    "expand_observations": "After a failed check, enable wrench, history and velocity",
    "calibrate_params": "Select compliant search parameters on training layouts",
    "train_residual_bc": "Distill demonstrations on the current inputs",
    "train_residual_dagger": "Aggregate labels on student states, bootstrap BC if needed",
    "train_residual_rl": "Optimize reward with paired perturbations",
    "sim_branch_search": "Fit recovery from simulated branches with contact feedback",
}
_PROBES = {"probe_static_offset", "probe_cross_timing", "check_realizability"}
_TEACHERS = {"check_realizability": "privileged_sim", "train_residual_bc": "privileged_sim",
             "train_residual_dagger": "privileged_sim", "sim_branch_search": "sim_branch_search"}
_METRICS = ("sr", "mean_peak_force_n", "max_peak_force_n", "overload_rate", "mean_depth_m", "jam_rate", "mean_steps",
            "mean_score", "observed_speed_m_s", "closure_error_mm", "n_trials")


@dataclass(frozen=True)
class Budget:
    """Keep physical ticks and tool calls distinct from the Phase 1 ledger units."""

    steps: int
    calls: int
    ledger: BudgetLedger

    @classmethod
    def new(cls, steps, calls):
        return cls(steps, calls, BudgetLedger(steps, calls, calls, (calls + 1) * 610_000))

    def debit(self, name, steps, episodes):
        call = int(name != "evaluate_skill")
        if not 0 < steps <= self.steps or self.calls < call:
            raise ValueError("Insufficient simulation or tool budget")
        diagnostic = int(name in _PROBES)
        ledger = self.ledger.debit(episodes=episodes, code_edits=call - diagnostic,
                                  diagnostic_experiments=diagnostic)
        return Budget(self.steps - steps, self.calls - call, ledger)

    def to_dict(self):
        return {"steps": self.steps, "calls": self.calls, **self.ledger.to_dict()}


def _metrics(row):
    return {key: row[key] for key in _METRICS if key in row}


def _skill(skill, version):
    kind = skill.kind
    mode = "pure_code" if kind in ("geometric", "spiral", "predictor") else "code_residual"
    code = Path(__file__).with_name("dynamic_tools.py" if kind == "predictor" else "contact_tools.py")
    return SkillTuple(f"v{version}", version, mode, sha256(code.read_bytes()).hexdigest(),
                      None, skill.params, (), "independent", skill.keys)


class ToolExecutor:
    """One task and one arm. The scoring layouts are never used here."""

    def __init__(self, task: HiddenTask, budget_steps: int, max_calls: int):
        self.task = task
        self.env = task.adaptation
        self.remaining = self.limit = Budget.new(budget_steps, max_calls)
        self.history = ImprovementHistory()
        self.probes = {}
        self.log = []
        self.parents = []
        self.snapshots = {}
        self.skill = self.env.initial()
        self.version = None
        self.metrics = {}
        self._execute("evaluate_skill", "Measure unassisted starting performance",
                      self.env.bound("evaluate_skill", self.skill))
        self.initial = self.metrics

    def available_tools(self) -> dict[str, LearningToolSpec]:
        if not self.remaining.calls:
            return {}
        dynamic = self.task.domain_family == "dynamic_grasp"
        choices = dict(_DYNAMIC if dynamic else _CONTACT)
        if not dynamic:
            if "fz" not in self.skill.keys:
                choices.pop("sim_branch_search")
            if ("fz" in self.skill.keys
                    or self.probes.get("check_realizability", {}).get("realizable") is not False):
                choices.pop("expand_observations")
        if self.parents:
            choices["rollback"] = "Restore the last accepted parent"
        tools = {}
        for name, description in choices.items():
            bound = self.env.bound("evaluate_skill" if name == "rollback" else name, self.skill)
            if bound <= self.remaining.steps:
                tools[name] = LearningToolSpec(name, (description,), bound)
        return tools

    def public_state(self):
        state = {
            "task_id": self.task.task_id,
            "domain_family": self.task.domain_family,
            "initial_metrics": self.initial,
            "current_metrics": self.metrics,
            "probe_results": self.probes,
            "tried_tools": [e.decision.tool_name for e in self.history.entries[1:]],
            "active_observation_keys": self.skill.keys,
            "skill": self.version.to_dict(),
            "remaining_budget": self.remaining.to_dict(),
            "available_tools": [s.to_dict() for s in self.available_tools().values()],
            "history_summary": self.history.summary_by_tool(),
        }
        return json.loads(json.dumps(state, allow_nan=False))

    def execute(self, tool: str, rationale: str):
        if type(tool) is not str or tool not in (allowed := self.available_tools()):
            raise ValueError("Unavailable or unaffordable learning tool")
        return self._execute(tool, rationale, allowed[tool].estimated_budget)

    def _execute(self, name, rationale, bound):
        if bound > self.remaining.steps:
            raise ValueError("Insufficient budget even for initial evaluation")
        i = len(self.history.entries)
        parent = self.version.skill_id if self.version else None
        decision = LearningDecision(f"v{i}", parent, name, _TEACHERS.get(name), rationale,
                                    self.skill.keys, bound)
        candidate, training_steps, evidence = self.skill, 0, {}
        if name == "rollback":
            candidate = self.parents[-1]
        elif name != "evaluate_skill":
            candidate, training_steps, evidence = self.env.apply(name, self.skill)
        episodes = evidence.pop("training_episodes", 0)
        check = None
        if name == "check_realizability":
            check = RealizabilityCheck.from_dict(evidence["realizability_check"])
            self.probes[name] = check.to_dict()
        if self.task.domain_family == "dynamic_grasp" and evidence:
            self.probes[name] = evidence
        # A diagnostic never installs its temporary student. The earlier
        # independent result still describes the unchanged incumbent exactly.
        validation_steps = 0
        if name in _PROBES:
            metrics = self.metrics
        else:
            row = self.env.evaluate(candidate)
            metrics = _metrics(row)
            validation_steps = row["steps"]
            episodes += row["n_trials"]
        spent = training_steps + validation_steps
        remaining = self.remaining.debit(name, spent, episodes)
        sr = metrics["sr"]
        accepted = (not i or name == "rollback" or sr > self.metrics["sr"] or
                    (sr == self.metrics["sr"] and
                     (name == "expand_observations" or metrics.get("mean_peak_force_n", 0)
                      <= self.metrics.get("mean_peak_force_n", 0))))
        evaluation = SkillEvaluation(
            check.teacher_sr if check else sr, sr, evidence.get("teacher", {}).get("intervention_rate", 0.0),
            metrics.get("mean_depth_m", 0.0), metrics.get("mean_peak_force_n", 0.0),
            metrics["mean_steps"], accepted, metrics["n_trials"],
        )
        if name == "expand_observations":
            decision = replace(decision, observation_keys=candidate.keys)
        self.history = self.history.append(decision, evaluation, check, spent)
        self.remaining = remaining
        if accepted and name not in _PROBES:
            if name == "rollback":
                self.parents.pop()
            elif i:
                self.parents.append(self.skill)
            self.skill, self.metrics = candidate, metrics
            self.version = _skill(candidate, i)
            self.snapshots[self.version.skill_id] = candidate
        self.log.append({
            "id": decision.decision_id, "active": self.version.skill_id, "episodes": episodes,
            "training_steps": training_steps, "validation_steps": validation_steps,
            "steps_so_far": self.limit.steps - remaining.steps,
            "metrics": metrics, "evidence": dict(self.probes.get(name, {})),
            "active_skill": self.version.to_dict(),
            "training": evidence.get("training", []),
            "branch_steps": evidence.get("branch_steps", 0),
        })
        return self.history.entries[-1]
