"""Closed learning-tool messages and immutable, branch-aware simulation history."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from sys import float_info
from types import MappingProxyType

from .contracts import _Message, _count, _digest, _number, _text


_CONTROL_MODES = ("pure_code", "code_residual", "il_skill", "rl_skill")
_TEACHER_KINDS = (
    "geometric_controller",
    "privileged_sim",
    "sim_branch_search",
    "rl_teacher",
    "human",
)
_OUTPUT_TYPES = ("action_target", "residual_delta", "recovery_branch")
_TOOLS = (
    "probe_cross_timing",
    "probe_static_offset",
    "calibrate_spatial_bias",
    "identify_timing_model",
    "expand_observations",
    "sim_branch_search",
    "modify_code",
    "calibrate_params",
    "train_residual_bc",
    "train_residual_dagger",
    "train_residual_rl",
    "check_realizability",
    "evaluate_skill",
    "rollback",
    "identify_body",
    "reuse_contact",
    "reuse_motion",
    "fit_visual_motion",
    "track_curvature",
    "enable_wrench",
    "fit_compliant_search",
)


def _choice(value, choices):
    if type(value) is not str or value not in choices:
        raise ValueError(f"Expected one of {choices}")


def _strings(items) -> tuple[str, ...]:
    # Empty preconditions and empty diagnostic hints are meaningful.
    if type(items) not in (list, tuple):
        raise ValueError("Expected an array of strings")
    return tuple(_text(item, 1024) for item in items)


@dataclass(frozen=True, slots=True)
class SkillTuple(_Message):
    """A skill description. The weights path is a reference and is never opened here."""

    skill_id: str
    version: int
    control_mode: str
    code_sha256: str
    weights_path: str | None
    params: Mapping[str, float] = field(hash=False)
    preconditions: tuple[str, ...]
    verifier_id: str
    observation_keys: tuple[str, ...]

    def __post_init__(self):
        _text(self.skill_id)
        _count(self.version)
        _choice(self.control_mode, _CONTROL_MODES)
        _digest(self.code_sha256)
        if self.weights_path is not None:
            _text(self.weights_path, 4096)
        if not isinstance(self.params, Mapping):
            raise ValueError("Expected a parameter mapping")
        params = dict(self.params)
        for name, value in params.items():
            _text(name)
            _number(value, -float_info.max, float_info.max)
        object.__setattr__(self, "params", MappingProxyType(params))
        object.__setattr__(self, "preconditions", _strings(self.preconditions))
        _text(self.verifier_id)
        object.__setattr__(self, "observation_keys", _strings(self.observation_keys))

    def to_dict(self) -> dict:
        data = _Message.to_dict(self)
        data["params"] = dict(self.params)
        return data


@dataclass(frozen=True, slots=True)
class TeacherSpec(_Message):
    teacher_kind: str
    uses_privileged_state: bool
    output_type: str
    disabled_during_eval: bool = True

    def __post_init__(self):
        _choice(self.teacher_kind, _TEACHER_KINDS)
        if type(self.uses_privileged_state) is not bool:
            raise ValueError("Expected a boolean privilege flag")
        _choice(self.output_type, _OUTPUT_TYPES)
        if self.disabled_during_eval is not True:
            raise ValueError("Teacher must be disabled during evaluation")


@dataclass(frozen=True, slots=True)
class LearningToolSpec(_Message):
    tool_name: str
    preconditions: tuple[str, ...]
    estimated_budget: int

    def __post_init__(self):
        _choice(self.tool_name, _TOOLS)
        object.__setattr__(self, "preconditions", _strings(self.preconditions))
        _count(self.estimated_budget)


@dataclass(frozen=True, slots=True)
class LearningDecision(_Message):
    """The decision ID names its output skill. Budgets count simulation steps."""

    decision_id: str
    parent_skill_id: str | None
    tool_name: str
    teacher_kind: str | None
    rationale: str
    observation_keys: tuple[str, ...]
    budget_cap: int

    def __post_init__(self):
        _text(self.decision_id)
        if self.parent_skill_id is not None:
            _text(self.parent_skill_id)
            if self.parent_skill_id == self.decision_id:
                raise ValueError("A decision cannot be its own parent")
        _choice(self.tool_name, _TOOLS)
        if self.teacher_kind is not None:
            _choice(self.teacher_kind, _TEACHER_KINDS)
        _text(self.rationale, 2048)
        object.__setattr__(self, "observation_keys", _strings(self.observation_keys))
        _count(self.budget_cap)


@dataclass(frozen=True, slots=True)
class RealizabilityCheck(_Message):
    teacher_sr: float
    student_sr: float
    sr_gap: float
    student_action_std: float
    realizable: bool
    missing_observability_hints: tuple[str, ...]

    def __post_init__(self):
        _number(self.teacher_sr)
        _number(self.student_sr)
        _number(self.sr_gap, -1, 1)
        if not math.isclose(self.sr_gap, self.teacher_sr - self.student_sr, abs_tol=1e-9):
            raise ValueError("Expected teacher_sr minus student_sr")
        _number(self.student_action_std, 0, float_info.max)
        if type(self.realizable) is not bool:
            raise ValueError("Expected a boolean realizability verdict")
        hints = _strings(self.missing_observability_hints)
        object.__setattr__(self, "missing_observability_hints", hints)


@dataclass(frozen=True, slots=True)
class SkillEvaluation(_Message):
    sr_with_teacher: float
    sr_independent: float
    teacher_intervention_rate: float
    mean_insertion_depth_m: float
    mean_peak_force_n: float
    mean_steps: float
    regression_passed: bool
    n_trials: int

    def __post_init__(self):
        for rate in (self.sr_with_teacher, self.sr_independent, self.teacher_intervention_rate):
            _number(rate)
        for mean in (self.mean_insertion_depth_m, self.mean_peak_force_n, self.mean_steps):
            _number(mean, 0, float_info.max)
        if type(self.regression_passed) is not bool:
            raise ValueError("Expected a boolean regression verdict")
        if not _count(self.n_trials):
            raise ValueError("Evaluation requires at least one trial")


@dataclass(frozen=True, slots=True)
class _HistoryEntry(_Message):
    decision: LearningDecision
    evaluation: SkillEvaluation
    realizability_check: RealizabilityCheck | None
    budget_spent: int

    def __post_init__(self):
        self._field("decision", LearningDecision)
        self._field("evaluation", SkillEvaluation)
        if self.realizability_check is not None:
            self._field("realizability_check", RealizabilityCheck)
        if _count(self.budget_spent) > self.decision.budget_cap:
            raise ValueError("Simulation steps exceed the decision budget")


def _unique_object(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON fields")
    return data


@dataclass(frozen=True, slots=True)
class ImprovementHistory(_Message):
    """Append-only records. A non-root decision must reference an earlier result."""

    entries: tuple[_HistoryEntry, ...] = ()

    def __post_init__(self):
        if type(self.entries) not in (list, tuple):
            raise ValueError("Expected an array of history entries")
        entries = tuple(
            raw if type(raw) is _HistoryEntry else _HistoryEntry.from_dict(raw) for raw in self.entries
        )
        known = set()
        for entry in entries:
            decision = entry.decision
            if decision.decision_id in known:
                raise ValueError("Duplicate decision ID")
            if decision.parent_skill_id is not None and decision.parent_skill_id not in known:
                raise ValueError("Unknown parent skill ID")
            known.add(decision.decision_id)
        object.__setattr__(self, "entries", entries)

    def append(
        self,
        decision: LearningDecision,
        evaluation: SkillEvaluation,
        realizability_check: RealizabilityCheck | None,
        budget_spent: int,
    ) -> ImprovementHistory:
        entry = _HistoryEntry(decision, evaluation, realizability_check, budget_spent)
        return ImprovementHistory((*self.entries, entry))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False, sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, data: str) -> ImprovementHistory:
        if type(data) is not str:
            raise ValueError("Expected a JSON string")
        return cls.from_dict(json.loads(data, object_pairs_hook=_unique_object))

    def summary_by_tool(self) -> dict[str, dict[str, int | float]]:
        """Pool independent SR gains over each tool's actual simulation steps.

        Roots establish a baseline with no gain. Branches compare to their parent
        even if a sibling was evaluated more recently. Zero cost earns no rate.
        """
        scores = {}
        summary = {}
        for entry in self.entries:
            decision = entry.decision
            score = entry.evaluation.sr_independent
            parent = decision.parent_skill_id
            gain = 0.0 if parent is None else score - scores[parent]
            scores[decision.decision_id] = score
            row = summary.setdefault(decision.tool_name, {"count": 0, "budget_spent": 0, "sr_gain": 0.0})
            row["count"] += 1
            row["budget_spent"] += entry.budget_spent
            row["sr_gain"] += gain
        for row in summary.values():
            spent = row["budget_spent"]
            row["gain_per_1000_steps"] = 1000 * row["sr_gain"] / spent if spent else 0.0
        return summary
