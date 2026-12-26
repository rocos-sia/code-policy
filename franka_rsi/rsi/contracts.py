"""Closed messages for between-episode RSI. Only the trusted host may commit changes."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from hashlib import sha256
import json
import math
import re
from typing import Protocol

from franka_rsi.cerebellum.protocol import TimingMode


class EvolutionTier(str, Enum):
    T0 = "t0"
    LEVEL1 = "level1"
    LEVEL2 = "level2"
    LEVEL3 = "level3"


class InterventionKind(str, Enum):
    TIMING_MODE = "timing_mode"
    TARGET_SPEED = "target_speed"
    TARGET_DIRECTION = "target_direction"
    OBSERVATION_DELAY = "observation_delay"
    STATIONARY = "stationary"
    CLOSURE_LEAD = "closure_lead"
    GRIP_FORCE = "grip_force"


class TargetScope(str, Enum):
    GRIPPER_LATENCY = "body_model.gripper_latency"
    CAMERA_LATENCY = "body_model.camera_latency"
    PREDICTOR = "cerebellum.predictor"
    STATE_MACHINE = "cerebellum.state_machine"
    CONTACT_POLICY = "cerebellum.contact_policy"
    INPUT_FEATURES = "residual.input_features"


class RootCause(str, Enum):
    GRIPPER_LATENCY = "gripper_latency"
    CAMERA_LATENCY = "camera_latency"
    TIMING_LEAD_DEFICIT = "timing_lead_deficit"
    GEOMETRY_LOGIC_ERROR = "geometry_logic_error"
    BLOCKING_DECISION_OVERHEAD = "blocking_decision_overhead"
    CONTACT_SLIP = "contact_slip"
    FEATURE_GAP = "feature_gap"


class PatchKind(str, Enum):
    PARAMETER_UPDATE = "parameter_update"
    LOCAL_AST = "local_ast"
    STATE_MACHINE_REFACTOR = "state_machine_refactor"
    ATTACH_RESIDUAL = "attach_residual"


class MemoryArtifactKind(str, Enum):
    PHYSICAL_PARAMETER = "physical_parameter"
    DIAGNOSTIC_RULE = "diagnostic_rule"
    REGRESSION_CASE = "regression_case"
    FAILURE_PATTERN = "failure_pattern"


def _text(value, limit=128):
    if (
        type(value) is not str
        or not 1 <= len(value.encode("utf-8")) <= limit
        or not value.strip()
        or "\0" in value
    ):
        raise ValueError("Expected bounded, nonempty text")
    return value


def _count(value):
    # Integers that survive transport through IEEE-754 JSON clients exactly.
    if type(value) is not int or not 0 <= value < 2**53:
        raise ValueError("Expected a nonnegative safe integer")
    return value


def _number(value, lo=0, hi=1):
    if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
        raise ValueError(f"Expected a finite number in [{lo}, {hi}]")
    return float(value)


def _digest(value):
    if type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a SHA-256 digest")


def _wire(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, _Message):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_wire(v) for v in value]
    return value


class _Message:
    __slots__ = ()

    def to_dict(self) -> dict:
        return {f.name: _wire(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict):
        if (
            type(data) is not dict
            or any(type(key) is not str for key in data)
            or data.keys() != {f.name for f in fields(cls)}
        ):
            raise ValueError(f"Invalid {cls.__name__} fields")
        return cls(**data)

    # Constructors and wire decoding share validation, including nested records.
    def _field(self, name, schema):
        value = getattr(self, name)
        if type(value) is not schema:
            if issubclass(schema, Enum):
                if type(value) is not str:
                    raise ValueError(f"Invalid {name}")
                value = schema(value)
            else:
                value = schema.from_dict(value)
            object.__setattr__(self, name, value)

    def _items(self, name, schema, limit):
        items = getattr(self, name)
        if type(items) not in (tuple, list) or not 1 <= len(items) <= limit:
            raise ValueError(f"Invalid {name} length")
        if schema is str:
            values = tuple(_text(x, 1024) for x in items)
        else:
            values = tuple(x if type(x) is schema else schema.from_dict(x) for x in items)
        object.__setattr__(self, name, values)


@dataclass(frozen=True, slots=True)
class BudgetLedger(_Message):
    """Remaining allowances, or a cost/cap in the same four units. No refunds."""

    episodes: int
    code_edits: int
    diagnostic_experiments: int
    inference_ms: int

    def __post_init__(self):
        for field in fields(self):
            _count(getattr(self, field.name))

    def assert_within(self, limit: BudgetLedger) -> None:
        if type(limit) is not BudgetLedger:
            raise ValueError("Invalid budget limit")
        for field in fields(self):
            if getattr(self, field.name) > getattr(limit, field.name):
                raise ValueError(f"Budget exceeded or rolled back: {field.name}")

    def assert_successor(self, remaining: BudgetLedger) -> None:
        """Compare against the trusted current balance before accepting a checkpoint."""
        if type(remaining) is not BudgetLedger:
            raise ValueError("Invalid successor")
        remaining.assert_within(self)
        if (
            self.diagnostic_experiments - remaining.diagnostic_experiments
            > self.episodes - remaining.episodes
        ):
            raise ValueError("Every diagnostic experiment costs at least one episode")

    def debit(
        self,
        *,
        episodes: int = 0,
        code_edits: int = 0,
        diagnostic_experiments: int = 0,
        inference_ms: int = 0,
    ) -> BudgetLedger:
        cost = BudgetLedger(episodes, code_edits, diagnostic_experiments, inference_ms)
        cost.assert_within(self)
        remaining = BudgetLedger(*(getattr(self, f.name) - getattr(cost, f.name) for f in fields(self)))
        self.assert_successor(remaining)
        return remaining


@dataclass(frozen=True, slots=True)
class InterventionSpec(_Message):
    """One public control. Wire ranges are not authority to actuate hardware."""

    kind: InterventionKind
    value: str | float | None

    def __post_init__(self):
        self._field("kind", InterventionKind)
        kind, value = self.kind, self.value
        if kind is InterventionKind.TIMING_MODE:
            self._field("value", TimingMode)
        elif kind is InterventionKind.STATIONARY:
            if value is not None:
                raise ValueError("Stationary control takes no argument")
        elif kind is InterventionKind.TARGET_DIRECTION:
            if _number(value, -1, 1) not in (-1, 1):
                raise ValueError("Expected a direction sign")
        elif kind in (InterventionKind.TARGET_SPEED, InterventionKind.GRIP_FORCE):
            if _number(value, 0, 0.1 if kind is InterventionKind.TARGET_SPEED else 8) == 0:
                raise ValueError("Expected positive speed or force")
        elif kind is InterventionKind.OBSERVATION_DELAY:
            _number(value, 0, 2)
        elif kind is InterventionKind.CLOSURE_LEAD:
            _number(value, -0.5, 0.5)
        else:
            raise ValueError("Unsupported control")


@dataclass(frozen=True, slots=True)
class DiagnosticPlan(_Message):
    hypothesis: str
    interventions: tuple[InterventionSpec, ...]

    def __post_init__(self):
        _text(self.hypothesis, 1024)
        self._items("interventions", InterventionSpec, 2)
        if len(set(self.interventions)) != len(self.interventions):
            raise ValueError("Duplicate intervention")

    def assert_affordable(self, remaining: BudgetLedger) -> None:
        n = len(self.interventions)
        BudgetLedger(n, 0, n, 0).assert_within(remaining)


@dataclass(frozen=True, slots=True)
class TelemetrySummary(_Message):
    """Redacted training telemetry, signed on a fixed spatial axis."""

    trace_id: str
    phase: str
    signed_error_m: float | None
    observed_speed_m_s: float | None
    frame_age_s: float
    decision_latency_s: float
    lifted: bool
    released_stable: bool
    success: bool
    closure_delay_s: float | None
    slip_before_release: bool | None

    def __post_init__(self):
        _text(self.trace_id)
        _text(self.phase, 80)
        for value in (self.signed_error_m, self.observed_speed_m_s):
            if value is not None:
                _number(value, -10, 10)
        for value in (self.frame_age_s, self.decision_latency_s):
            _number(value, 0, 86400)
        if self.closure_delay_s is not None:
            _number(self.closure_delay_s, 0, 86400)
        if self.slip_before_release is not None and type(self.slip_before_release) is not bool:
            raise ValueError("Expected a boolean or unobserved slip")
        if any(type(x) is not bool for x in (self.lifted, self.released_stable, self.success)):
            raise ValueError("Expected boolean trial outcomes")


@dataclass(frozen=True, slots=True)
class DifferentialEvidence(_Message):
    baseline_id: str
    plan: DiagnosticPlan
    outcomes: tuple[TelemetrySummary, ...]

    def __post_init__(self):
        _text(self.baseline_id)
        self._field("plan", DiagnosticPlan)
        self._items("outcomes", TelemetrySummary, 2)
        ids = {self.baseline_id, *(trial.trace_id for trial in self.outcomes)}
        if len(self.outcomes) != len(self.plan.interventions) or len(ids) != 1 + len(self.outcomes):
            raise ValueError("Each intervention requires a distinct paired trial")


_CAUSE_SCOPE = {
    RootCause.GRIPPER_LATENCY: TargetScope.GRIPPER_LATENCY,
    RootCause.CAMERA_LATENCY: TargetScope.CAMERA_LATENCY,
    RootCause.TIMING_LEAD_DEFICIT: TargetScope.PREDICTOR,
    RootCause.GEOMETRY_LOGIC_ERROR: TargetScope.STATE_MACHINE,
    RootCause.BLOCKING_DECISION_OVERHEAD: TargetScope.STATE_MACHINE,
    RootCause.CONTACT_SLIP: TargetScope.CONTACT_POLICY,
    RootCause.FEATURE_GAP: TargetScope.INPUT_FEATURES,
}


@dataclass(frozen=True, slots=True)
class CausalDiagnosis(_Message):
    root_cause: RootCause
    confidence: float
    evidence_chain: tuple[str, ...]
    target_scope: TargetScope

    def __post_init__(self):
        self._field("root_cause", RootCause)
        self._field("target_scope", TargetScope)
        _number(self.confidence)
        self._items("evidence_chain", str, 16)
        if _CAUSE_SCOPE[self.root_cause] is not self.target_scope:
            raise ValueError("Scope does not match cause")


_PATCH_SCOPES = {
    PatchKind.PARAMETER_UPDATE: (TargetScope.GRIPPER_LATENCY, TargetScope.CAMERA_LATENCY),
    PatchKind.LOCAL_AST: (TargetScope.PREDICTOR, TargetScope.STATE_MACHINE, TargetScope.CONTACT_POLICY),
    PatchKind.STATE_MACHINE_REFACTOR: (TargetScope.STATE_MACHINE,),
    PatchKind.ATTACH_RESIDUAL: (TargetScope.INPUT_FEATURES,),
}


@dataclass(frozen=True, slots=True)
class PatchProposal(_Message):
    target_scope: TargetScope
    kind: PatchKind
    patch: str | float
    assertions: tuple[str, ...]
    budget_cap: BudgetLedger

    def __post_init__(self):
        self._field("target_scope", TargetScope)
        self._field("kind", PatchKind)
        self._items("assertions", str, 16)
        self._field("budget_cap", BudgetLedger)
        if self.target_scope not in _PATCH_SCOPES[self.kind] or not self.budget_cap.code_edits:
            raise ValueError("Invalid patch scope or edit cap")
        if self.kind is PatchKind.PARAMETER_UPDATE:
            _number(self.patch, 0, 2)
        else:
            _text(self.patch, 65536)

    def assert_applicable(self, diagnosis: CausalDiagnosis, remaining: BudgetLedger) -> None:
        if type(diagnosis) is not CausalDiagnosis or self.target_scope is not diagnosis.target_scope:
            raise ValueError("Patch outside diagnosed scope")
        self.budget_cap.assert_within(remaining)


@dataclass(frozen=True, slots=True)
class MemoryArtifact(_Message):
    kind: MemoryArtifactKind
    key: str
    value: float | str

    def __post_init__(self):
        self._field("kind", MemoryArtifactKind)
        _text(self.key)
        if self.kind is MemoryArtifactKind.PHYSICAL_PARAMETER:
            if self.key not in ("tau_grip", "tau_cam", "slip_onset_m_s2"):
                raise ValueError("Unknown physical parameter")
            _number(self.value, 0, 100 if self.key == "slip_onset_m_s2" else 2)
        else:
            _text(self.value, 2048)


@dataclass(frozen=True, slots=True)
class MemoryUpdate(_Message):
    artifacts: tuple[MemoryArtifact, ...]

    def __post_init__(self):
        self._items("artifacts", MemoryArtifact, 64)
        if len({(a.kind, a.key) for a in self.artifacts}) != len(self.artifacts):
            raise ValueError("Merge duplicate memory keys before submission")

    def assert_supported_by(self, record: ImprovementRecord) -> None:
        if type(record) is not ImprovementRecord:
            raise ValueError("Expected a verified improvement record")
        if not (record.validation.success and record.regression_passed):
            if any(a.kind is not MemoryArtifactKind.FAILURE_PATTERN for a in self.artifacts):
                raise ValueError("Unverified changes can only yield failure patterns")


@dataclass(frozen=True, slots=True)
class ImprovementRecord(_Message):
    failure: TelemetrySummary
    evidence: DifferentialEvidence
    diagnosis: CausalDiagnosis
    proposal: PatchProposal
    validation: TelemetrySummary
    regression_passed: bool

    def __post_init__(self):
        self._field("failure", TelemetrySummary)
        self._field("evidence", DifferentialEvidence)
        self._field("diagnosis", CausalDiagnosis)
        self._field("proposal", PatchProposal)
        self._field("validation", TelemetrySummary)
        if self.failure.success or self.failure.trace_id != self.evidence.baseline_id:
            raise ValueError("Expected the original failed trial")
        if self.validation.trace_id in {self.failure.trace_id, *(t.trace_id for t in self.evidence.outcomes)}:
            raise ValueError("Validation must use a fresh trial")
        if self.diagnosis.target_scope is not self.proposal.target_scope:
            raise ValueError("Patch outside diagnosed scope")
        if type(self.regression_passed) is not bool:
            raise ValueError("Expected a regression verdict")


@dataclass(frozen=True, slots=True)
class SelfImproverBundle(_Message):
    """Content references to executable sources, never imported by the host."""

    generation: int
    parent_hash: str | None
    experiment_designer: str
    credit_assigner: str
    patch_synthesizer: str
    memory_consolidator: str

    def __post_init__(self):
        _count(self.generation)
        if self.generation == 0:
            if self.parent_hash is not None:
                raise ValueError("The founder cannot have a parent")
        else:
            _digest(self.parent_hash)
        for digest in self.module_hashes:
            _digest(digest)

    @property
    def module_hashes(self) -> tuple[str, ...]:
        return (
            self.experiment_designer,
            self.credit_assigner,
            self.patch_synthesizer,
            self.memory_consolidator,
        )

    @property
    def bundle_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class MetaEvaluationRecord(_Message):
    """One task/domain under a fixed start, budget and source bundle."""

    bundle_hash: str
    task_id: str
    failure_domain: str
    budget: BudgetLedger
    spent: BudgetLedger
    diagnosis_accuracy: float
    initial_score: float
    final_score: float
    success_rate: float
    forgetting_rate: float

    def __post_init__(self):
        _digest(self.bundle_hash)
        _text(self.task_id)
        _text(self.failure_domain)
        self._field("budget", BudgetLedger)
        self._field("spent", BudgetLedger)
        self.spent.assert_within(self.budget)
        if not self.spent.episodes or self.spent.diagnostic_experiments > self.spent.episodes:
            raise ValueError("Invalid episode accounting")
        for value in (self.diagnosis_accuracy, self.success_rate, self.forgetting_rate):
            _number(value)
        for value in (self.initial_score, self.final_score):
            _number(value, 0, 100)

    @property
    def gain_per_episode(self) -> float:
        return (self.final_score - self.initial_score) / self.spent.episodes


@dataclass(frozen=True, slots=True)
class MetaEvolutionProposal(_Message):
    parent: SelfImproverBundle
    candidate: SelfImproverBundle
    rationale: str
    expected_gain_per_episode: float

    def __post_init__(self):
        self._field("parent", SelfImproverBundle)
        self._field("candidate", SelfImproverBundle)
        _text(self.rationale, 2048)
        _number(self.expected_gain_per_episode, -100, 100)
        if (
            self.candidate.generation != self.parent.generation + 1
            or self.candidate.parent_hash != self.parent.bundle_hash
            or self.candidate.module_hashes == self.parent.module_hashes
        ):
            raise ValueError("Expected a changed, direct descendant of the parent")


class ExperimentDesigner(Protocol):
    def design(
        self,
        failure: TelemetrySummary,
        policy_version: str,
        remaining: BudgetLedger,
        memory: tuple[MemoryArtifact, ...],
    ) -> DiagnosticPlan | None: ...


class CreditAssigner(Protocol):
    def assign(self, failure: TelemetrySummary, evidence: DifferentialEvidence) -> CausalDiagnosis | None: ...


class PatchSynthesizer(Protocol):
    def synthesize(
        self,
        diagnosis: CausalDiagnosis,
        policy_source: str,
        parameters: tuple[MemoryArtifact, ...],
        memory: tuple[MemoryArtifact, ...],
        remaining: BudgetLedger,
    ) -> PatchProposal | None: ...


class MemoryConsolidator(Protocol):
    def consolidate(self, record: ImprovementRecord) -> MemoryUpdate | None: ...


class SelfImprover(ExperimentDesigner, CreditAssigner, PatchSynthesizer, MemoryConsolidator, Protocol):
    """The trusted host drives the four stages and owns all feedback and accounting."""

    @property
    def bundle(self) -> SelfImproverBundle: ...


class MetaEvolver(Protocol):
    def propose(
        self,
        parent: SelfImproverBundle,
        history: tuple[MetaEvaluationRecord, ...],
        patterns: tuple[MemoryArtifact, ...],
        budget: BudgetLedger,
    ) -> MetaEvolutionProposal | None: ...
