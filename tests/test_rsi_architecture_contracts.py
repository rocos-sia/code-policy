"""RSI messages are untrusted proposals. The host owns budgets, paths and promotion."""

from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
from enum import Enum
from hashlib import sha256
import inspect
import json
from pathlib import Path

import pytest

from franka_rsi.rsi import boundary as b, contracts as c

ROOT = Path(__file__).resolve().parents[1]
BUDGET = c.BudgetLedger(12, 3, 4, 5000)
COST = c.BudgetLedger(4, 1, 2, 500)
SPEED = c.InterventionSpec("target_speed", 0.04)
DIRECTION = c.InterventionSpec("target_direction", -1)
PLAN = c.DiagnosticPlan("Does signed error scale with velocity?", [SPEED, DIRECTION])
FAILURE = c.TelemetrySummary("base", "GRASP", -0.02, 0.02, 0.01, 0.01, False, False, False, 0.05, None)
EVIDENCE = c.DifferentialEvidence(
    "base",
    PLAN,
    [
        replace(FAILURE, trace_id="fast", signed_error_m=-0.04, observed_speed_m_s=0.04),
        replace(FAILURE, trace_id="reverse", signed_error_m=0.02, observed_speed_m_s=-0.02),
    ],
)
DIAGNOSIS = c.CausalDiagnosis("timing_lead_deficit", 0.8, ["fast", "reverse"], "cerebellum.predictor")
PATCH = c.PatchProposal("cerebellum.predictor", "local_ast", "y + v * dt", ["reduce error"], COST)
VALIDATION = replace(FAILURE, trace_id="fresh", lifted=True, released_stable=True, success=True)
RECORD = c.ImprovementRecord(FAILURE, EVIDENCE, DIAGNOSIS, PATCH, VALIDATION, True)
ARTIFACT = c.MemoryArtifact("physical_parameter", "tau_grip", 0.06)
UPDATE = c.MemoryUpdate([ARTIFACT, c.MemoryArtifact("regression_case", "reverse", "trace-2")])
PARENT = c.SelfImproverBundle(0, None, "a" * 64, "b" * 64, "c" * 64, "d" * 64)
CHILD = replace(PARENT, generation=1, parent_hash=PARENT.bundle_hash, credit_assigner="e" * 64)
META = c.MetaEvaluationRecord(
    PARENT.bundle_hash, "train", "interception", BUDGET, COST, 0.9, 20, 60, 0.6, 0.1
)
PROPOSAL = c.MetaEvolutionProposal(PARENT, CHILD, "Compare opposing velocities", 10)
MESSAGES = (
    BUDGET,
    SPEED,
    PLAN,
    FAILURE,
    EVIDENCE,
    DIAGNOSIS,
    PATCH,
    ARTIFACT,
    UPDATE,
    RECORD,
    CHILD,
    META,
    PROPOSAL,
)


@pytest.mark.parametrize("message", MESSAGES, ids=lambda x: type(x).__name__)
def test_closed_frozen_schemas(message):
    schema = type(message)
    wire = message.to_dict()
    decoded = schema.from_dict(json.loads(json.dumps(wire, allow_nan=False)))
    assert decoded == message and hash(decoded) == hash(message)
    name = next(iter(wire))
    with pytest.raises(FrozenInstanceError):
        setattr(message, name, None)
    for bad in (None, [], {**wire, "extra": True}, {k: v for k, v in wire.items() if k != name}):
        with pytest.raises(ValueError):
            schema.from_dict(bad)
    for key, value in wire.items():
        if type(value) in (int, float):
            for bad in (True, False, float("nan"), float("inf"), -float("inf"), 10**400, "1"):
                with pytest.raises(ValueError):
                    schema.from_dict({**wire, key: bad})


def test_decode_validates_every_nested_message_and_does_not_alias_arrays():
    data = RECORD.to_dict()
    decoded = c.ImprovementRecord.from_dict(data)
    data["evidence"]["plan"]["interventions"][0]["ground_truth"] = 1
    with pytest.raises(ValueError):
        c.ImprovementRecord.from_dict(data)
    assert decoded == RECORD
    data = RECORD.to_dict()
    data["proposal"]["budget_cap"]["episodes"] = True
    with pytest.raises(ValueError):
        c.ImprovementRecord.from_dict(data)
    data = PROPOSAL.to_dict()
    data["candidate"]["extra"] = []
    with pytest.raises(ValueError):
        c.MetaEvolutionProposal.from_dict(data)


def test_ledger_costs_caps_and_no_rollback():
    remaining = BUDGET.debit(**COST.to_dict())
    assert remaining == c.BudgetLedger(8, 2, 2, 4500)
    BUDGET.assert_successor(remaining)
    with pytest.raises(ValueError):
        remaining.assert_successor(c.BudgetLedger.from_dict(BUDGET.to_dict()))
    assert BUDGET.debit(**BUDGET.to_dict()) == c.BudgetLedger(0, 0, 0, 0)
    for name, limit in BUDGET.to_dict().items():
        for amount in (-1, True, 0.1, limit + 1, 2**53):
            with pytest.raises(ValueError):
                BUDGET.debit(**{name: amount})
        with pytest.raises(ValueError):
            remaining.assert_successor(replace(remaining, **{name: limit}))
    with pytest.raises(ValueError):
        BUDGET.debit(diagnostic_experiments=1)
    PLAN.assert_affordable(remaining)
    for limited in (replace(BUDGET, episodes=1), replace(BUDGET, diagnostic_experiments=1)):
        with pytest.raises(ValueError):
            PLAN.assert_affordable(limited)
    assert BUDGET.episodes == 12


def test_intervention_whitelist_units_and_pairing():
    controls = {
        "timing_mode": "online_medium",
        "target_speed": 0.022,
        "target_direction": 1,
        "observation_delay": 0.05,
        "stationary": None,
        "closure_lead": -0.02,
        "grip_force": 8,
    }
    assert set(controls) == set(c.InterventionKind)
    for kind, value in controls.items():
        spec = c.InterventionSpec(kind, value)
        assert c.InterventionSpec.from_dict(spec.to_dict()) == spec
        for bad in (True, float("nan"), float("inf"), {}, "cheat"):
            with pytest.raises(ValueError):
                c.InterventionSpec(kind, bad)
    for kind, value in (
        ("read_truth", None),
        ("stationary", 0),
        ("target_direction", 0),
        ("target_speed", 0),
        ("target_speed", 0.101),
        ("grip_force", 9),
        ("closure_lead", -0.51),
        ("observation_delay", -1),
        ("timing_mode", 1),
    ):
        with pytest.raises(ValueError):
            c.InterventionSpec(kind, value)
    for specs in ([], [SPEED, SPEED], [SPEED, DIRECTION, SPEED]):
        with pytest.raises(ValueError):
            replace(PLAN, interventions=specs)
    for trials in ([], [FAILURE], [FAILURE, VALIDATION], [VALIDATION, VALIDATION]):
        with pytest.raises(ValueError):
            replace(EVIDENCE, outcomes=trials)


def test_minimum_scope_and_budget_apply_before_patch():
    PATCH.assert_applicable(DIAGNOSIS, COST)
    for scope in ("*", "body_model", "cerebellum.all", "../main.py", "safety", ["cerebellum.predictor"]):
        for message in (PATCH, DIAGNOSIS):
            with pytest.raises(ValueError):
                type(message).from_dict({**message.to_dict(), "target_scope": scope})
    other = replace(PATCH, target_scope="cerebellum.state_machine")
    with pytest.raises(ValueError):
        other.assert_applicable(DIAGNOSIS, BUDGET)
    with pytest.raises(ValueError):
        PATCH.assert_applicable(DIAGNOSIS, replace(BUDGET, code_edits=0))
    for kind, scope, value in (
        ("parameter_update", "body_model.gripper_latency", 0.06),
        ("state_machine_refactor", "cerebellum.state_machine", "guard"),
        ("attach_residual", "residual.input_features", "frame_age"),
    ):
        replace(PATCH, kind=kind, target_scope=scope, patch=value)
        with pytest.raises(ValueError):
            replace(PATCH, kind=kind)
    for message, changes in (
        (FAILURE, dict(lifted=1)),
        (FAILURE, dict(phase=" ")),
        (DIAGNOSIS, dict(root_cause="other")),
        (DIAGNOSIS, dict(confidence=1.1)),
        (DIAGNOSIS, dict(target_scope="cerebellum.contact_policy")),
        (DIAGNOSIS, dict(evidence_chain=[])),
        (PATCH, dict(kind="rewrite")),
        (PATCH, dict(assertions=[])),
        (PATCH, dict(budget_cap=replace(COST, code_edits=0))),
        (PATCH, dict(kind="parameter_update", target_scope="body_model.camera_latency", patch=True)),
        (ARTIFACT, dict(key="secret")),
        (ARTIFACT, dict(kind="raw_episode")),
        (UPDATE, dict(artifacts=[ARTIFACT, ARTIFACT])),
        (UPDATE, dict(artifacts=[])),
        (RECORD, dict(proposal=other)),
        (RECORD, dict(regression_passed="yes")),
        (RECORD, dict(failure=VALIDATION)),
        (RECORD, dict(validation=FAILURE)),
    ):
        with pytest.raises(ValueError):
            replace(message, **changes)


def test_fitness_and_content_addressed_lineage():
    assert META.gain_per_episode == 10
    assert replace(META, final_score=0).gain_per_episode == -5
    assert CHILD.bundle_hash != PARENT.bundle_hash
    assert PARENT.bundle_hash == c.SelfImproverBundle.from_dict(PARENT.to_dict()).bundle_hash
    for changed in (
        dict(generation=2),
        dict(parent_hash="0" * 64),
        dict(credit_assigner=PARENT.credit_assigner),
    ):
        with pytest.raises(ValueError):
            replace(PROPOSAL, candidate=replace(CHILD, **changed))
    for message, changes in (
        (PROPOSAL, dict(parent=CHILD, candidate=PARENT)),
        (PARENT, dict(parent_hash="a" * 64)),
        (CHILD, dict(parent_hash=None)),
        (CHILD, dict(experiment_designer="path/to/source.py")),
        (META, dict(spent=replace(COST, episodes=13))),
        (META, dict(spent=replace(COST, episodes=0))),
        (META, dict(forgetting_rate=-0.1)),
        (META, dict(diagnosis_accuracy=1.1)),
        (META, dict(success_rate=1.1)),
        (META, dict(final_score=101)),
    ):
        with pytest.raises(ValueError):
            replace(message, **changes)


def test_unverified_experience_cannot_publish_shared_parameters_or_rules():
    UPDATE.assert_supported_by(RECORD)
    failure_only = c.MemoryUpdate([c.MemoryArtifact("failure_pattern", "slip", "before release")])
    for record in (
        replace(RECORD, regression_passed=False),
        replace(RECORD, validation=replace(VALIDATION, success=False, slip_before_release=True)),
    ):
        failure_only.assert_supported_by(record)
        with pytest.raises(ValueError):
            UPDATE.assert_supported_by(record)
    with pytest.raises(ValueError):
        replace(FAILURE, slip_before_release=1)


def test_target_tiers_are_disjoint_and_freeze_is_sticky(tmp_path):
    guard = b.BoundaryEnforcer(tmp_path)
    frozen = b.BoundaryEnforcer(tmp_path, blind_test_frozen=True)
    for tier in c.EvolutionTier:
        for protected in b.T0_IMMUTABLE_PATHS:
            with pytest.raises(PermissionError):
                guard.assert_write_allowed(tier, protected + ("payload" if protected.endswith("/") else ""))
        for prefix in b.LEVEL1_MUTABLE_PREFIXES + b.LEVEL2_MUTABLE_PREFIXES:
            path = Path(prefix) / "new.py"
            allowed = (
                c.EvolutionTier.LEVEL1 if prefix in b.LEVEL1_MUTABLE_PREFIXES else c.EvolutionTier.LEVEL2
            )
            if tier is allowed:
                guard.assert_write_allowed(tier, path)
                b.assert_write_allowed(tier.value, str(path), repo_root=tmp_path)
            else:
                with pytest.raises(PermissionError):
                    guard.assert_write_allowed(tier, path)
            with pytest.raises(PermissionError):
                guard.assert_write_allowed(tier, path, blind_test_frozen=True)
            with pytest.raises(PermissionError):
                frozen.assert_write_allowed(tier, path, blind_test_frozen=False)
    with pytest.raises(FrozenInstanceError):
        frozen.blind_test_frozen = False


def test_write_guard_rejects_ambiguous_paths_and_links(tmp_path):
    guard = b.BoundaryEnforcer(tmp_path)
    prefix = "franka_rsi/rsi/candidates/"
    root = tmp_path / prefix
    root.mkdir(parents=True)
    protected = tmp_path / "third_party"
    protected.mkdir()
    source = protected / "kernel"
    source.write_bytes(b"constant")
    (root / "alias").symlink_to(protected, target_is_directory=True)
    (root / "leaf").symlink_to(source)
    (root / "missing").symlink_to(protected / "absent")
    (root / "linked").hardlink_to(source)
    for suffix in (
        "../contracts.py",
        "d/../x",
        "./x",
        "a//b",
        "/abs",
        "..\\evil",
        "a:b",
        "a\0b",
        "alias/new.py",
        "leaf",
        "missing",
        "linked",
        "",
    ):
        with pytest.raises(PermissionError):
            guard.assert_write_allowed("level1", prefix + suffix)
    for path in ("README.md", str(root / "file"), prefix.rstrip("/") + "_extra/new.py", "../" + prefix + "x"):
        with pytest.raises(PermissionError):
            guard.assert_write_allowed("level1", path)
    for tier in ("level4", True, None):
        with pytest.raises(PermissionError):
            guard.assert_write_allowed(tier, prefix + "ok.py")
    (root / "ok.py").touch()
    guard.assert_write_allowed("level1", prefix + "ok.py")


@pytest.mark.parametrize(
    "body",
    [
        "import os",
        "import socket",
        "from subprocess import run",
        "from math import __dict__",
        "from .math import sin",
        "return eval('1')",
        "exec('print(1)')",
        "open('test')",
        "return getattr(x, 'phase')",
        "return x.__class__",
        "return x._mujoco",
        "return x.mj_data",
        "return x.ground_truth",
        "return x.blind_test",
        "return x['ground_' + 'truth']",
        "return x.get('mj_data')",
        "return '1G-33'",
        "return '1G_42'",
        "return 'secret_' + 'task'",
        "return 'SECRET_TASK'",
        "return 2.2e-2",
        "return -0.375",
        "return x.safety",
        "self = x",
        "return x.stop()",
        "x.phase = 'override'",
        "return (lambda: x)()",
        "return 1 +",
    ],
)
def test_source_rejects_dangerous_or_privileged_access_and_answers(body):
    with pytest.raises(ValueError):
        b.validate_self_improver_source(
            "ExperimentDesigner",
            "def design(x):\n    " + body,
            forbidden_literals=("secret_task", 0.022, -0.375),
        )


def test_source_accepts_public_calculation_only_for_known_modules():
    for name in ("ExperimentDesigner", "CreditAssigner", "PatchSynthesizer", "MemoryConsolidator"):
        b.validate_self_improver_source(
            name,
            f"import math\nclass {name}:\n    def estimate(self, x):\n        return math.fabs(x.signed_error_m)",
        )
    b.validate_self_improver_source("experiment_designer", "def design(failure): return failure.phase")
    for name, source in (
        ("MetaEvolver", "def propose(): pass"),
        ("credit_assigner", "x=0"),
        ("credit_assigner", "def assign(x): return x\n" + "#" * 65536),
    ):
        with pytest.raises(ValueError):
            b.validate_self_improver_source(name, source)


def test_repository_t0_manifest_covers_trusted_code():
    manifest = b.compute_t0_manifest_hashes(ROOT)
    for path in (
        "franka_rsi/core/frames.py",
        "franka_rsi/cerebellum/protocol.py",
        "franka_rsi/sim/pick_parcel_env.py",
        "franka_rsi/rsi/contracts.py",
        "franka_rsi/rsi/boundary.py",
        "franka_rsi/agent/sandbox.py",
        "franka_rsi/adapters/ultra_lavira_env.py",
        "franka_rsi/evolution/regression_gate.py",
        "third_party/SOURCES.md",
    ):
        assert manifest[path] == sha256((ROOT / path).read_bytes()).hexdigest()
    assert b.verify_t0_integrity(ROOT, manifest)


def test_sealed_manifest_checks_entry_and_exit_even_on_error(tmp_path):
    guard = b.BoundaryEnforcer(tmp_path)
    kernel = tmp_path / "franka_rsi/core/frames.py"
    kernel.parent.mkdir(parents=True)
    kernel.write_bytes(b"frames")
    assets = tmp_path / "third_party"
    assets.mkdir()
    source = assets / "asset"
    source.write_bytes(b"initial")
    expected = b.compute_t0_manifest_hashes(tmp_path)
    with guard.guarded_run(expected):
        (tmp_path / "report").touch()
    with pytest.raises(ValueError, match="integrity"):
        with guard.guarded_run(expected):
            source.write_bytes(b"changed")
            raise RuntimeError("failed run")
    with pytest.raises(ValueError, match="integrity"):
        with guard.guarded_run(expected):
            pytest.fail("Preflight must reject the run")
    source.unlink()
    with pytest.raises(ValueError):
        b.verify_t0_integrity(tmp_path, expected)
    source.write_bytes(b"initial")
    (assets / "extra").touch()
    with pytest.raises(ValueError):
        b.verify_t0_integrity(tmp_path, expected)
    (assets / "extra").unlink()
    source.unlink()
    source.symlink_to(kernel)
    with pytest.raises(ValueError):
        b.compute_t0_manifest_hashes(tmp_path)
    with pytest.raises(ValueError):
        b.verify_t0_integrity(tmp_path, {})


def test_v2_document_matches_live_messages_enums_protocols_and_paths():
    doc = (ROOT / "docs/BRAIN_CEREBELLUM_RSI_PLAN.md").read_text(encoding="utf-8")
    index = doc.split("### 6.1 ", 1)[1].split("### 6.2 ", 1)[0]
    rows = {}
    for line in index.splitlines():
        if line.startswith("| `"):
            name, value, *_ = (col.strip().strip("`") for col in line.split("|")[1:])
            assert name not in rows
            rows[name] = value
    public = {
        name: cls
        for name, cls in inspect.getmembers(c, inspect.isclass)
        if cls.__module__ == c.__name__ and not name.startswith("_")
    }
    assert {name.split(".")[0] for name in rows} == set(public)
    assert {type(msg) for msg in MESSAGES} == {cls for cls in public.values() if is_dataclass(cls)}
    for name, value in rows.items():
        owner, _, member = name.partition(".")
        cls = public[owner]
        if member:
            method = getattr(cls, member)
            if isinstance(method, property):
                assert value == "只读属性"
            else:
                assert value == ", ".join(list(inspect.signature(method).parameters)[1:])
        elif is_dataclass(cls):
            assert value == ", ".join(f.name for f in fields(cls))
        else:
            assert issubclass(cls, Enum)
            assert value == ", ".join(item.value for item in cls)
    for interface in (c.ExperimentDesigner, c.CreditAssigner, c.PatchSynthesizer, c.MemoryConsolidator):
        assert interface in c.SelfImprover.__bases__
    boundary = doc.split("## 8. ", 1)[1].split("## 9. ", 1)[0]
    for name in (
        "BoundaryEnforcer",
        "T0_IMMUTABLE_PATHS",
        "LEVEL1_MUTABLE_PREFIXES",
        "LEVEL2_MUTABLE_PREFIXES",
        "assert_write_allowed",
        "validate_self_improver_source",
        "compute_t0_manifest_hashes",
        "verify_t0_integrity",
    ):
        assert getattr(b, name) and f"`{name}" in boundary
    for path in b.T0_IMMUTABLE_PATHS + b.LEVEL1_MUTABLE_PREFIXES + b.LEVEL2_MUTABLE_PREFIXES:
        assert f"`{path}`" in boundary
