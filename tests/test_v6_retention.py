"""Regression mechanics only. Never simulate the held-back core cases here."""

from hashlib import sha256
from pathlib import Path

import pytest

from franka_rsi.rsi import boundary
from franka_rsi.rsi.scene_generator import overlaps_blind
from franka_rsi.rsi.task_registry import UnifiedTaskSpec
from franka_rsi.rsi.v6 import retention
from franka_rsi.rsi.v6.channels import Channels


def _fixture(family):
    """Separate seeds, drive profiles and clearances for software regression."""
    case = next(c for c in retention.core_cases() if c["family"] == family)
    case.update(id="software-only", seed=831409701)
    if "pick" in case:
        case["pick"] = dict(belt_speed_m_s=-0.014, belt_accel_m_s2=-0.0091)
    if "insert" in case:
        case["insert"] = dict(clearance_m=0.00423, pos_error_xy_m=[0.0005, -0.0003])
    return case


@pytest.fixture
def sealed_physics():
    host = boundary.BoundaryEnforcer()
    t0 = boundary.compute_t0_manifest_hashes(host.repo_root)
    source = Path(retention.__file__).parent
    sealed = {p: sha256(p.read_bytes()).digest() for p in source.glob("*.py")}
    with host.guarded_run(t0):
        try:
            yield
        finally:
            for file, digest in sealed.items():
                assert sha256(file.read_bytes()).digest() == digest, f"V6 changed during test: {file}"


def test_seed_registry_is_read_only():
    db = boundary.BoundaryEnforcer().repo_root / "skill_library/skill_registry.db"
    before = sha256(db.read_bytes()).hexdigest()
    inventory = retention.seed_inventory()
    assert inventory["db_sha256"] == before == sha256(db.read_bytes()).hexdigest()
    assert inventory["push"]["available"]
    push = next(r for r in inventory["skills"] if r["skill_name"] == "push")
    assert push["postconditions"] == ["object_displaced"]


def test_core_cases_are_distinct_at_both_stages():
    cases = retention.core_cases()
    assert len({c["id"] for c in cases}) == len({c["seed"] for c in cases}) == 6
    assert sum(c["max_steps"] for c in cases) == 7520
    specs = []
    for case in cases:
        params = {**case.get("insert", {}), **case.get("pick", {}), "seed": case["seed"]}
        spec = UnifiedTaskSpec(
            case["id"], "mujoco_native", ("reactive_control",), case["family"], 1, case["limit_n"], params
        )
        assert not overlaps_blind(spec)
        assert not overlaps_blind(spec, reference=specs)
        specs.append(spec)


def test_masked_dependency_loses_composition_and_retrieval_sees_only_goal():
    case = _fixture("assembly")
    seen = []

    def masked(goal):
        seen.append(goal)
        return retention.retrieve_core(goal, excluded={"l5.compliant"})

    result = retention.run_core(case, masked)
    assert seen == ["pick_and_insert"]
    assert not result["safe_success"] and result["reason"] == "capability_gap"
    assert result["steps"] == 0 and result["peak_n"] is None
    assert result["retrieval"]["selected"] is None
    assert not retention.retrieve_core("orient_and_release")["selected"]


@pytest.mark.parametrize("installed", [True, False])
def test_composition_cannot_restore_wrench(installed):
    case = _fixture("assembly")
    all_keys = set(retention.OBS_KEYS) | set(retention._PICK_KEYS)
    enabled = all_keys - {"fz"}
    host = Channels(all_keys if installed else enabled, enabled)
    result = retention.run_core(case, retention.retrieve_core, channels=host)
    assert result["error_type"] == "PermissionError" and "fz" in result["reason"]
    assert result["steps"] == 0 and not result["safe_success"]
    assert "fz" not in host.enabled


def test_native_tick_abort_keeps_actual_overload(sealed_physics):
    case = _fixture("insertion")
    case.update(seed=831409702, limit_n=0.001)
    result = retention.run_core(case, retention.retrieve_core)
    assert result["steps"] == result["insert_steps"] == 1
    assert result["reason"] == "force_limit" and result["overload"]
    assert result["peak_n"] > case["limit_n"] and not result["safe_success"]


def test_two_scene_regression_executes_retrieved_policy(sealed_physics):
    case = _fixture("assembly")
    result = retention.run_core(case, retention.retrieve_core)
    assert result["retrieval"]["selected"] == "l5.pick_insert"
    assert result["teacher_steps"] == 0 and result["lifted"]
    assert result["pick_steps"] > 0 and result["insert_steps"] > 0
    assert result["steps"] == result["pick_steps"] + result["insert_steps"]
    assert result["peak_n"] == max(result["pick_peak_n"], result["insert_peak_n"])
    assert result["safe_success"] and result["depth_m"] >= 0.022
    removed = retention.run_core(case, lambda goal: retention.retrieve_core(goal, {"l5.conveyor"}))
    assert not removed["safe_success"] and removed["steps"] == 0
