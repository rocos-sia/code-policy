"""L5 acceptance. Spies below count actual physics ticks and sandbox decisions."""

from dataclasses import FrozenInstanceError, replace
import json

import mujoco
import numpy as np
import pytest

from franka_rsi.core.frames import Q_READY, top_down_tcp_pose
from franka_rsi.main import main
from franka_rsi.rsi.boundary import T0_IMMUTABLE_PATHS
from franka_rsi.rsi.capability_kb import CapabilityProfile, FailureKnowledgeBase
from franka_rsi.rsi.curriculum import DeficitDrivenCurriculum, paired_bootstrap
from franka_rsi.rsi.meta_rsi import SelfImproverPolicy
from franka_rsi.rsi.ruabench_bridge import (
    RUABenchPandaAdapter, load_ruabench_catalog, register_ruabench_tasks,
)
from franka_rsi.rsi.scene_generator import AutoSceneGenerator, overlaps_blind
from franka_rsi.rsi.solvability import SolvabilityVerifier
from franka_rsi.rsi.task_registry import (
    CAPABILITY_AXES, DOMAIN_FAMILIES, MuJoCoTaskEnv, TaskRegistry, UnifiedTaskEnv,
    UnifiedTaskSpec, external_blind_benchmark_specs,
)


def _socket(**overrides):
    params = dict(pos_error_xy_m=(.0045, -.002), clearance_m=.0011, friction=.95,
                  tilt_rad=.006, missing_force=True, seed=801)
    return UnifiedTaskSpec("private", "auto_generated", ("precise_execution",),
                           "insertion", 3, 18, {**params, **overrides})


def test_external_registry_freeze_and_no_identifier_disclosure():
    for name in ("task_registry.py", "scene_generator.py", "ruabench_bridge.py",
                 "solvability.py", "capability_kb.py", "curriculum.py",
                 "ruabench_snapshot.json", "l5_policies.json"):
        assert f"franka_rsi/rsi/{name}" in T0_IMMUTABLE_PATHS
    specs = external_blind_benchmark_specs()
    registry = TaskRegistry(specs)
    assert len(registry) == len(specs) == 12
    assert {s.domain_family for s in specs} == set(DOMAIN_FAMILIES)
    assert all(registry.by_axis(axis) for axis in CAPABILITY_AXES)
    assert len({s.params["seed"] for s in specs}) == 12
    assert any(s.params.get("missing_force") and s.params["friction"] > 1.5
               and s.safe_peak_force_n < 10 for s in specs)
    assert any(s.params.get("belt_speed_m_s", 0) < 0 for s in specs)
    assert any(s.params.get("belt_accel_m_s2", 0) > 0 for s in specs)
    for s in specs:
        assert s.is_external_blind and s.source == "mujoco_native"
        assert registry.public_view(s.task_id) == {"domain_family": s.domain_family}
        assert UnifiedTaskSpec(**s.to_dict()) == s
        with pytest.raises(TypeError):
            s.params["seed"] = 5
        with pytest.raises(FrozenInstanceError):
            s.difficulty_tier = 1
        with pytest.raises(ValueError):
            registry.register(s)


def test_closed_schema_deep_freeze():
    xy = [.003, -.004]
    s = _socket(pos_error_xy_m=xy)
    xy[0] = .01
    assert s.params["pos_error_xy_m"][0] == .003
    with pytest.raises(TypeError):
        UnifiedTaskSpec(**s.to_dict(), answer="hidden")
    for bad in (dict(source="private"), dict(difficulty_tier=True), dict(difficulty_tier=6),
                dict(domain_family=""), dict(is_external_blind=1), dict(safe_peak_force_n=float("inf")),
                dict(capability_axes=["private"]), dict(params={"missing_force": 1}),
                dict(params={"tilt_rad": float("nan")}), dict(params={"answer_key": 1})):
        with pytest.raises(ValueError):
            replace(s, **bad)


def test_ruabench_checkout_snapshot_and_protocol(tmp_path, monkeypatch):
    rows = load_ruabench_catalog()
    monkeypatch.setenv("RUABENCH_ROOT", str(tmp_path))
    monkeypatch.delenv("RUABENCH_USD_ASSETS", raising=False)
    assert rows == load_ruabench_catalog()
    assert len(rows) == len({s.task_id for s in rows}) == 42
    assert all(s.is_external_blind and s.params["split"] == "compositional" for s in rows[32:])
    registry = TaskRegistry()
    assert register_ruabench_tasks(registry) == rows[:32] and len(registry) == 32
    assert all(s.params["skill_tags"] and s.params["workflow_name"] for s in rows[:32])
    pick = registry.get("ruabench:C-TR-01")
    assert pick.params["workflow_name"] == "Pick Parcel"
    assert pick.params["public_params"]["belt_speed_m_s"] == .022
    assert "params" not in registry.public_view(pick.task_id)
    adapter = RUABenchPandaAdapter(pick)
    assert adapter.status == "unavailable_missing_assets"
    base = top_down_tcp_pose([.35, .13, .21], yaw_rad=.64)
    tcp = top_down_tcp_pose([.49, -.23, .28], yaw_rad=-.3)
    hand = adapter.base_tcp_to_world_hand(base, tcp)
    assert np.allclose(hand[:3, 3], (base @ tcp)[:3, 3] - .1034 * hand[:3, 2])
    assert np.allclose(adapter.world_hand_to_base_tcp(base, hand), tcp)
    rows8 = [list(Q_READY) + [.04]] * 4
    assert adapter.joint_abs(rows8).shape == (4, 8)
    assert adapter.joint_abs_payload(rows8)["actions"][2]["gripper_width_m"] == .04
    for invalid in ([], Q_READY, [list(Q_READY) + [.2]], [list(Q_READY) + [float("nan")]]):
        with pytest.raises(ValueError):
            adapter.joint_abs(invalid)
    assert isinstance(adapter.as_mujoco_env(), UnifiedTaskEnv)
    trial, = adapter.run("v0", trials=1)
    assert trial["backend"] == "mujoco" and trial["steps"] > 0
    assert trial["velocity_m_s"] == pytest.approx(.022, abs=.002)
    unavailable, = RUABenchPandaAdapter(rows[-1]).run("v0")
    assert unavailable == {"status": "unavailable_missing_assets", "backend": "isaac_sim"}


def test_generator_distances_across_stages_and_targeting():
    scenes = AutoSceneGenerator(seed=101)
    specs = [s for axis in CAPABILITY_AXES for tier in range(1, 6)
             for s in scenes.generate([axis], tier, count=10, deficits={axis: .65})]
    assert len({s.task_id for s in specs}) == 250
    assert all(not overlaps_blind(s) and not s.is_external_blind for s in specs)
    assert any(s.params.get("belt_speed_m_s", 0) < 0 for s in specs)
    assert any(s.params.get("belt_accel_m_s2", 0) < 0 for s in specs)
    assert any(s.params.get("missing_force") for s in specs)
    assert {s.domain_family for s in specs} == set(DOMAIN_FAMILIES)
    assert AutoSceneGenerator(101).generate("target_selection", 1)[0].params != specs[0].params
    for blind in external_blind_benchmark_specs():
        p = dict(blind.params, seed=98765)
        key = "tilt_rad" if "tilt_rad" in p else "belt_speed_m_s"
        p[key] += .00001
        nearby = replace(blind, task_id="changed", params=p, source="auto_generated", is_external_blind=False)
        assert overlaps_blind(nearby)
        if blind.domain_family == "assembly":
            # Replacing all the motion parameters still leaves the same held-out socket.
            assert overlaps_blind(replace(nearby, params=dict(p, camera_bias_xy_m=(0., 0.))))


def test_paired_physics_gates_keep_rejections_and_count_steps(tmp_path, monkeypatch):
    path = tmp_path / "failures.json"
    kb = FailureKnowledgeBase(path)
    verify = SolvabilityVerifier(kb, trials=2).verify
    step = mujoco.mj_step
    ticks = 0

    def counted(*args, **kwargs):
        nonlocal ticks
        ticks += kwargs.get("nstep", 1)
        return step(*args, **kwargs)

    monkeypatch.setattr(mujoco, "mj_step", counted)
    blind = external_blind_benchmark_specs()[0]
    blocked = verify(replace(blind, task_id="copy", is_external_blind=False, source="auto_generated"))
    assert blocked.rejection_reason == "blind_overlap" and blocked.sim_steps_spent == ticks == 0
    broken = verify(_socket(clearance_m=-.01))
    assert broken.rejection_reason == "physics_error" and broken.oracle_safe_sr is None
    trivial = verify(_socket(pos_error_xy_m=(0., 0.), tilt_rad=0., clearance_m=.004))
    assert trivial.rejection_reason == "trivial" and trivial.baseline_safe_sr == 1
    impossible = verify(_socket(tilt_rad=.09, clearance_m=.0001, friction=2.))
    assert impossible.rejection_reason == "unsolvable" and impossible.oracle_safe_sr == 0
    hard = verify(_socket())
    assert hard.accepted and hard.rejection_reason is None
    assert hard.baseline_safe_sr < .5 and hard.oracle_safe_sr >= .8 and 0 < hard.oracle_peak_force_n <= 18
    assert ticks == sum(r.sim_steps_spent for r in (broken, trivial, impossible, hard)) > 0
    events = FailureKnowledgeBase(path).events
    assert {e["details"]["reason"] for e in events if e["kind"] == "rejected_scene"} == {
        "blind_overlap", "physics_error", "trivial", "unsolvable",
    }
    assert {"task_failure", "force_overload", "screening"} <= {e["kind"] for e in events}


def test_actual_reverse_and_handoff():
    reverse = next(s for s in external_blind_benchmark_specs()
                   if s.domain_family == "moving_grasp" and s.params["belt_speed_m_s"] < 0)
    trial, = MuJoCoTaskEnv(reverse).run("oracle", trials=1)
    assert trial["velocity_m_s"] < 0 and trial["safe_success"] and trial["peak_force_n"] > 0
    assembly = next(s for s in external_blind_benchmark_specs() if s.domain_family == "assembly")
    result, = MuJoCoTaskEnv(assembly).run("oracle", trials=1)
    assert result["lifted"] and result["insert_steps"] > 0 and result["success"]
    assert result["steps"] == result["pick_steps"] + result["insert_steps"]
    assert result["peak_force_n"] == max(result["pick_peak_force_n"], result["insert_peak_force_n"])
    assert np.allclose(np.add(result["tip_offset_xy_m"], assembly.params["pos_error_xy_m"]),
                       result["pos_error_xy_m"])


def test_failing_physics_keeps_partial_cost(tmp_path, monkeypatch):
    from franka_rsi.sim.peg_in_hole_env import PegInHoleEnv

    step = PegInHoleEnv.step

    def interrupted(self, action):
        obs = step(self, action)
        if self.allow_privileged and self.steps == 11:
            raise RuntimeError("Test interruption after actual integration")
        return obs

    monkeypatch.setattr(PegInHoleEnv, "step", interrupted)
    kb = FailureKnowledgeBase(tmp_path / "ledger.json")
    report = SolvabilityVerifier(kb, trials=1).verify(_socket())
    assert report.rejection_reason == "physics_error"
    assert report.oracle_safe_sr is None and report.baseline_safe_sr == 0
    rejected = kb.events[-1]
    assert rejected["kind"] == "rejected_scene"
    assert report.sim_steps_spent == rejected["details"]["baseline"][0]["steps"] + 11


def test_near_duplicate_rejection_survives_generator_exit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    forbidden = replace(external_blind_benchmark_specs()[0], source="auto_generated",
                        task_id="accidental-copy", is_external_blind=False)
    generator = AutoSceneGenerator(302)
    fresh, = generator.generate("target_selection", 3)
    proposals = iter((forbidden, fresh))
    monkeypatch.setattr(generator, "_sample", lambda *args: next(proposals))
    assert generator.generate("target_selection", 3) == (fresh,)
    events = FailureKnowledgeBase(tmp_path / "logs/l5-curriculum/failure_kb.json").events
    assert len(events) == 1 and events[0]["details"]["reason"] == "blind_overlap"


def test_weakest_axis_and_append_only_course(tmp_path):
    kb = FailureKnowledgeBase(tmp_path / "kb.json")
    profile = CapabilityProfile()
    easy = replace(_socket(pos_error_xy_m=(0., 0.), clearance_m=.004),
                   capability_axes=("reactive_control",))
    profile.update(easy, MuJoCoTaskEnv(easy).run("v0", trials=2))
    hard = _socket()
    trials = MuJoCoTaskEnv(hard).run("v0", trials=2)
    profile.update(hard, trials)
    kb.record_trials(hard, trials, policy="v0")
    before = kb.events
    kb.record("tool_failure", hard, tool="train_residual_bc")
    assert profile.weakest_axis() == "precise_execution"
    assert profile.deficits()["reactive_control"] == 0
    cells = profile.to_dict()["cells"]
    assert sum(map(len, cells.values())) == 15
    assert cells["precise_execution"]["insertion"]["overload_rate"] == 1
    assert cells["reactive_control"]["insertion"]["avg_steps_to_solve"] > 0
    assert cells["motion_prediction"]["assembly"]["sr"] is None
    course = DeficitDrivenCurriculum(profile, kb, trials=2).generate(batch_size=3)
    assert course["target_axis"] == "precise_execution"
    assert course["historical_failures"]["precise_execution"] > 0
    assert course["accepted"] >= 2
    assert [s["difficulty_tier"] for s in course["tasks"]][:2] == [1, 3]
    assert all(s["capability_axes"] == ["precise_execution"] for s in course["tasks"])
    assert course["candidates"] == course["accepted"] + sum(course["rejection_reasons"].values())
    new = FailureKnowledgeBase(tmp_path / "kb.json")
    assert new.events[:len(before)] == before
    assert any(g["high_value"] and g["count"] > 1 for g in new.clusters())
    assert "params" not in json.dumps(new.clusters())
    path = tmp_path / "kb.json"
    data = json.loads(path.read_text())
    data["events"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        FailureKnowledgeBase(path)


def test_real_l5_cli(tmp_path, monkeypatch):
    original = SelfImproverPolicy.next_action
    invoked = set()

    def inspect_state(self, state):
        invoked.add(self.digest)
        wire = json.dumps(state)
        for forbidden in ("task_id", "seed", "external-", "capability_axes", "missing_force",
                          "tilt_rad", "friction", "belt_speed", "params\"", "gripper_delay_s", "camera_bias"):
            # 'calibrate_params' is a permitted action, 'params' is not a state key.
            assert forbidden not in wire.replace("calibrate_params", "")
        assert state["current_metrics"]["safe_peak_force_n"] == 1
        return original(self, state)

    monkeypatch.setattr(SelfImproverPolicy, "next_action", inspect_state)
    assert main(["l5-curriculum-check", "--output-dir", str(tmp_path)]) == 0
    audit = json.loads((tmp_path / "blind_audit.json").read_text())
    profile = json.loads((tmp_path / "capability_profile.json").read_text())
    course = json.loads((tmp_path / "generated_curriculum.json").read_text())
    kb = FailureKnowledgeBase(tmp_path / "failure_kb.json")
    assert len(invoked) == 3 and invoked == set(audit["policy_sha256"].values())
    assert audit["mujoco"] == "3.3.6" and audit["tasks"] == 12 and audit["frozen"]
    for name, rows in audit["arms"].items():
        assert len(rows) == 12 and audit["scores"][name]["sr"] < 1
        for row in rows.values():
            assert row["steps"] > 0 and row["n_trials"] == 3
            assert row["adaptation_steps"] <= audit["budget"]["steps"]
            assert row["safe_sr"] == sum(t["safe_success"] for t in row["trials"]) / 3
    interval = audit["paired_bootstrap"]["U0_to_U2"]["safe_sr"]
    assert interval["n_pairs"] == 12 and len(interval["ci95_pp"]) == 2
    for old, new in (("v0", "U2"), ("U0", "U2")):
        pair = audit["paired_bootstrap"][f"{old}_to_{new}"]
        assert pair["safe_sr"]["delta_pp"] == pytest.approx(
            100 * (audit["scores"][new]["safe_sr"] - audit["scores"][old]["safe_sr"]))
        assert pair["adaptation_steps"]["delta_steps"] == pytest.approx(
            sum(audit["arms"][new][k]["adaptation_steps"] - v["adaptation_steps"]
                for k, v in audit["arms"][old].items()) / 12)
    with pytest.raises(ValueError):
        paired_bootstrap(audit["arms"]["U0"], {})
    assert course["target_axis"] == profile["weakest_axis"] == max(profile["deficits"], key=profile["deficits"].get)
    assert len(course["tasks"]) == course["accepted"] > 0
    assert all(r["baseline_safe_sr"] < .5 and r["oracle_safe_sr"] >= .8
               for r in course["screening"] if r["accepted"])
    assert {"tool_failure", "task_failure", "force_overload"} <= {e["kind"] for e in kb.events}
    assert "camera_bias" not in json.dumps([e for e in kb.events if e["is_external_blind"]])
    assert "95%" in (tmp_path / "report.md").read_text()
