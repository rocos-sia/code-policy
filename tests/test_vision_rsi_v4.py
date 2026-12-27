"""Physical and integrity regressions for the two-wave vision benchmark."""

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys

import mujoco
import pytest

from franka_rsi.main import main
from franka_rsi.rsi import vision_rsi_loop as loop, vision_tasks as tasks
from franka_rsi.rsi.body_memory import KnowledgeScope, RobotBodyModel, ScopedMemoryStore
from franka_rsi.rsi.boundary import BoundaryEnforcer, T0_IMMUTABLE_PATHS
from franka_rsi.rsi.exp1_codex import IsolatedCodexProposer


def test_multiscope_versioned_memory(tmp_path):
    guard = BoundaryEnforcer(tmp_path)
    memory = ScopedMemoryStore(guard)
    path = "franka_rsi/rsi/models/body.json"
    first = RobotBodyModel((0.002, 0.003), 0.3, 18.0, 0.9, "closure fit")
    second = replace(first, confidence=0.95)
    assert memory.append(KnowledgeScope.BODY, "arm", first) == 1
    assert memory.append("body", "arm", second.to_dict()) == 2
    for scope in (KnowledgeScope.PHYSICS, KnowledgeScope.SKILL, KnowledgeScope.TASK):
        assert memory.append(scope, "arm", scope.value) == 1
    assert memory.rollback("body", "arm", 1) == 3
    memory.save(path)
    restored = ScopedMemoryStore.load(path, guard)
    assert restored.to_json() == memory.to_json()
    assert restored.read("body", "arm") == first
    assert restored.read("body", "arm", 2) == second
    assert restored.read("physics", "arm") == "physics"
    with pytest.raises(FrozenInstanceError):
        first.confidence = 0
    with pytest.raises(PermissionError):
        restored.save("third_party/data.json")
    for locked in (restored.freeze(), ScopedMemoryStore.from_json(restored.to_json()),
                   ScopedMemoryStore.load(path, replace(guard, blind_test_frozen=True))):
        assert locked.blind_test_frozen
        for write in (lambda: locked.save(path), lambda: locked.rollback("body", "arm", 2),
                      lambda: locked.append("skill", "arm", 3)):
            with pytest.raises(PermissionError):
                write()
    bad = memory.to_dict()
    bad["entries"][0]["value"]["oracle"] = True
    with pytest.raises(ValueError):
        ScopedMemoryStore.from_dict(bad)
    bad = memory.to_dict()
    bad["entries"][2]["restored_from"] = 2
    with pytest.raises(ValueError):
        ScopedMemoryStore.from_dict(bad)
    with pytest.raises(ValueError):
        ScopedMemoryStore.from_json('{"entries":[],"entries":[],"schema_version":1,"blind_test_frozen":false}')


@pytest.mark.parametrize("change", [
    {"camera_bias_xy_m": [0]}, {"camera_bias_xy_m": [False, 0]}, {"confidence": 2},
    {"gripper_delay_s": math.nan}, {"contact_force_limit_n": 0}, {"provenance": ""},
])
def test_reject_malformed_body(change):
    with pytest.raises(ValueError):
        RobotBodyModel(**change)


def test_force_is_joint_with_success():
    # Statistics unit test only. All benchmark rollouts below execute mj_step.
    trials = [dict(success=ok, peak_force_n=force, steps=1)
              for ok, force in ((True, 18), (True, 111.64), (False, 6), (False, 72.05))]
    m = tasks.summarize_trials(trials, 18)
    assert m["safe_sr"] == 0.25 and m["sr"] == m["overload_rate"] == 0.5
    assert m["mean_peak_force_n"] == pytest.approx(mean(t["peak_force_n"] for t in trials))
    assert tasks.utility(m) < 0
    with pytest.raises(ValueError):
        tasks.summarize_trials([dict(success=True, peak_force_n=None, steps=3)], 18)


def test_t0_and_split_preflight(tmp_path):
    for name in ("body_memory", "compositional_assembly", "vision_tasks", "vision_rsi_loop", "vision_report"):
        assert f"franka_rsi/rsi/{name}.py" in T0_IMMUTABLE_PATHS
    cases = tasks.WAVE1 + tasks.WAVE2 + tasks.DAY7 + (tasks.DEMO,)
    assert len({c.seed // 100 for c in cases}) == len(cases)
    for case in cases:
        assert set(case.speeds(False)).isdisjoint(case.speeds(True))
    with pytest.raises(PermissionError):
        loop.blind_comparison(BoundaryEnforcer(tmp_path), {}, {}, {}, 18, None)
    with pytest.raises(ValueError, match="training cases"):
        loop._history(tasks.DAY7, None, 18, None)
    with pytest.raises(ValueError, match="budget"):
        loop.run_vision_rsi(tmp_path, budget_steps=1)
    with pytest.raises(ValueError):
        loop.run_vision_rsi(tmp_path, safe_force_n=math.inf)


@pytest.mark.parametrize("expr", [
    'state["strict_contact"]', 'state["body_transfer"]', 'state["task_id"]',
    'state["camera_bias_xy_m"]', 'state["DynamicPickAndInsert"]', '575 / 1000',
    'open("report.json")', 'state.__class__',
])
def test_v4_ast_rejects_privileged_answers(expr):
    source = f"class SelfImproverPolicy:\n    def next_action(self, state):\n        return {expr}\n"
    with pytest.raises(ValueError):
        loop.SelfImproverPolicy(source, tasks.forbidden_literals())


def _public(data):
    text = json.dumps(data, allow_nan=False)
    for phrase in [c.name for c in tasks.WAVE1 + tasks.WAVE2 + tasks.DAY7] + [
        "T7_contact", "camera_bias_xy_m", "gripper_delay_s", "layout_id", "pos_error_xy_m",
        "task_id", "privileged_state", "scores", "clearance_m", "tilt_rad", "friction",
    ]:
        assert phrase not in text


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    path = tmp_path_factory.mktemp("v4")
    step, decide = mujoco.mj_step, loop.SelfImproverPolicy.next_action
    ticks = 0

    def measured(*args, **kwargs):
        nonlocal ticks
        ticks += kwargs.get("nstep", 1)
        return step(*args, **kwargs)

    def checked(self, state):
        _public(state)
        return decide(self, state)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mujoco, "mj_step", measured)
        patch.setattr(loop.SelfImproverPolicy, "next_action", checked)
        assert main(["vision-rsi", "--backend", "mock", "--output-dir", str(path)]) == 0
    report = json.loads((path / "report.json").read_text())
    history = json.loads((path / "improvement_history.json").read_text())
    return path, report, history, ticks


def test_backward_transfer_and_actual_handoff(experiment):
    _, report, _, _ = experiment
    assert report["mujoco"] == "3.3.6"
    transfer = report["backward_transfer"]
    assert transfer["target_training_steps"] == transfer["teacher_calls"] == 0
    assert transfer["calibration"]["steps"] == sum(p["steps"] for p in transfer["calibration"]["probes"]) > 0
    assert transfer["sr_gain"] > 0
    assert [t["layout_id"] for t in transfer["before"]["trials"]] == [
        t["layout_id"] for t in transfer["after"]["trials"]]
    memory = ScopedMemoryStore.from_dict(transfer["memory"])
    assert memory.blind_test_frozen and memory.read("body", "panda").confidence > 0
    assert memory.read("body", "panda").to_dict() == transfer["model"]
    demo = report["day5"]
    assert demo["end_to_end_training_steps"] == 0 < demo["contact_pretraining_steps"]
    assert demo["baseline"]["stage1_sr"] == 0
    assert demo["baseline"]["stage2_sr"] is None
    for t in demo["baseline"]["trials"]:
        assert not t["success"] and t["score"] == t["insert_steps"] == 0 and t["peak_force_n"] is None
    assert demo["composed"]["safe_sr"] > 0
    for t in demo["composed"]["trials"]:
        assert t["lifted"] and t["grasp_attempt_sim_time_s"] > 0 and t["contact_kind"] == "dagger"
        assert 0 < t["insert_steps"] == t["steps"] - t["pick_steps"]
        assert t["contact_steps"] and t["peak_force_n"] > 0
        assert math.hypot(*t["intercept_error_vec_m"]) > 0
        assert math.hypot(*t["lift_drift_vec_m"]) > 0
        for i, position in enumerate(t["pos_error_xy_m"]):
            assert position == pytest.approx(t["tip_offset_xy_m"][i] + tasks.DEMO.fault.camera_bias_xy_m[i]
                                             - demo["body"]["camera_bias_xy_m"][i])


def test_ledger_reconciles_every_physics_step(experiment):
    _, report, history, ticks = experiment
    day = report["day5"]
    total = report["backward_transfer"]["total_steps"] + day["contact_pretraining_steps"]
    total += day["body_calibration_steps"] + day["baseline"]["steps"] + day["composed"]["steps"]
    for wave in history.values():
        _public(wave)
        total += sum(h["trace"][-1]["steps_so_far"] for h in wave)
    for stage in report["waves"] + [report["meta_test"]]:
        for arm in stage["arms"].values():
            for row in arm.values():
                assert row["steps"] <= row["budget"]["steps"]
                assert row["calls"] == len(row["trace"]) - 1 <= row["budget"]["calls"]
                assert row["steps"] == sum(e["training_steps"] + e["validation_steps"] for e in row["trace"])
                for e in row["trace"]:
                    assert e["teacher_steps"] + e["branch_steps"] <= e["training_steps"]
                    assert 0 < e["training_steps"] + e["validation_steps"] <= e["cap"]
                assert row["audit_steps"] == sum(s["steps"] for s in row["scores"].values())
                total += row["steps"] + row["audit_steps"]
    assert total == ticks > 0


def test_cli_lineage_frozen_pairs_and_four_figures(experiment):
    path, report, history, _ = experiment
    assert report["integrity"]["verified"] and len(report["lineage"]) == 2
    assert list(history) == ["H0", "H1"]
    for i, entry in enumerate(report["lineage"]):
        assert entry["promoted"] and entry["diff"] == (path / f"U{i}_to_U{i+1}.diff").read_text()
        assert entry["parent_sha256"] == sha256((path / f"U{i}.py").read_bytes()).hexdigest()
        assert entry["candidate_sha256"] == sha256((path / f"U{i+1}.py").read_bytes()).hexdigest()
        assert entry["parent_sha256"] != entry["candidate_sha256"]
        assert all(h["parent_sha256"] == entry["parent_sha256"] for h in history[f"H{i}"])
        wave = report["waves"][i]
        assert wave["gate"]["passed"] and not wave["gate"]["force_violations"]
        assert not wave["gate"]["regressions"]
    assert set(report["waves"][1]["arms"]["U2"]) == {c.name for c in tasks.WAVE1 + tasks.WAVE2}
    blind = report["meta_test"]
    assert blind["blind_test_frozen"] and list(blind["arms"]) == ["U0", "U1", "U2"]
    f = json.loads((path / "figures.json").read_text())
    assert f == report["figures"] and set(f) == {f"figure{i}" for i in range(1, 5)}
    md = (path / "report.md").read_text()
    assert "R0(B)" in md and "R1(B)" in md and "Safe-SR" in md
    for key, rows in blind["arms"].items():
        assert set(rows) == {c.name for c in tasks.DAY7}
        for name, row in rows.items():
            ref = blind["arms"]["U0"][name]
            assert row["scores"]["0"] == ref["scores"]["0"]
            assert row["budget"] == ref["budget"] == report["budget"]
            end = row["scores"][row["final_version"]]
            assert row["safe_sr"] == mean(float(t["success"] and (t.get("peak_force_n") or 0) <= 18)
                                          for t in end["trials"])
            hits = [(i, e) for i, e in enumerate(row["trace"])
                    if row["scores"][str(e["active"])]["sr"] >= 0.8]
            cost = f["figure2"][key]["tasks"][name]
            assert cost == (dict(calls=hits[0][0], steps=hits[0][1]["steps_so_far"]) if hits else None)
        assert f["figure1"][key][-1]["sr"] == f["figure4"]["arms"][key]["sr"]
        assert f["figure3"][key]["intervention_rate"] == (
            sum(r["teacher_steps"] for r in rows.values()) / sum(r["steps"] for r in rows.values()))
    for i in (0, 1):
        old, new = (blind["arms"][f"U{j}"] for j in (i, i + 1))
        assert f["figure4"]["gains_pp"][f"R{i}"] == pytest.approx(
            mean(new[k]["delta_pp"] - old[k]["delta_pp"] for k in old))


def test_gate_rejects_peaks_and_forgetting(experiment):
    _, report, _, _ = experiment
    old, new = report["waves"][1]["arms"].values()
    gate = loop.promotion_gate(old, new, 0.1)
    assert not gate["passed"] and gate["force_violations"]
    reverse = loop.promotion_gate(new, old, 18)
    assert not reverse["passed"] and reverse["regressions"]
    assert not loop.promotion_gate(new, new, 18)["passed"]


def _fake_codex(tmp_path, monkeypatch, responses, *, leak=False):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(tmp_path))
    binary = tmp_path / "codex"
    denied = [case.name for case in tasks.WAVE1 + tasks.WAVE2 + tasks.DAY7] + [
        "scores", "layout_id", "T7_contact", "pos_error_xy_m", "camera_bias_xy_m",
        "privileged_state", "gripper_delay_s", "task_id", str(Path(__file__).resolve().parents[1])]
    binary.write_text(f'''#!{sys.executable}
import json, os, sys
from pathlib import Path
args = sys.argv
assert Path(args[args.index("-C")+1]) == Path.cwd() and list(Path.cwd().iterdir()) == []
assert args[args.index("--sandbox")+1] == "read-only"
assert args[args.index("-m")+1] == "gpt-6.3-astra"
assert not set(os.environ) & {{"PWD","CODEX_THREAD_ID","PYTHONPATH","OPENAI_API_KEY","CODEX_API_KEY"}}
assert {{"--ignore-rules","--ephemeral","--ignore-user-config",'model_reasoning_effort="high"'}} <= set(args)
prompt = sys.stdin.read()
assert not any(key in prompt for key in {denied!r})
payload = json.loads(prompt.split("\\n\\n", 1)[1])
n = len(payload["histories"])
assert "SelfImproverPolicy" in payload["parent_source"]
response = {responses!r}[n]
print(json.dumps(dict(type="item.completed", item=dict(type="agent_message", text=response))))
print(json.dumps(dict(type="turn.completed", usage=dict(input_tokens=12,output_tokens=9))))
if {leak!r}:
    print(json.dumps(dict(type="item.started",item=dict(type="command_execution",command="ls"))))
''')
    binary.chmod(0o700)


def test_two_isolated_evolution_turns_and_leak_abort(tmp_path, monkeypatch, experiment):
    path, report, history, _ = experiment
    responses = {len(tasks.WAVE1): (path / "U1.py").read_text(),
                 len(tasks.WAVE1 + tasks.WAVE2): (path / "U2.py").read_text()}
    _fake_codex(tmp_path, monkeypatch, responses)
    backend = loop.CodexBackend(IsolatedCodexProposer())
    policy = loop.SelfImproverPolicy(loop.U0, tasks.forbidden_literals())
    for i in range(2):
        waves = list(history.values())[:i+1]
        policy, stats = loop._evolve(policy, waves, report["budget"], backend)
        assert policy.digest == report["lineage"][i]["candidate_sha256"]
        assert stats == report["lineage"][i]["analysis"]
    assert len(backend.calls) == 2 and backend.audit()["usage"]["total_tokens"] == 42
    assert not backend.audit()["leakage_detected"]
    with pytest.raises(ValueError):
        loop._evolve(policy, list(history.values()), report["budget"], backend)
    assert len(backend.calls) == 2
    _fake_codex(tmp_path, monkeypatch, responses, leak=True)
    with pytest.raises(ValueError, match="audit"):
        loop._evolve(loop.SelfImproverPolicy(loop.U0), [history["H0"]], report["budget"], backend)
    assert backend.audit()["leakage_detected"]
