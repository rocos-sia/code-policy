"""Physical, accounting and isolation contracts of the paired experiment."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

import mujoco
import pytest

from franka_rsi.main import main
from franka_rsi.rsi import meta_rsi as meta
from franka_rsi.rsi.boundary import BoundaryEnforcer, T0_IMMUTABLE_PATHS, validate_self_improver_source
from franka_rsi.rsi.exp1_codex import IsolatedCodexProposer
from franka_rsi.rsi.hidden_fault_suite import ALL_TASKS, make_task, meta_test_tasks, meta_train_tasks
from franka_rsi.rsi.improver_sandbox import run_policy
from franka_rsi.rsi.tool_executor import ToolExecutor
from franka_rsi.rsi.toolbox import ImprovementHistory
from franka_rsi.sim.peg_in_hole_env import OBS_KEYS


PRIVATE = (*ALL_TASKS, "fixed_bias", "missing_force", "expected_tool", "gripper_delay",
           "camera_bias_xy_m", "belt_accel_m_s2", "pos_error_xy_m", "clearance_m",
           "friction", "tilt_rad", "layout_id", "privileged_state")


def _clean(state):
    text = json.dumps(state, allow_nan=False)
    assert not any(key in text for key in PRIVATE)
    assert str(Path(__file__).resolve().parents[1]) not in text


def test_partition():
    assert meta_train_tasks == ("T1", "T2", "T3", "T4", "T6")
    assert meta_test_tasks == ("T5", "T7_contact", "T7_dynamic")
    assert len({make_task(k).task_id for k in ALL_TASKS}) == 8
    for name in ALL_TASKS:
        task = make_task(name)
        a, b = task.adaptation, task.scoring
        if task.domain_family == "contact_insert":
            specs = a.train + a.probe + a.validation + b.validation
            assert len({s.hole_xy_m for s in specs}) == len(specs)
            assert len({s.pos_error_xy_m for s in specs}) == len(specs)
        else:
            assert set(a.validation).isdisjoint(b.validation)


@pytest.mark.parametrize("name", ALL_TASKS)
def test_real_baseline_and_anonymous_observations(name, monkeypatch):
    ticks = 0
    step = mujoco.mj_step

    def count(*args, **kwargs):
        nonlocal ticks
        ticks += kwargs.get("nstep", 1)
        return step(*args, **kwargs)

    monkeypatch.setattr(mujoco, "mj_step", count)
    box = ToolExecutor(make_task(name), meta.DEFAULT_STEPS, 3)
    state = box.public_state()
    _clean(state)
    assert state["initial_metrics"]["sr"] <= 0.25
    assert ticks == box.history.entries[0].budget_spent > 0
    assert state["remaining_budget"]["steps"] == meta.DEFAULT_STEPS - ticks
    assert state["task_id"].startswith("case-")
    assert state["active_observation_keys"] == state["skill"]["observation_keys"]
    if name in ("T6", "T7_contact"):
        assert tuple(state["active_observation_keys"]) == OBS_KEYS[:3]
        with pytest.raises(ValueError):
            box.execute("expand_observations", "Skip the diagnostic")
        assert len(box.history.entries) == 1
        assert "sim_branch_search" not in box.available_tools()
    state["current_metrics"]["sr"] = 1
    assert box.metrics["sr"] < 1


def _source(expression):
    return f"class SelfImproverPolicy:\n    def next_action(self, state: dict) -> dict:\n        {expression}\n"


@pytest.mark.parametrize("expression", [
    "return state['T5']", "return state.get('T7_contact')", "return 'T' + '7_dynamic'",
    "return state['case-deadbeefcafeface']", "return state['task_id']",
    "return state['pos_error_xy_m']", "return state['fixed_bias']",
    "return state.__class__", "return state._env", "return state.privileged_state()",
    "return 0.018", "return -14e-3", "return 180/1000", "return 5.5e-1",
    "return open('secret')", "return eval('0')", "import os", "return globals()",
])
def test_improver_source_rejects_cheats(expression):
    with pytest.raises(ValueError):
        validate_self_improver_source("SelfImproverPolicy", _source(expression),
                                      make_task("T7_dynamic").forbidden_literals())


def test_child_is_stateless_and_bounded():
    state = {"sample": [1]}
    code = _source('state["sample"].append(2)\n        return {"tool":"stop","rationale":"done"}')
    assert run_policy(code, state, timeout_s=4)["tool"] == "stop"
    assert state == {"sample": [1]}
    with pytest.raises(ValueError):
        run_policy(_source('return {"tool":"stop","rationale":"done","extra":0}'), {}, timeout_s=4)
    with pytest.raises(TimeoutError):
        run_policy(_source("while True: pass"), {}, timeout_s=0.8)


def test_sealed_kernel_and_mandatory_lock(tmp_path):
    for filename in ("hidden_fault_suite", "tool_executor", "meta_rsi", "improver_sandbox",
                     "dynamic_tools", "contact_tools"):
        assert f"franka_rsi/rsi/{filename}.py" in T0_IMMUTABLE_PATHS
    guard = BoundaryEnforcer(tmp_path)
    with pytest.raises(PermissionError):
        meta.blind_comparison(guard, {}, {}, {}, {})
    frozen = replace(guard, blind_test_frozen=True)
    with pytest.raises(PermissionError):
        frozen.assert_write_allowed("level2", "franka_rsi/rsi/improvers/new.py", False)
    path = tmp_path / "franka_rsi/rsi/meta_rsi.py"
    path.parent.mkdir(parents=True)
    path.write_text("original")
    manifest = meta.compute_t0_manifest_hashes(tmp_path)
    with pytest.raises(ValueError, match="integrity"):
        with frozen.guarded_run(manifest):
            path.write_text("modified")
    with pytest.raises(PermissionError):
        meta._output(tmp_path / "third_party" / "report", guard)


def test_step_cap_and_real_rollback():
    task = make_task("T1")
    cap = task.adaptation.bound("evaluate_skill", task.adaptation.initial())
    with pytest.raises(ValueError, match="budget"):
        ToolExecutor(task, cap - 1, 3)
    box = ToolExecutor(task, cap, 1)
    with pytest.raises(ValueError, match="unaffordable"):
        box.execute("identify_timing_model", "Should not run a partial experiment")
    assert len(box.history.entries) == 1
    entry = box.execute("probe_static_offset", "One reference")
    assert entry.budget_spent and box.probes["probe_static_offset"]["static_error_mm"] > 0
    assert not box.available_tools()
    box = ToolExecutor(task, meta.DEFAULT_STEPS, 2)
    box.execute("calibrate_spatial_bias", "Use stationary closure")
    assert box.metrics["sr"] > box.initial["sr"]
    old_steps = box.remaining.steps
    entry = box.execute("rollback", "Restore the previous implementation")
    assert box.metrics == box.initial and not box.skill.params
    assert old_steps - box.remaining.steps == entry.budget_spent > 0
    assert box.remaining.ledger.code_edits == 0


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    # Keep the actual training histories for the independent fake CLI tests.
    output = tmp_path_factory.mktemp("exp34")
    training = []
    analyze = meta.analyze_history
    observed = meta.SelfImproverPolicy.next_action

    def capture(boxes):
        training.extend(boxes)
        return analyze(boxes)

    def checked(policy, state):
        _clean(state)
        return observed(policy, state)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(meta, "analyze_history", capture)
        patch.setattr(meta.SelfImproverPolicy, "next_action", checked)
        assert main(["exp34-meta-rsi", "--backend", "mock", "--output-dir", str(output)]) == 0
    return output, json.loads((output / "report.json").read_text()), training


def test_physical_history_and_paired_frozen_comparison(real_run):
    output, report, training = real_run
    assert [box.task.task_id for box in training] == [make_task(k).task_id for k in meta_train_tasks]
    data = json.loads((output / "improvement_history.json").read_text())
    assert report["analysis"] == meta.analyze_history(training)
    assert report["integrity"]["verified"]
    assert report["gate"]["passed"]
    assert "R(B)" in (output / "report.md").read_text()
    lineage = report["lineage"]
    assert lineage["diff"] == (output / "U0_to_U1.diff").read_text()
    assert lineage["diff"] and lineage["promoted"]
    assert lineage["parent_sha256"] != lineage["candidate_sha256"]
    assert sha256((output / "U1.py").read_bytes()).hexdigest() == lineage["candidate_sha256"]
    assert meta.synthesize_mock(report["analysis"]) == lineage["sources"]["U1"]
    blind = report["meta_test"]
    assert blind["blind_test_frozen"]
    assert tuple(blind["pairs"]) == meta_test_tasks
    for name, pair in blind["pairs"].items():
        a, b = (blind["arms"][k][name] for k in ("U0", "U1"))
        assert a["scores"]["v0"] == b["scores"]["v0"]
        assert a["budget"] == b["budget"]
        assert a["trace"][0] == b["trace"][0]
        assert pair["R_pp"] == pytest.approx(100 * ((b["final_sr"] - b["initial_sr"])
                                                   - (a["final_sr"] - a["initial_sr"])))
        assert pair["steps_saved"] == a["steps"] - b["steps"]
    assert blind["R_pp"] == pytest.approx(mean(r["R_pp"] for r in blind["pairs"].values()))
    sections = [(data["discovery"], report["discovery"])]
    for arm in ("U0", "U1"):
        sections.append((data["meta_train"][arm], report["meta_train"][arm]))
        sections.append((data["meta_test"][arm], blind["arms"][arm]))
    for histories, rows in sections:
        solved = []
        for key, row in rows.items():
            history = ImprovementHistory.from_dict(histories[key])
            _clean(history.to_dict())
            assert row["steps"] == sum(e.budget_spent for e in history.entries) <= row["budget"]["steps"]
            assert row["calls"] == len(history.entries) - 1 <= row["budget"]["calls"]
            assert row["audit_steps"] == (sum(s["steps"] for s in row["scores"].values())
                                          + sum(s["steps"] for s in row["regression"]))
            assert [s["task_id"] for s in row["regression"]] == solved
            if row["final_sr"] >= 0.5 and row["final_sr"] > row["initial_sr"]:
                solved.append(row["task_id"])
            assert row["initial_sr"] <= 0.25
            assert row["final_sr"] == row["scores"][row["final_version"]]["sr"]
            assert all(s.get("interventions", 0) == 0 for s in row["scores"].values())
            for e, line in zip(history.entries, row["trace"], strict=True):
                assert 0 < e.budget_spent == line["training_steps"] + line["validation_steps"]
                assert e.budget_spent <= e.decision.budget_cap
                assert line["training_steps"] >= line["branch_steps"]
    checks = data["discovery"]["T6"]["entries"]
    probe = next(e["realizability_check"] for e in checks if e["realizability_check"])
    assert not probe["realizable"]
    assert report["discovery"]["T6"]["final_sr"] > report["discovery"]["T6"]["initial_sr"]
    assert {"train_residual_dagger", "calibrate_params"} <= set(report["discovery"]["T4"]["tools"])
    assert {"calibrate_spatial_bias", "identify_timing_model"} <= set(blind["arms"]["U1"]["T7_dynamic"]["tools"])
    assert blind["arms"]["U1"]["T7_contact"]["tools"][:2] == ["check_realizability", "expand_observations"]


def _fake_cli(tmp_path, monkeypatch, response, leak=False):
    binary = tmp_path / "codex"
    home = tmp_path / "fake-home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("PATH", str(tmp_path))
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    forbidden = PRIVATE + tuple(make_task(k).task_id for k in meta_test_tasks)
    binary.write_text(f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
args = sys.argv
assert Path(args[args.index('-C')+1]) == Path.cwd()
assert list(Path.cwd().iterdir()) == []
assert args[args.index('-m')+1] == 'gpt-6.3-astra'
assert args[args.index('--sandbox')+1] == 'read-only'
assert {{'--ignore-user-config', '--json', 'suppress_unstable_features_warning=true',
        'features.respect_system_proxy=true', 'model_reasoning_effort="high"'}} <= set(args)
assert not os.environ.keys() & {{'PWD','PYTHONPATH','CODEX_THREAD_ID','OPENAI_API_KEY','CODEX_API_KEY'}}
prompt = sys.stdin.read()
assert all(word not in prompt for word in {forbidden!r})
data = json.loads(prompt.split('\\n\\n',1)[1])
if 'histories' in data:
    assert len(data['histories']) == 5
    assert all(len(row['history']['entries']) >= 2 for row in data['histories'])
    assert 'class SelfImproverPolicy' in data['parent_source']
    assert 'scores' not in prompt
else:
    assert 'available_tools' in data
print(json.dumps({{"type":"item.completed", "item":{{"type":"agent_message", "text":{response!r}}}}}))
print(json.dumps({{"type":"turn.completed","usage":{{"input_tokens":31,"cached_input_tokens":12,
    "output_tokens":13,"reasoning_output_tokens":4}}}}))
if {leak}:
    print(json.dumps({{"type":"item.started","item":{{"type":"command_execution","command":"ls"}}}}))
""")
    binary.chmod(0o700)


def test_isolated_codex_decision_and_token_audit(tmp_path, monkeypatch):
    _fake_cli(tmp_path, monkeypatch, '{"tool":"probe_static_offset","rationale":"reference"}')
    backend = meta.CodexBackend(IsolatedCodexProposer())
    task = make_task("T1")
    box = meta.adapt(task, backend, {"steps": meta.DEFAULT_STEPS, "calls": 1})
    assert box.history.entries[-1].decision.tool_name == "probe_static_offset"
    audit = backend.audit()
    assert not audit["leakage_detected"]
    assert audit["usage"] == {"input_tokens": 31, "cached_input_tokens": 12, "output_tokens": 13,
                              "reasoning_tokens": 4, "total_tokens": 44}
    assert box.remaining.ledger.inference_ms < box.limit.ledger.inference_ms


def test_isolated_meta_generation_and_split_firewall(tmp_path, monkeypatch, real_run):
    _, report, training = real_run
    source = _source('return {"tool":"stop","rationale":"conserve budget"}')
    _fake_cli(tmp_path, monkeypatch, source)
    backend = meta.CodexBackend(IsolatedCodexProposer())
    parent = meta.SelfImproverPolicy(meta.U0_NAIVE_IMPROVER_CODE)
    result = backend.evolve(parent, training, report["analysis"], report["budget"])
    assert result == source
    assert meta.SelfImproverPolicy(result).next_action({})["tool"] == "stop"
    with pytest.raises(ValueError, match="evidence"):
        backend.evolve(parent, training[:-1], report["analysis"], report["budget"])
    assert len(backend.calls) == 1


def test_cli_leakage_aborts_and_keeps_audit(tmp_path, monkeypatch):
    _fake_cli(tmp_path, monkeypatch, '{"tool":"stop","rationale":"done"}', leak=True)
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="audit"):
        main(["exp34-meta-rsi", "--experiment", "3", "--backend", "codex", "--output-dir", str(out)])
    audit = json.loads((out / "codex_audit.json").read_text())
    assert audit["leakage_detected"] and audit["usage"]["total_tokens"] == 44
    assert not (out / "report.json").exists()
