"""Train-only L5 rewriting, immutable evidence and a real one-shot CLI acceptance run."""

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import pytest

from franka_rsi.main import main
from franka_rsi.rsi import l5_evolution as l5, scene_generator
from franka_rsi.rsi.boundary import T0_IMMUTABLE_PATHS, verify_t0_integrity
from franka_rsi.rsi.capability_kb import FailureKnowledgeBase
from franka_rsi.rsi.curriculum import _frozen_policies
from franka_rsi.rsi.dynamic_tools import visual_travel
from franka_rsi.rsi.l5_evaluation import evaluate_pool
from franka_rsi.rsi.toolbox import ImprovementHistory, LearningToolSpec


def _read(path):
    return json.loads(path.read_text())


def _internal(seed):
    return scene_generator.AutoSceneGenerator(seed, internal_only=True).generate(("precise_execution",), 3)[0]


def test_fail_closed_split_and_identifiers(tmp_path, monkeypatch):
    def deny():
        pytest.fail("external fixtures accessed while learning")

    monkeypatch.setattr(scene_generator, "external_blind_benchmark_specs", deny)
    monkeypatch.setattr(l5.task_registry, "external_blind_benchmark_specs", deny)
    runner = l5.OpenEndedEvolutionRunner(tmp_path)
    with pytest.raises(PermissionError):
        runner._blind({})
    spec = _internal(400)
    kb = FailureKnowledgeBase(tmp_path / "failure_kb.json")
    for contaminated in (replace(spec, is_external_blind=True), replace(spec, task_id="external-03"),
                         replace(spec, params=dict(spec.params, seed=11))):
        with pytest.raises(PermissionError):
            l5._check_pool([contaminated])
        with pytest.raises(PermissionError):
            evaluate_pool([contaminated], {"U2": None}, {}, [], kb, trials=1)
    with pytest.raises(PermissionError):
        l5._check_pool([spec], [spec])
    runner._opened = True
    with pytest.raises(FileExistsError):
        runner.run()
    assert not kb.events


@pytest.mark.parametrize("literal", ['"external-01"', '"ExTERNAL_00012"', '"auto-34343434343434343434"',
                                     ".000293", "0.615", "12345678"])
def test_anti_specialization(literal):
    parent = _frozen_policies(())["U2"]
    with pytest.raises(ValueError):
        l5._validate_candidate(parent.source + f"        fixed = {literal}\n", parent, parent.forbidden)


def test_signed_visual_model_and_specs():
    for name, description in l5.PUBLIC_TOOLS.items():
        assert LearningToolSpec(name, (description,), 50).to_dict()["tool_name"] == name
    stamps = [i / 20 for i in range(11)]
    for sign in (-1, 1):
        points = [(t, .3 + sign * (.02 * t - .03 * t**2)) for t in stamps]
        assert visual_travel(points, .5) == pytest.approx(-sign * .0125)


def test_fake_codex_rejections_and_physical_gate(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_THREAD_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    binary = tmp_path / "fake-codex"
    runner = l5.OpenEndedEvolutionRunner(tmp_path / "run", backend="codex", fast=True)
    runner.codex.proposer.codex_bin = str(binary)
    runner.pool, runner.reserve = [_internal(150)], [_internal(151)]
    runner.kb = FailureKnowledgeBase(runner.output / "failure_kb.json")
    runner.training = FailureKnowledgeBase(runner.output / "training_kb.json")
    runner.manifest = l5.compute_t0_manifest_hashes(runner.guard.repo_root)
    runner.weights, _ = l5.pretrain(runner.kb)
    (runner.output / "rejected_candidates").mkdir()
    parent = _frozen_policies(())["U2"]
    baseline = runner._measure(runner.pool, "pool", parent, training=True)
    validation = runner._measure(runner.reserve, "reserve", parent)
    runner.evidence = l5._evidence(runner.pool, baseline, 3)
    bad = 'class SelfImproverPolicy:\n    def next_action(self, state):\n        return {"tool":"stop","rationale":"skip"}\n'
    for attempt, source in enumerate(("import os\n", bad), 1):
        binary.write_text(f"""#!{sys.executable}
import json, sys, os
from pathlib import Path
args=sys.argv
assert args[args.index("--sandbox")+1]=="read-only"
assert '--ephemeral' in args and 'service_tier="fast"' in args
assert not list(Path.cwd().iterdir()) and 'PWD' not in os.environ
payload=sys.stdin.read().split("\\n\\n",1)[1]
assert not any(k in payload for k in ['auto-', 'external-', 'seed', 'params":', 'reserve', 'task_id'])
data=json.loads(payload)
assert data['histories'][0]['history'] and data['fingerprints'] and data['parent_source']
print(json.dumps(dict(type='item.completed', item=dict(type='agent_message', text={source!r}))))
print(json.dumps(dict(type='turn.completed', usage=dict(input_tokens=11,cached_input_tokens=2,output_tokens=7))))
""")
        binary.chmod(0o700)
        info, result = runner._attempt(3, attempt, parent, baseline, validation, [])
        assert not info["promoted"] and result == parent
        if attempt == 2:
            assert "force_overload" in info["reason"]
        path = runner.output / info["archive"]
        assert path.with_suffix(".py").read_text() == source
        assert source.splitlines()[0] in path.with_suffix(".diff").read_text()
        assert _read(path.with_suffix(".json"))["reason"] == info["reason"]
    audit = _read(runner.output / "codex_audit.json")
    assert not audit["leakage_detected"] and audit["usage"]["total_tokens"] == 36
    rejected = [e for e in FailureKnowledgeBase(runner.output / "failure_kb.json").events
                if e["kind"] == "rejected_candidate"]
    assert len(rejected) == 2 and rejected[-1]["details"]["source"] == bad
    assert all(e["details"]["diff"] and e["details"]["reason"] for e in rejected)


def test_physical_rejection_retained(tmp_path):
    spec = _internal(253)
    # A centred, wide socket should be trivial even to v0. Give it a valid
    # generator content ID, so it must go through both physical arms.
    spec = replace(spec, params=dict(spec.params, pos_error_xy_m=(0., 0.), clearance_m=.003, tilt_rad=0.))
    key = json.dumps((spec.domain_family, spec.capability_axes, spec.difficulty_tier,
                      spec.to_dict()["params"], spec.safe_peak_force_n), sort_keys=True)
    spec = replace(spec, task_id="auto-" + sha256(key.encode()).hexdigest()[:20])
    path = tmp_path / "failure_kb.json"
    verifier = l5.SolvabilityVerifier(FailureKnowledgeBase(path), trials=2, internal_only=True)
    result = verifier.verify(spec)
    assert result.rejection_reason == "trivial" and result.sim_steps_spent > 0
    event = FailureKnowledgeBase(path).events[-1]
    assert event["kind"] == "rejected_scene" and event["spec"] == spec.to_dict()
    assert len(event["details"]["baseline"]) == len(event["details"]["oracle"]) == 2


def test_full_mock_lineage_and_freeze(tmp_path, monkeypatch):
    # Optionally retain this exact CLI run as the experiment artifact.
    output = Path(os.environ.get("FRANKA_L5_MOCK_DIR", tmp_path / "mock-u5"))
    seen = []
    original = l5.task_registry.external_blind_benchmark_specs

    def guarded():
        assert not seen and _read(output / "freeze.json")["blind_test_frozen"] is True
        assert all((output / f"U{i}.py").is_file() for i in range(6))
        seen.append(True)
        return original()

    def forbidden():
        pytest.fail("Training attempted to inspect external fixtures")

    monkeypatch.setattr(l5.task_registry, "external_blind_benchmark_specs", guarded)
    monkeypatch.setattr(scene_generator, "external_blind_benchmark_specs", forbidden)
    monkeypatch.setattr(l5.IsolatedCodexProposer, "propose", lambda *a: pytest.fail("Paid backend in mock"))
    assert main(["l5-evolve", "--backend", "mock", "--output-dir", str(output)]) == 0
    assert seen == [True]
    report = _read(output / "report.json")
    assert report["blind_test_frozen"] and report["retain_all_failures"] and report["integrity"]["verified"]
    assert report["mujoco"] == "3.3.6" and report["budget"] == {"calls": 3, "steps": 30000}
    assert verify_t0_integrity(l5.BoundaryEnforcer().repo_root, report["integrity"]["files"])
    for name in ("l5_evolution", "l5_evaluation", "l5_report", "l5_contact", "l5_tools"):
        assert f"franka_rsi/rsi/{name}.py" in T0_IMMUTABLE_PATHS
    assert (output / "l5_curves.png").read_bytes().startswith(b"\x89PNG")
    assert "95%" in (output / "report.md").read_text()
    assert len(report["recursive_gains"]) == 5 and report["paired_bootstrap"]["resamples"] == 10000
    policies = _frozen_policies(())
    assert list(report["arms"]) == ["v0", *(f"U{i}" for i in range(6))]
    for name, rows in report["arms"].items():
        if name != "v0":
            source = (output / f"{name}.py").read_text()
            assert sha256(source.encode()).hexdigest() == report["policy_sha256"][name]
            if name in policies:
                assert policies[name].source == source
            if name != "U0":
                before = f"U{int(name[1:])-1}"
                diff = (output / f"{before}_to_{name}.diff").read_text()
                assert diff == l5._diff((output / f"{before}.py").read_text(), source, name)
        assert len(rows) == 12 and rows.keys() == report["arms"]["v0"].keys()
        for row in rows.values():
            assert len(row["trials"]) == 3 and row["steps"] > 0 and row["calls"] <= 3
            history = ImprovementHistory.from_dict(row["history"])
            assert sum(e.budget_spent for e in history.entries) == row["adaptation_steps"] <= 30000
            assert row["safe_sr"] == sum(t["safe_success"] for t in row["trials"]) / 3
    training = FailureKnowledgeBase(output / "training_kb.json")
    assert not any(e["is_external_blind"] for e in training.events)
    internal = {e["spec"]["task_id"] for e in training.events}
    assert not internal.intersection(report["reserve"]) and not internal.intersection(report["arms"]["v0"])
    events = FailureKnowledgeBase(output / "failure_kb.json").events
    assert len(events) == sum(report["event_counts"].values())
    assert [e for e in events if e["kind"] == "force_overload"]
    assert all("params" not in e["spec"] for e in events if e["is_external_blind"])
    previous = None
    for i, wave in enumerate(report["waves"], 3):
        assert i == wave["wave"]
        assert previous is None or previous == wave["pool_before"]
        previous = wave["pool_after"]
        assert len(previous) - len(wave["pool_before"]) == wave["accepted"]
        assert wave["parent_sha256"] == report["policy_sha256"][f"U{i-1}"]
        assert wave["sha256"] == report["policy_sha256"][f"U{i}"]
        assert wave["promoted"] == (wave["sha256"] != wave["parent_sha256"])
        for a in wave["attempts"]:
            if a["promoted"]:
                assert not a["training"]["reasons"] and not a["validation"]["reasons"]
            else:
                assert _read(output / (a["archive"] + ".json"))["reason"] == a["reason"]
    assert report["failure_counts"]["rejected_candidate"] == sum(
        not a["promoted"] for w in report["waves"] for a in w["attempts"])
    assert report["failure_counts"]["rejected_scene"] >= sum(
        w["candidates"] - w["accepted"] for w in report["waves"])
