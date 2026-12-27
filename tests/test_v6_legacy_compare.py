"""Compatibility tests use temporary archives and independent ledger roots."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from franka_rsi.rsi.boundary import BoundaryEnforcer, compute_t0_manifest_hashes
from franka_rsi.rsi.v6 import legacy_compare as legacy
from franka_rsi.rsi.v6.protocol import Ledger, digest, read, save, sha


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    """Tiny software-only receipts. The production worker is exercised separately."""
    monkeypatch.setattr(legacy, "ROOT", tmp_path)
    registry = tmp_path / "franka_rsi/rsi/task_registry.py"
    registry.parent.mkdir(parents=True)
    registry.write_text("fixture")
    weights = [[1.0]]
    manifest = dict(t0_sha256="fixture", baseline={})
    for arm, (branch, version) in legacy.ARCHIVES.items():
        path = tmp_path / "logs/l5-open-ended" / branch
        path.mkdir(parents=True)
        code = path / f"{version}.py"
        code.write_text(arm)
        hashes = {version: sha(code)}
        save(
            path / "freeze.json",
            dict(manifest_sha256="fixture", library_sha256=digest(weights), policy_sha256=hashes),
        )
        manifest["baseline"][branch] = dict(hashes=hashes, t0="fixture")
    save(tmp_path / "manifest.json", manifest)
    (tmp_path / "ledger.jsonl").touch()
    exp = SimpleNamespace(path=tmp_path, ledger=Ledger(tmp_path, create=True), requests=[])
    specs = legacy.external_blind_benchmark_specs()[::4]
    monkeypatch.setattr(legacy, "external_blind_benchmark_specs", lambda: specs)

    def pretrain(kb):
        kb.record_trials(specs[1], [dict(steps=5)], policy="fixture")
        return weights, dict(steps=5, teacher_steps=2)

    def launch(request):
        exp.requests.append(request)
        train = bool(request["source"])
        return dict(
            steps=6,
            adaptation_steps=4 if train else 0,
            teacher_steps=int(train),
            calls=int(train),
            trace=[dict(tool="fixture")] if train else [],
            support=[dict(label="fixture", trials=[dict(steps=4)])] if train else [],
            trials=[dict(steps=2, success=train, safe_success=train) for _ in range(3)],
            overloads=0,
            safe_sr=float(train),
        )

    monkeypatch.setattr(legacy.l5, "pretrain", pretrain)
    monkeypatch.setattr(legacy.l5, "_launch", launch)
    return exp


def test_legacy_pairs_are_isolated_and_restarts_skip_settled_units(experiment, monkeypatch):
    exp = experiment

    def interrupt_after_receipt(path, report):
        save(path, report)
        if len(report["batches"]) == 3:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(legacy, "save", interrupt_after_receipt)
        with pytest.raises(KeyboardInterrupt):
            legacy.run(exp)
    exp.ledger = Ledger(exp.path)
    report = legacy.run(exp)
    assert report["status"] == "complete"
    assert report["steps"] == exp.ledger.state["run"] == 5 + 3 * (6 + 10 * 2)
    assert len(exp.requests) == 9
    for i in range(0, 9, 3):
        group = exp.requests[i : i + 3]
        assert [r["source"] for r in group] == [None, "live_u3", "mock_u5"]
        assert all(r["spec"] == group[0]["spec"] and r["weights"] == [[1.0]] for r in group)
        assert all(r["budget"] == dict(steps=120000, calls=12) for r in group)
    assert report["summary"]["live_u3"]["teacher_steps"] == 3
    before = sha(exp.ledger.log)
    assert legacy.run(exp) == report
    assert sha(exp.ledger.log) == before and len(exp.requests) == 9
    (exp.path / "legacy.json").unlink()
    with pytest.raises(PermissionError, match="receipt"):
        legacy.run(exp)


def test_tampered_source_fails_before_physics(experiment):
    exp = experiment
    (exp.path / "logs/l5-open-ended/live-codex-u5/U3.py").write_text("changed")
    with pytest.raises(PermissionError, match="freeze"):
        legacy.run(exp)
    assert exp.ledger.state["run"] == 0


def test_changed_trial_blocks_resume(experiment):
    exp = experiment
    legacy.run(exp)
    path = exp.path / "legacy.json"
    result = read(path)
    result["batches"][1]["row"]["trials"][0]["safe_success"] = True
    save(path, result)
    with pytest.raises(PermissionError, match="receipt"):
        legacy.run(exp)


def test_interrupted_unsettled_legacy_reservation(experiment):
    exp = experiment
    exp.ledger.reserve("legacy/pretrain", 8640)
    with pytest.raises(PermissionError, match="reservation"):
        legacy.run(exp)
    assert exp.ledger.state["run"] == 8640 and not exp.requests


def test_missing_archive_is_unscored(experiment):
    exp = experiment
    (exp.path / "logs/l5-open-ended/mock-u5/U5.py").unlink()
    report = legacy.run(exp)
    assert report["status"] == "partial" and report["plan"]["missing"] == ["mock_u5"]
    assert set(report["summary"]) == {"v0", "live_u3"}


def test_worker_failure_retains_cost_and_denominator(experiment, monkeypatch):
    exp = experiment
    launch = legacy.l5._launch

    def failed(request):
        if request["source"] == "live_u3" and len(exp.requests) == 1:
            return dict(error="fixture interruption", failed_tool="worker")
        return launch(request)

    monkeypatch.setattr(legacy.l5, "_launch", failed)
    report = legacy.run(exp)
    result = report["summary"]["live_u3"]
    assert report["status"] == "partial" and result["safe_sr"] is None
    assert result["assigned"] == 9 and result["n"] == 6
    assert report["batches"][2]["error"] == "fixture interruption"
    assert report["batches"][2]["conservative_charge"]
    assert report["steps"] == exp.ledger.state["run"] <= legacy.CAP


def test_budget_does_not_reset_on_restart(experiment, monkeypatch):
    exp = experiment
    monkeypatch.setattr(legacy, "CAP", 12_000)
    report = legacy.run(exp)
    assert report["status"] == "budget_exhausted"
    assert report["steps"] == 11
    assert legacy.run(exp) == report
    assert len(exp.requests) == 1


def test_disabled_wrist_assembly_cannot_enter_l5(experiment, monkeypatch):
    spec = legacy.external_blind_benchmark_specs()[-1]
    unsafe = replace(spec, params=dict(spec.params, missing_force=True))
    monkeypatch.setattr(legacy, "external_blind_benchmark_specs", lambda: [unsafe])
    with pytest.raises(PermissionError, match="commissioned wrist"):
        legacy.run(experiment)
    assert not experiment.requests


def test_original_worker_in_fresh_process():
    host = BoundaryEnforcer()
    spec = legacy.external_blind_benchmark_specs()[4].to_dict()
    spec["task_id"] = "software-test"
    spec["params"]["seed"] = 65123400
    spec["params"]["pos_error_xy_m"] = [0.001, 0.002]
    with host.guarded_run(compute_t0_manifest_hashes(host.repo_root)):
        result = legacy._trial(spec, None, None)
    assert result["calls"] == result["teacher_steps"] == result["adaptation_steps"] == 0
    assert result["steps"] == result["score_steps"] > 0
    assert len(result["row"]["trials"]) == 3
