"""Offline evidence only. Never open a benchmark task or an existing experiment."""

import hashlib
import json
from pathlib import Path
import shutil
import uuid

import pytest
from PIL import Image

from franka_rsi.rsi.v14_autonomous_acquisition import acquirer, registry
from franka_rsi.rsi.v14_autonomous_acquisition import freeze as v14_freeze
from franka_rsi.rsi.v14_autonomous_acquisition.brain import MOCK_CANDIDATE
from franka_rsi.rsi.v14_autonomous_acquisition.local_runner import InMemoryRunner
from franka_rsi.rsi.v14_1_continuous_rsi import brain, freeze, snapshot
from franka_rsi.rsi.v14_1_continuous_rsi.scheduler import ContinuousRunner
from franka_rsi.rsi.v14_autonomous_acquisition.audit import AuditChain
from franka_rsi.rsi.v14_autonomous_acquisition.router import HOLD

BASE_TASK = "SYNTH-BASE"
BASE_PROMPT = "lift cobalt cylinder"
TASK_A = "SYNTH-A"
TASK_B = "SYNTH-B"


def read_json(path):
    return json.loads(Path(path).read_bytes())


def _tree(root):
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    """Exercise the actual V14 writer and audit format once, with synthetic frames."""
    root = tmp_path_factory.mktemp("mock_acquisition")
    k0 = registry.build_k0_registry(root / "K0")
    manifest = root / "v14_freeze.json"
    v14_freeze.create_freeze_manifest(k0.parent, manifest)
    work = root / "experiment"
    report = acquirer.run_acquisition(
        BASE_TASK,
        manifest,
        work_dir=work,
        brain_mode="mock",
        runner_mode="local",
        runner=InMemoryRunner(prompts={BASE_TASK: BASE_PROMPT}),
    )
    assert report["synthetic"] and report["outcome"] == "promoted"
    return work


@pytest.fixture
def k1(experiment, tmp_path):
    dest = tmp_path / "K1"
    snapshot.package_v14_k1_snapshot(experiment, dest)
    return dest


def test_recoverable_k1_has_exact_allowlist_and_hashes(k1, tmp_path, experiment):
    manifest = read_json(k1 / "snapshot_manifest.json")
    sha = manifest.pop("snapshot_sha256")
    assert hashlib.sha256(registry.canonical(manifest)).hexdigest() == sha
    assert manifest["version_label"] == "K1"
    assert manifest["dependency_summary"] and manifest["lineage"]
    rows = registry.load_registry(k1 / "registry.json")["skills"]
    assert {r["skill_id"] for r in rows[:-1]} == set(registry.SEEDS)
    assert all(r["origin"] == "k0_seed" for r in rows[:-1])
    new = rows[-1]
    assert new["stage"] == "experimental_candidate"
    assert new["task_id"] == BASE_TASK
    assert Path(new["module_path"]).parent == Path("promoted")
    assert registry.module_file(new).read_bytes() == MOCK_CANDIDATE.encode()
    for row in rows:
        assert (
            hashlib.sha256(registry.module_file(row).read_bytes()).hexdigest()
            == row["module_sha256"]
        )
    assert set(_tree(k1)) == {
        "registry.json",
        "snapshot_manifest.json",
        new["module_path"],
    }
    moved = shutil.copytree(k1, tmp_path / "other_checkout")
    assert snapshot.verify_snapshot(moved) == (True, [], sha)
    (moved / new["module_path"]).write_bytes(b"tampered")
    assert not snapshot.verify_snapshot(moved)[0]
    assert snapshot.verify_snapshot(k1)[0]
    with pytest.raises((FileExistsError, ValueError)):
        snapshot.package_v14_k1_snapshot(experiment, k1)


@pytest.mark.parametrize(
    "artifact",
    [
        "chain_head.json",
        "audit_chain.jsonl",
        "report.json",
        "registry_k1.json",
        "module",
    ],
)
def test_package_rejects_tampered_v14_evidence(experiment, tmp_path, artifact):
    work = shutil.copytree(experiment, tmp_path / "copy")
    if artifact == "module":
        target = next((work / "promoted").glob("*.py"))
        target.write_bytes(target.read_bytes() + b" ")
    elif artifact == "report.json":
        # Preserve the correct audit head but invalidate the report binding.
        report = read_json(work / artifact)
        registry.write_json(work / artifact, dict(report, task_id=TASK_A))
    else:
        target = work / artifact
        target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError):
        snapshot.package_v14_k1_snapshot(work, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_refined_module_history_and_immutable_parent(k1, tmp_path):
    original = _tree(k1)
    old = read_json(k1 / "registry.json")["skills"][-1]
    lesson = "Wait for a stable measured width before lifting."
    source = f"# Lesson: {lesson}\n{MOCK_CANDIDATE}".encode()
    entry = dict(
        old,
        module_sha256=registry.digest(source),
        stage="val_promoted",
        experience_card=lesson,
    )
    k2 = tmp_path / "K2"
    kwargs = dict(
        updated_entry=entry,
        changeset={"mode": "refine", "task_id": BASE_TASK},
        version_label="K2",
    )
    with pytest.raises(ValueError):
        snapshot.publish_successor_snapshot(k1, k2, module_bytes=b"wrong", **kwargs)
    assert not k2.exists()
    snapshot.publish_successor_snapshot(k1, k2, module_bytes=source, **kwargs)
    assert _tree(k1) == original
    assert snapshot.verify_snapshot(k2)[0]
    assert (
        read_json(k2 / "snapshot_manifest.json")["parent_snapshot_sha256"]
        == snapshot.verify_snapshot(k1)[2]
    )
    actual = read_json(k2 / "registry.json")["skills"]
    assert actual[:-1] == read_json(k1 / "registry.json")["skills"][:-1]
    child = actual[-1]
    assert child["parent_module_sha256"] == old["module_sha256"]
    assert child["revision"] == old["revision"] + 1
    assert (k2 / child["module_path"]).read_bytes() == source
    archive = next((k2 / "archive").rglob("*.py"))
    assert archive.read_bytes() == original[old["module_path"]]
    assert lesson in [
        c["experience_card"]
        for c in brain.experience_cards(BASE_PROMPT, k2 / "registry.json")
    ]
    archive.write_bytes(b"removed content")
    assert not snapshot.verify_snapshot(k2)[0]


@pytest.mark.parametrize(
    "field,value",
    [
        ("dev_seeds", [0, 1, 2]),
        ("val_seeds", [3, 7]),
        ("sealed_seeds", [4, 9, 10]),
        ("dev_seeds", [0, 1, 6]),
        ("val_seeds", [8, 7]),
        ("sealed_seeds", [5, 9, 10]),
        ("dev_seeds", [0, 0, 1]),
    ],
)
def test_reject_contaminated_splits(field, value):
    with pytest.raises(ValueError):
        freeze.validate_budget({**freeze.DEFAULT_BUDGET, field: value})


def test_documented_limits_and_frozen_configuration(k1, tmp_path):
    docs = Path(freeze.__file__).with_name("README.md").read_text()
    assert (
        json.loads(docs.split("```json", 1)[1].split("```", 1)[0])
        == freeze.DEFAULT_BUDGET
    )
    path = tmp_path / "freeze.json"
    manifest = freeze.create_freeze_manifest(k1, [TASK_A], path)
    assert manifest["budget"] == freeze.DEFAULT_BUDGET
    assert manifest["curriculum_tasks"] == [TASK_A]
    assert freeze.verify_freeze_manifest(path) == (True, [], manifest["freeze_sha256"])
    for data in (
        dict(manifest, curriculum_tasks=[TASK_B]),
        dict(manifest, budget=dict(manifest["budget"], max_total_candidates=17)),
    ):
        registry.write_json(path, data)
        assert not freeze.verify_freeze_manifest(path)[0]


@pytest.mark.parametrize("area", ["engine", "worker", "snapshot"])
def test_freeze_detects_single_byte_change_without_editing_real_sources(
    k1, tmp_path, monkeypatch, area
):
    path = tmp_path / "freeze.json"
    freeze.create_freeze_manifest(k1, [TASK_A], path)
    source = {
        "engine": Path(brain.__file__),
        "worker": Path(v14_freeze.__file__).with_name("_worker.py"),
        "snapshot": next((k1 / "promoted").glob("*.py")),
    }[area].resolve()
    original = Path.read_bytes

    def changed(p):
        raw = original(p)
        return raw + b" " if p.resolve() == source else raw

    monkeypatch.setattr(Path, "read_bytes", changed)
    ok, diffs, _ = freeze.verify_freeze_manifest(path)
    assert not ok and diffs


def _dev_episode(folder, seed):
    frames = folder / f"dev_{seed}"
    frames.mkdir(parents=True)
    for view in ("main", "wrist"):
        Image.new("RGB", (16, 16), (seed, 1, 2)).save(frames / f"pair_{view}.png")
    row = dict(
        keyframe="pair",
        state_sim_time_s=0.1,
        image_sim_time_s=0.1,
        phase="lift",
        state=[0.0] * 8,
        action=[0.0] * 8,
        tcp=[0.0] * 3,
    )
    (frames / "trace.jsonl").write_text(json.dumps(row) + "\n")
    return dict(
        seed=seed,
        split="dev",
        frames_dir=frames,
        score=10 + seed,
        status="failure",
        reason="missed",
        metrics={"distance": 0.1},
    )


def test_brain_refine_inputs_and_split_boundary(k1, tmp_path):
    dev = [_dev_episode(tmp_path / "parent", seed) for seed in (0, 1, 5)]
    model = brain.MockBrain(tokens=123)
    args = dict(
        mode="refine",
        prompt=BASE_PROMPT,
        parent_source=MOCK_CANDIDATE,
        cards=brain.experience_cards(BASE_PROMPT, k1 / "registry.json"),
    )
    result = model.generate(
        run_id=uuid.uuid4().hex,
        generation=1,
        output_dir=tmp_path / "good",
        parent_dev=dev,
        **args,
    )
    assert result.tokens == 123
    assert (result.workspace / "parent_skill.py").read_text() == MOCK_CANDIDATE
    for row in dev:
        folder = result.workspace / "observations" / "parent" / f"dev_{row['seed']}"
        assert read_json(folder / "feedback.json")["score"] == row["score"]
        assert len(list(folder.rglob("*.png"))) == 2
    for key in ("parent_dev", "feedback"):
        for bad in (
            dict(dev[0], seed=6),
            dict(dev[0], seed=10),
            dict(dev[0], split="val"),
        ):
            run_id = uuid.uuid4().hex
            with pytest.raises(ValueError):
                model.generate(
                    run_id=run_id,
                    generation=2,
                    output_dir=tmp_path / run_id,
                    **{**args, "parent_dev": dev, key: [bad, *dev[1:]]},
                )


PROMPTS = {
    BASE_TASK: BASE_PROMPT,
    TASK_A: "slide violet prism",
    TASK_B: "rotate amber dial",
}
CODE = "# Lesson: Pause to measure slip after contact.\n" + MOCK_CANDIDATE


class Scripted:
    """Supply telemetry at the runner boundary, retaining real route/digest checks."""

    def __init__(self, scores=None):
        self.calls = []
        self.scores = scores or (lambda task, seed, skill, path: 100 if skill else 0)
        self.interrupt = None
        self.offline = False

    def run(
        self,
        *,
        task_id,
        seed,
        registry_path,
        output_dir,
        readonly,
        difficulty,
        **kwargs,
    ):
        assert difficulty == "realtime"
        if self.interrupt == len(self.calls):
            self.interrupt = None
            raise KeyboardInterrupt
        self.calls.append((task_id, seed, readonly, str(registry_path)))
        if self.offline:
            raise RuntimeError("simulator unavailable")
        prompt = PROMPTS.get(task_id, task_id)
        side = registry.load_registry(registry_path)
        sid = registry.match_prompt(prompt, side)[0]
        skill = next((r for r in side["skills"] if r["skill_id"] == sid), None)
        value = self.scores(task_id, seed, skill, str(registry_path))
        details = value if isinstance(value, dict) else dict(score=value)
        folder = Path(output_dir)
        folder.mkdir(parents=True)
        trace = dict(
            prompt=prompt,
            episode_id=1,
            skill=sid,
            phase="act" if sid else HOLD,
            module_sha256=skill and skill["module_sha256"],
            router_ms=0.1,
        )
        with (folder / "trace.jsonl").open("w") as f:
            for t in (0, 2):
                f.write(
                    json.dumps(
                        dict(
                            trace,
                            keyframe=f"k{t}",
                            state_sim_time_s=t,
                            image_sim_time_s=t,
                        )
                    )
                    + "\n"
                )
                for view in ("main", "wrist"):
                    Image.new("RGB", (16, 16), (seed, t, 1)).save(
                        folder / f"k{t}_{view}.png"
                    )
        if not readonly:
            registry.write_json(
                folder / "gap_queue.jsonl",
                dict(kind="CapabilityGap", episode_id=1, prompt=prompt),
            )
        row = dict(
            trace,
            seed=seed,
            task_id=task_id,
            readonly=readonly,
            valid=True,
            reason=f"unique-seed-{seed}-reason",
            metrics={"distance": seed},
            status="success" if details["score"] == 100 else "failure",
            wall_s=0.001,
            rejected_replies=0,
            out_of_limit_count=0,
        )
        row.update(details)
        registry.write_json(folder / "summary.json", row)
        return row


def _engine(k1, tasks, *, budget=None, scores=None, model=None, runner=None):
    path = k1.parent / "freeze.json"
    if not path.exists():
        freeze.create_freeze_manifest(k1, tasks, path, budget=budget)
    return ContinuousRunner(
        path,
        k1.parent / "work",
        runner_mode="local",
        brain_mode="mock",
        brain=model or brain.MockBrain([CODE], tokens=7),
        runner=runner or Scripted(scores),
    )


def test_acquire_inherit_and_seal_once(k1):
    engine = _engine(k1, [TASK_A, TASK_B, TASK_A])
    state = engine.run_curriculum()
    jobs = state["completed_jobs"]
    assert [j["mode"] for j in jobs] == ["acquire", "acquire"]
    assert all(j["outcome"] == "val_promoted" and j["generation"] == 1 for j in jobs)
    assert state["used_tokens"] == 14 and state["used_candidates"] == 2
    k2, k3 = [Path(j["child_dir"]) for j in jobs]
    assert [k2.name, k3.name] == ["K2", "K3"]
    assert (
        snapshot.require_snapshot(k3)["parent_snapshot_sha256"]
        == snapshot.require_snapshot(k2)["snapshot_sha256"]
    )
    assert (
        read_json(k2 / "registry.json")["skills"]
        == read_json(k3 / "registry.json")["skills"][:-1]
    )
    cards = read_json(engine.brain.calls[1].workspace / "EXPERIENCE_CARDS.json")
    assert any("measure slip" in c["experience_card"] for c in cards)
    assert any(
        t == TASK_A and seed == 0 and "jobs/1/gen_1" in p
        for t, seed, ro, p in engine.runner.calls
    )
    assert all(seed in (0, 1, 5, 6, 7) for t, seed, ro, p in engine.runner.calls)
    mark = len(engine.runner.calls)
    report = engine.run_sealed()
    assert report["phase"] == "sealed_complete", report.get("reason")
    assert len(report["deployable"]) == 2 and report["synthetic"]
    assert all(ro for t, seed, ro, p in engine.runner.calls[mark:])
    assert all(r["sealed_delta"]["full"] == 3 for r in report["learning_efficiency"])
    assert len(engine.runner.calls) == report["used_sim_episodes"]
    assert (engine.work / "report.md").exists() and read_json(
        engine.work / "report.json"
    ) == report
    assert all(
        r["stage"] == "deployable"
        for r in read_json(Path(report["active_snapshot_dir"]) / "registry.json")[
            "skills"
        ][-2:]
    )
    assert all(
        r["stage"] == "val_promoted"
        for r in read_json(k3 / "registry.json")["skills"][-2:]
    )
    assert engine.run_sealed() == report
    assert engine.run_curriculum()["phase"] == "sealed_complete"
    assert len(engine.runner.calls) == report["used_sim_episodes"]
    assert AuditChain(engine.work).verify(report["audit_head"])


def test_mastered_no_model_calls(k1):
    engine = _engine(k1, [BASE_TASK])
    s = engine.run_curriculum()
    assert s["completed_jobs"][0]["outcome"] == "already_mastered"
    assert not engine.brain.calls and s["used_candidates"] == s["used_tokens"] == 0
    assert s["used_sim_episodes"] == 5 and all(r[2] for r in engine.runner.calls)


def test_refinement_and_validation_selection_no_leakage(k1):
    def scores(task, seed, skill, path):
        if task != BASE_TASK:
            return 100
        if skill["module_sha256"] == registry.digest(MOCK_CANDIDATE.encode()):
            return 20
        gen = skill["lineage"]["candidate_gen"]
        if seed in (6, 7):
            return 100 if seed == 6 else {1: 15, 2: 45, 3: 30}[gen]
        return 90 if gen == 1 else 80

    engine = _engine(
        k1, [BASE_TASK], scores=scores, budget={"max_candidates_per_task": 3}
    )
    s = engine.run_curriculum()
    job = s["completed_jobs"][0]
    assert job["mode"] == "refine" and job["generation"] == 2
    assert job["child_val"] == dict(full=1, mean=72.5, valid=2)
    assert len(engine.brain.calls) == 3
    for call in engine.brain.calls:
        assert (call.workspace / "parent_skill.py").read_text() == MOCK_CANDIDATE
        feedback = "\n".join(
            p.read_text() for p in call.workspace.rglob("feedback.json")
        )
        assert all(f"unique-seed-{n}-reason" in feedback for n in (0, 1, 5))
        assert all(f"unique-seed-{n}-reason" not in feedback for n in (6, 7, 8, 9, 10))
    assert not any(not r[2] for r in engine.runner.calls)


@pytest.mark.parametrize(
    "failure",
    ["regressed", "legacy", "rejected_replies", "out_of_limit_count", "mean_cpu_ms"],
)
def test_no_promotion_with_bad_val_or_legacy(k1, failure):
    def scores(task, seed, skill, path):
        if task == TASK_A:
            if not skill:
                return 0
            if seed == 6 and failure not in ("legacy", "regressed"):
                return {"score": 100, failure: 15}
            return 0 if failure == "regressed" and seed in (6, 7) else 100
        return 0 if failure == "legacy" and "gen_1" in path else 100

    before = _tree(k1)
    engine = _engine(k1, [TASK_A], scores=scores, budget={"max_candidates_per_task": 1})
    s = engine.run_curriculum()
    assert s["completed_jobs"][0]["outcome"] == "rolled_back_budget_exhausted"
    assert s["active_snapshot_dir"] == str(k1) and _tree(k1) == before
    assert not (engine.work / "snapshots").exists()
    assert not s["steps"]["jobs/0/gen_1/decision"]["passed"]


def test_resume_mid_dev_preserves_steps_and_audit(k1):
    runner = Scripted()
    runner.interrupt = 7
    engine = _engine(k1, [TASK_A, TASK_A], runner=runner)
    with pytest.raises(KeyboardInterrupt):
        engine.run_curriculum()
    partial = read_json(engine.work / "state.json")
    assert partial["used_candidates"] == 1 and partial["used_tokens"] == 7
    assert partial["used_sim_episodes"] == 8 and len(engine.brain.calls) == 1
    restarted = _engine(k1, [], runner=runner)
    state = restarted.run_curriculum()
    assert state["used_sim_episodes"] == len(runner.calls) + 1
    assert state["used_wall_s"] >= partial["used_wall_s"]
    assert not restarted.brain.calls and state["used_tokens"] == 7
    assert len(runner.calls) == len(set(runner.calls))
    assert len(state["completed_jobs"]) == 1
    assert state["completed_jobs"][0]["job_key"] == [
        TASK_A,
        partial["active_snapshot_sha256"],
        "acquire",
    ]
    assert restarted.run_curriculum() == state
    registry.write_json(engine.work / "state.json", dict(state, used_tokens=0))
    with pytest.raises(ValueError, match="integrity"):
        restarted.run_curriculum()


@pytest.mark.parametrize(
    "limits,count",
    [
        ({"max_candidates_per_task": 1}, 2),
        ({"max_total_candidates": 1}, 1),
        ({"max_tokens_per_candidate": 2, "max_candidates_per_task": 1}, 2),
        ({"max_tokens_per_task": 2}, 2),
        ({"max_total_tokens": 2}, 1),
        ({"max_candidate_wall_s": 1, "max_candidates_per_task": 1}, 2),
        ({"max_task_wall_s": 6}, 2),
        ({"max_batch_wall_s": 6}, 1),
    ],
)
def test_budget_post_hoc_generation_charges(k1, limits, count):
    model = brain.MockBrain([CODE], tokens=3, wall_s=10)
    if (
        "max_candidates_per_task" in limits
        and len(limits) == 1
        or "max_total_candidates" in limits
    ):
        model.candidates = ["import os"]
    engine = _engine(k1, [TASK_A, TASK_B], model=model, budget=limits)
    s = engine.run_curriculum()
    assert s["used_candidates"] == count == len(model.calls)
    assert s["used_tokens"] == count * 3 and s["used_wall_s"] >= count * 10
    assert s["active_snapshot_dir"] == str(k1)
    assert all(
        j["outcome"] == "rolled_back_budget_exhausted" for j in s["completed_jobs"]
    )


@pytest.mark.parametrize(
    "limits,episodes",
    [({"max_sim_episodes_per_task": 2}, 4), ({"max_total_sim_episodes": 3}, 3)],
)
def test_budget_episodes(k1, limits, episodes):
    engine = _engine(k1, [TASK_A, TASK_B], budget=limits)
    s = engine.run_curriculum()
    assert s["used_sim_episodes"] == episodes == len(engine.runner.calls)
    assert not engine.brain.calls
    assert engine.run_sealed()["phase"] == "sealed_incomplete"
    assert len(engine.runner.calls) == episodes


def test_consecutive_failure_halt(k1):
    runner = Scripted()
    runner.offline = True
    engine = _engine(k1, [TASK_A, TASK_B], runner=runner)
    s = engine.run_curriculum()
    assert s["phase"] == "halted_infra_failure"
    assert (
        s["used_sim_episodes"]
        == s["consecutive_infra_failures"]
        == len(s["failures"])
        == 3
    )
    assert engine.run_curriculum() == s and len(runner.calls) == 3
    assert s["active_snapshot_dir"] == str(k1)
    with pytest.raises(ValueError):
        engine.run_sealed()


def test_sandbox_failure_and_best_dev_fallback(k1):
    broken = MOCK_CANDIDATE.replace(
        "state = panda_state(obs)", "raise ValueError('broken')"
    )
    model = brain.MockBrain(["import os", broken, CODE], tokens=[1, 2, 3])

    def scores(task, seed, skill, path):
        if task == TASK_A and seed in (0, 1, 5) and skill:
            return 30
        return 100 if skill else 0

    engine = _engine(
        k1, [TASK_A], budget={"max_candidates_per_task": 3}, model=model, scores=scores
    )
    state = engine.run_curriculum()
    assert state["steps"]["jobs/0/gen_1/sandbox"]["ast_errors"]
    assert state["steps"]["jobs/0/gen_2/sandbox"]["runtime_errors"]
    assert state["used_candidates"] == 3 and state["used_tokens"] == 6
    assert state["completed_jobs"][0]["generation"] == 3


@pytest.mark.parametrize("failure", ["sealed", "legacy", "invalid", "net"])
def test_sealed_retains_validated_stage_if_not_deployable(k1, failure):
    task = BASE_TASK if failure == "net" else TASK_A

    def scores(t, seed, skill, path):
        if t != task:
            return 0 if failure == "legacy" and seed == 1 and "K2" in path else 100
        if not skill:
            return 0
        if seed in (8, 9, 10):
            if failure == "invalid" and seed == 10:
                return dict(score=100, valid=False)
            if failure == "sealed" and seed != 8:
                return 30
            return 100
        return 0 if "K1" in path else 100

    engine = _engine(k1, [task], scores=scores)
    state = engine.run_curriculum()
    assert state["completed_jobs"][0]["outcome"] == "val_promoted"
    report = engine.run_sealed()
    assert not report["deployable"] and report["phase"] == "sealed_complete"
    assert report["active_snapshot_sha256"] == state["active_snapshot_sha256"]
    assert bool(report["legacy_regressions"]) == (failure == "legacy")
    assert (
        read_json(Path(report["active_snapshot_dir"]) / "registry.json")["skills"][-1][
            "stage"
        ]
        == "val_promoted"
    )


def test_local_cli_cold_processes(experiment, tmp_path):
    from franka_rsi.rsi.v14_1_continuous_rsi.cli import main

    start, manifest, work = (
        str(tmp_path / name) for name in ("K1", "manifest.json", "work")
    )
    assert (
        main(["package-k1", "--v14-exp-a-dir", str(experiment), "--out-dir", start])
        == 0
    )
    assert (
        main(
            [
                "freeze",
                "--snapshot-dir",
                start,
                "--tasks",
                TASK_A,
                "--out-manifest",
                manifest,
            ]
        )
        == 0
    )
    assert main(["verify", "--freeze-manifest", manifest]) == 0
    args = ["--freeze-manifest", manifest, "--work-dir", work, "--runner-mode", "local"]
    assert main(["run-curriculum", *args, "--brain-mode", "mock"]) == 0
    assert main(["run-sealed", *args]) == 0
    state = read_json(Path(work) / "state.json")
    rows = [r for key, r in state["steps"].items() if key.startswith("sealed/")]
    assert rows and all(r["readonly"] for r in rows)
    assert len(set(r["pid"] for r in rows)) == len(rows)
    assert state["adjudication"]["deployable"]
    assert freeze.verify_freeze_manifest(manifest)[0]


def test_ambiguous_reveal_never_reopens(k1):
    engine = _engine(k1, [TASK_A])
    engine.run_curriculum()
    engine.runner.interrupt = len(engine.runner.calls) + 1
    with pytest.raises(KeyboardInterrupt):
        engine.run_sealed()
    count = len(engine.runner.calls)
    report = _engine(k1, [], runner=engine.runner).run_sealed()
    assert report["phase"] == "sealed_incomplete" and not report["deployable"]
    assert len(engine.runner.calls) == count
    assert report["learning_efficiency"][0]["sealed_delta"] is None


def test_invalid_validation_is_never_rerolled(k1):
    def score(task, seed, skill, path):
        if seed == 6 and skill:
            return dict(valid=False, score=100)
        return 100 if skill else 0

    engine = _engine(k1, [TASK_A], budget={"max_candidates_per_task": 1}, scores=score)
    s = engine.run_curriculum()
    assert s["active_snapshot_dir"] == str(k1)
    assert len([r for r in engine.runner.calls if r[1] == 6]) == 2
    assert not s["steps"]["jobs/0/gen_1/decision"]["passed"]


def test_resume_post_append_journal(k1, monkeypatch):
    from franka_rsi.rsi.v14_1_continuous_rsi import checkpoint

    engine = _engine(k1, [BASE_TASK])
    original = checkpoint.write_json

    def interrupt(path, value):
        if Path(path).name == "state.json" and "jobs/0/dev_1" in value["steps"]:
            raise KeyboardInterrupt
        return original(path, value)

    with monkeypatch.context() as m:
        m.setattr(checkpoint, "write_json", interrupt)
        with pytest.raises(KeyboardInterrupt):
            engine.run_curriculum()
    assert len(engine.runner.calls) == 2
    state = _engine(k1, [], runner=engine.runner).run_curriculum()
    assert state["used_sim_episodes"] == len(engine.runner.calls) == 5
    assert not (engine.work / ".pending.json").exists()


def test_refining_an_atomic_route_uses_isolated_successor(k1):
    task = freeze.FREEZE_SPEC["legacy_tasks"][0]

    def score(task_id, seed, skill, path):
        if task_id == task and skill["origin"] == "k0_seed":
            return 30
        return 100

    engine = _engine(k1, [task], scores=score, budget={"max_candidates_per_task": 1})
    state = engine.run_curriculum()
    job = state["completed_jobs"][0]
    assert job["outcome"] == "val_promoted" and job["mode"] == "refine"
    child = Path(job["child_dir"]) / "registry.json"
    sid = registry.match_prompt(task, child)[0]
    assert sid != task and sid == job["skill_id"]
    assert registry.match_prompt(task, k1 / "registry.json")[0] == task
    assert snapshot.verify_snapshot(k1)[0]
