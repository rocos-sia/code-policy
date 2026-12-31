"""Only historical Dev data, toy prompts and synthetic controllers are used."""

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from franka_rsi.rsi.v14_autonomous_acquisition import local_runner, registry, router
from franka_rsi.rsi.v14_autonomous_acquisition.audit import AuditChain
from franka_rsi.rsi.v14_1_continuous_rsi import brain as old_brain, freeze as old_freeze
from franka_rsi.rsi.v14_1_continuous_rsi.checkpoint import InfrastructureHalt
from franka_rsi.rsi.v14_1_continuous_rsi.snapshot import require_snapshot
from franka_rsi.rsi.v15_meta_rsi import brain, freeze, meta_archive, snapshot
from franka_rsi.rsi.v15_meta_rsi.freeze import TASKS, U0
from franka_rsi.rsi.v15_meta_rsi.improver_api import validate_output
from franka_rsi.rsi.v15_meta_rsi.improver_sandbox import (
    ImproverSandbox,
    verify_improver_file,
)
from franka_rsi.rsi.v15_meta_rsi.meta_evolver import evolve_u1, MockMetaBrain
from franka_rsi.rsi.v15_meta_rsi.paired import PairedMetaExperiment
from franka_rsi.rsi.v15_meta_rsi.runner import startup_failure
from franka_rsi.rsi.v15_meta_rsi.scheduler import MetaArmRunner

PROMPTS = dict(
    zip(
        TASKS,
        [
            "rotate cobalt prism",
            "slide jade cylinder",
            "raise amber cube",
            "turn ivory wheel",
        ],
    )
)
MODES = dict(brain_mode="mock", runner_mode="local")


def evolved():
    return (
        U0.read_text()
        .replace(
            "return {}",
            'return {"mode":mode, "causes":[t["reject_reason"] for t in attempt_history], "drift":len(parent_dev or [])}',
        )
        .replace('return ""', 'return "Check contact drift."')
        .replace(
            '"repeat_seeds": []', '"repeat_seeds": [0] if remaining_episodes else []'
        )
        .replace(
            "return existing_memory", 'return existing_memory + [{"lesson":outcome}]'
        )
        .replace(
            "return skill_cards[:max_items]",
            "return (failure_memory[-1:] + skill_cards)[:max_items]",
        )
    )


@pytest.fixture(scope="module")
def locks(tmp_path_factory):
    root = tmp_path_factory.mktemp("v15")
    f = root / "freeze_manifest.json"
    freeze.create_freeze_manifest(f)
    meta = MockMetaBrain(
        [evolved().replace("Check contact drift.", "SEALED_CANARY"), evolved()]
    )
    record = evolve_u1(f, root / "u1", brain=meta)
    assert record["attempt"] == 2
    assert (
        meta.calls == [sorted(["IMPROVER_API.md", U0.name, meta_archive.ARCHIVE])] * 2
    )
    return f, root / "u1/u1_manifest.json"


@pytest.fixture
def offline(monkeypatch):
    """Keep InMemoryRunner's deployment, scoring and traces, inline its test transport."""

    def inline(command, *, input, cwd, **kwargs):
        assert command[-1] == local_runner.__name__
        path, out, prompt, seed, readonly, interval = json.loads(input)
        assert readonly
        row = local_runner._simulate(
            Path(cwd) / path, out, prompt, seed, readonly, interval
        )
        return SimpleNamespace(returncode=0, stdout=json.dumps(row))

    monkeypatch.setattr(local_runner, "subprocess", SimpleNamespace(run=inline))
    monkeypatch.setattr(router.V14Router, "prewarm", lambda self: None)
    original = router.load_skill_class

    class Hold:
        last_trace = {"phase": "hold", "tcp": [0, 0, 0]}

        def __call__(self, obs):
            return {"actions": [obs["state"]]}

    def load(row):
        return Hold if row["origin"] == "v14_acquired" else original(row)

    monkeypatch.setattr(router, "load_skill_class", load)


def read(path):
    return json.loads(path.read_bytes())


def test_paired(locks, offline, tmp_path):
    f, u = locks
    work = tmp_path / "pair"
    order = []

    class Recording(local_runner.InMemoryRunner):
        def run(self, **kw):
            if "/dev_0/" in str(kw["output_dir"]) and "gen_" not in str(
                kw["output_dir"]
            ):
                order.append((kw["task_id"], self is runners[1]))
            return super().run(**kw)

    runners = [
        Recording(prompts=PROMPTS, scores={1: {8: 0}}),
        Recording(prompts=PROMPTS),
    ]

    def pair():
        return PairedMetaExperiment(
            f,
            u,
            work,
            **MODES,
            runners=runners,
            brains=[brain.MockBrain(tokens=10), brain.MockBrain(tokens=12)],
        )

    p = pair()

    def stop(task):
        raise KeyboardInterrupt

    p.arms["arm_u1"].run_one_task = stop
    with pytest.raises(KeyboardInterrupt):
        p.run_paired()
    assert len(read(work / "arm_u0/state.json")["completed_jobs"]) == 1
    assert not (work / "arm_u1/state.json").exists()
    p = pair()
    with pytest.raises((ValueError, FileNotFoundError)):
        p.run_sealed()
    data = p.run_paired()
    assert order == [(t, i) for t in TASKS for i in (False, True)]
    assert data["synthetic"] and data["R"]["final_full"] == 4
    assert data["R"]["final_sr"] == pytest.approx(1 / 3)
    assert data["R"]["tokens"] == 8 and data["R"]["episodes"] == 4
    assert data["R"]["legacy_failures"] == 0
    assert data["R"]["retention"] == 0
    assert all(t["final_full"] == 1 for t in data["R_by_task"].values())
    assert [t["memory_entries"] for t in data["decisions"]["arm_u1"]] == [1, 2, 3, 4]
    assert read(work / "arm_u0/failure_memory.json") == []
    assert len(read(work / "arm_u1/failure_memory.json")) == 4
    for name, arm in p.arms.items():
        assert AuditChain(arm.work).verify()
        assert data["arms"][name]["phase"] == "sealed_complete"
        assert len(data["arms"][name]["legacy_comparisons"]) == 12
        assert all(
            r["readonly"] for k, r in arm.steps.items() if k.startswith("sealed/")
        )
        assert (arm.work / "snapshots/K8/snapshot_manifest.json").exists()
        assert (arm.work / "improver_trace.jsonl").read_bytes()
    assert (work / "paired_report.md").is_file()
    counts = [len(r.calls) for r in runners]
    assert pair().run_paired() == read(work / "paired_report.json") == data
    assert counts == [len(r.calls) for r in runners]


def test_k4(tmp_path):
    target = tmp_path / "K4"
    m = snapshot.package_k4(out_dir=target)
    assert m == require_snapshot(snapshot.K4) == snapshot.require_k4(target)
    assert not m["synthetic"] and len(m["lineage"]) == 4
    rows = registry.load_registry(target / "registry.json")["skills"]
    assert len(rows) == 9 and set(registry.SEEDS) == {c["skill_id"] for c in rows[:6]}
    assert [
        (c["task_id"], c["revision"], c["module_sha256"][:8]) for c in rows[6:]
    ] == [
        ("BASKET-RECOVER-01", 2, "6d2bfe42"),
        ("BOOK-EXTRACT-01", 1, "0d776c30"),
        ("CUP-BOUNCE-01", 1, "2985a795"),
    ]
    assert all(c["stage"] == "experimental_candidate" for c in rows[6:])
    assert all(
        b"TRACK-PACK-01" not in p.read_bytes() for p in target.rglob("*") if p.is_file()
    )
    with pytest.raises(FileExistsError):
        snapshot.package_k4(out_dir=target)
    (target / rows[-1]["module_path"]).write_text("changed")
    with pytest.raises(ValueError):
        require_snapshot(target)


def test_meta_lock_and_archive(locks, tmp_path):
    f, u = locks
    frozen = freeze.require_freeze(f)
    assert frozen["curriculum_tasks"] == TASKS
    assert frozen["model"] == {
        "model": "gpt-6.3-astra",
        "model_reasoning_effort": "high",
    }
    assert frozen["budget"]["max_sim_episodes_per_task"] == 44
    assert frozen["budget"]["max_batch_wall_s"] == 43200
    assert meta_archive.export_archive(tmp_path) == frozen["archive_sha256"]
    path = tmp_path / meta_archive.ARCHIVE
    assert all(
        t not in path.read_text()
        for t in TASKS + meta_archive.HISTORICAL + ["/home/", "/tmp/", "TRACK-PACK-01"]
    )
    cases = meta_archive.replay_fixtures(path)
    assert len(cases) == 4 and cases[2]["outcome"] == "rolled_back"
    assert all(
        c["parent_dev"][0]["trace_summary"] and "replay_change" not in c for c in cases
    )
    assert read(u.parent / "attempt_1/rejected.json")
    assert u.with_name("improver_u1.py").read_text() == evolved()
    assert b"+        return" in u.with_name("u0_to_u1.diff").read_bytes()
    assert evolve_u1(f, u.parent, brain=MockMetaBrain([])) == read(u)
    with pytest.raises(ValueError):
        freeze.verify_u1_manifest(u, "x")
    dest = shutil.copytree(u.parent, tmp_path / "copy")
    policy = dest / "improver_u1.py"
    policy.chmod(0o600)
    policy.write_text("changed")
    with pytest.raises(ValueError):
        freeze.verify_u1_manifest(dest / u.name, frozen["freeze_sha256"])
    manifest = Path(shutil.copy(f, tmp_path))
    path.write_text("{}\n")
    assert not freeze.verify_freeze_manifest(manifest)[0]
    shutil.copy(f.with_name(meta_archive.ARCHIVE), tmp_path)
    data = read(manifest)
    data["budget"]["max_total_candidates"] = 999
    registry.write_json(manifest, data)
    assert not freeze.verify_freeze_manifest(manifest)[0]


@pytest.mark.parametrize(
    "statement",
    [
        "import os",
        "import socket",
        "from numpy import load",
        "import pathlib",
        "open('file')",
        "eval('1')",
        "exec('1')",
        "compile('1','x','eval')",
        "__import__('sys')",
        "int.__mro__",
        "import ruabench",
        "import numpy as np\nnp.fromfile('file')",
        "import json\njson.__dict__",
    ],
)
def test_forbidden(tmp_path, statement):
    source = tmp_path / "bad.py"
    source.write_text(statement + "\n" + U0.read_text())
    with pytest.raises(ValueError):
        ImproverSandbox(source)


@pytest.mark.parametrize(
    "value",
    TASKS
    + [
        "/etc/passwd",
        "/home/dev/log",
        "C:\\file",
        "secret",
        "sk-abcdefgh",
        "isaaclab",
        "ruabench",
        "omni",
        "pxr",
        "Val_score",
        "Sealed",
        "TRACK-PACK-01",
        "x" * 4001,
    ],
)
def test_leaks(value):
    with pytest.raises(ValueError):
        validate_output("compose_brief", value, {})


def test_limits_and_worker(tmp_path):
    for key, value in [
        ("diagnose_dev", {"a": "x" * 16384}),
        ("diagnose_dev", {"key": {"seed": 8}}),
        ("diagnose_dev", {"score": 4}),
        ("distill_outcome", [{"text": "seed"}]),
        ("distill_outcome", [{"lesson": "too many"}] * 25),
        ("distill_outcome", [{"grade": 89}]),
        ("distill_outcome", [{"lesson": "replay 80"}]),
        *[
            (
                "plan_dev_verification",
                dict(repeat_seeds=seeds, validate_now=True, reject_reason=""),
            )
            for seeds in ([True], [1, 1], [0, 1, 5], [6], [9])
        ],
    ]:
        with pytest.raises(ValueError):
            validate_output(key, value, {})
    file = tmp_path / "dev.py"
    args = dict(
        mode="acquire",
        prompt="lift",
        probe_summary=None,
        parent_dev=None,
        attempt_history=[],
    )
    for expr in (
        '{"x":"a"*50000}',
        '{"x":"val_"+"trace"}',
        '{"m":"sec"+"ret"}',
        '{"x":sum(range(10**12))}',
    ):
        file.write_text(U0.read_text().replace("return {}", "return " + expr))
        with pytest.raises(ValueError):
            ImproverSandbox(file, timeout_s=0.3).call("diagnose_dev", **args)
    file.write_text(
        "import numpy as np\n"
        + U0.read_text().replace("return {}", 'return {"x":float(np.mean([1,3]))}')
    )
    assert ImproverSandbox(file).call("diagnose_dev", **args) == {"x": 2}
    with pytest.raises(ValueError):
        ImproverSandbox(file).call(
            "diagnose_dev", **dict(args, probe_summary={"seed": 7})
        )


def test_u0_workspace_and_hooks(tmp_path, offline):
    sandbox = verify_improver_file(U0)
    prompt = PROMPTS[TASKS[0]]
    cards = old_brain.experience_cards(prompt, snapshot.K4 / "registry.json")
    trials = [
        dict(key=k, dev=dict(full=f, mean=m))
        for k, f, m in [("a", 0, 85), ("b", 1, 60), ("c", 1, 70)]
    ]
    assert sandbox.call(
        "rank_for_validation", trials=trials, parent_dev_metrics={}
    ) == ["c", "b", "a"]
    probe = tmp_path / "probe"
    local_runner.InMemoryRunner(prompts=PROMPTS).run(
        task_id=TASKS[0],
        seed=0,
        registry_path=snapshot.K4 / "registry.json",
        output_dir=probe,
        readonly=False,
    )
    args = dict(
        run_id="synthetic",
        generation=1,
        mode="acquire",
        prompt=prompt,
        cards=cards,
        probe_dir=probe,
    )
    old = old_brain.MockBrain().generate(output_dir=tmp_path / "old", **args)
    new = brain.MockBrain().generate(
        output_dir=tmp_path / "new", diagnosis={}, improver_brief="", **args
    )
    assert old.prompt == new.prompt and old.input_digest == new.input_digest
    assert not (new.workspace / "observations/diagnosis.json").exists()
    assert read(new.workspace / "EXPERIENCE_CARDS.json") == cards


def test_repeats_and_memory(locks, offline, tmp_path):
    f, u = locks

    class Flaky(local_runner.InMemoryRunner):
        def run(self, **kwargs):
            result = super().run(**kwargs)
            path = str(kwargs["output_dir"])
            if "/gen_1/repeat_" in path:
                result.update(score=0, status="failure")
            if "/val_" in path:
                result["reason"] = "VAL_CANARY"
            return result

    runner = Flaky(prompts=PROMPTS)
    writer = brain.MockBrain()
    arm = MetaArmRunner(
        f, tmp_path, u1_manifest=u, runner=runner, brain=writer, **MODES
    )
    s = arm.run_one_task(TASKS[0])
    assert s["completed_jobs"][0]["generation"] == 2
    assert "jobs/0/gen_1/val_6" not in arm.steps
    assert s["usage"][TASKS[0]]["sim_episodes"] == 6 + 2 * (3 + 1) + 2
    assert (
        "Unstable Dev repeat"
        in (writer.calls[1].workspace / "observations/diagnosis.json").read_text()
    )
    assert "Check contact drift." in writer.calls[1].prompt
    runner.scores = {g: {6: 0, 7: 0} for g in range(1, 5)}
    s = arm.run_one_task(TASKS[1])
    assert s["completed_jobs"][1]["outcome"].startswith("rolled_back")
    assert s["failure_memory"] == [{"lesson": "promoted"}, {"lesson": "rolled_back"}]
    assert s["active_snapshot_dir"] == s["completed_jobs"][0]["child_dir"]
    assert s["usage"][TASKS[1]]["sim_episodes"] <= 44
    trace = (tmp_path / "improver_trace.jsonl").read_text()
    assert all(
        x not in trace for x in TASKS + ["VAL_CANARY", "TRACK-PACK-01", "/home/"]
    )
    assert "rank_for_validation" in trace
    assert read(writer.calls[2].workspace / "EXPERIENCE_CARDS.json")[0] == {
        "experience_card": "promoted"
    }
    with pytest.raises(ValueError):
        MetaArmRunner(f, tmp_path, **MODES).run_one_task(TASKS[2])


def test_startup_and_halt(locks, tmp_path):
    row = dict(
        valid=False, status="invalid", reason="policy or simulator process failed"
    )
    assert startup_failure(row, b"") and startup_failure(dict(row, reason=""), b"")
    assert not startup_failure(row, b"{}\n")
    for override in (
        dict(valid=True),
        dict(policy_error=True),
        dict(reason="policy error"),
        dict(ticks=1),
    ):
        assert not startup_failure(dict(row, **override), b"")

    class Crash(local_runner.InMemoryRunner):
        def run(self, **kw):
            self.calls.append(kw)
            target = kw["output_dir"]
            target.mkdir(parents=True)
            (target / "trace.jsonl").touch()
            return dict(
                row,
                task_id=kw["task_id"],
                seed=kw["seed"],
                readonly=kw["readonly"],
                difficulty="realtime",
                wall_s=0,
            )

    for i, u in enumerate([None, locks[1]]):
        runner = Crash()
        arm = MetaArmRunner(
            locks[0], tmp_path / str(i), runner=runner, u1_manifest=u, **MODES
        )
        with pytest.raises(InfrastructureHalt):
            arm.run_one_task(TASKS[0])
        assert len(runner.calls) == 3 and arm.state["used_sim_episodes"] == 3
        assert arm.state["phase"] == "halted_infra_failure"


def test_archived_freezes():
    for module, folder, expected in [
        (
            old_freeze.v14,
            "v14_frozen_k0",
            "bf4f79fa23923a4802b3f5f77a706d829de5d68e48d4470db4f72e5ba892a3f7",
        ),
        (
            old_freeze,
            "v14_1_frozen",
            "88c93b57c4c3f7f9ea4d906662497703f85ba356a8cd70c4f04e5051dc591425",
        ),
    ]:
        assert module.verify_freeze_manifest(
            registry.ROOT / "skill_library" / folder / "freeze_manifest.json"
        ) == (True, [], expected)


def test_documented_budget_and_gate_limit(locks, tmp_path):
    docs = (freeze.ENGINE / "README.md").read_text()
    fence = chr(96) * 3
    assert (
        json.loads(docs.split(fence + "json")[1].split(fence)[0])
        == freeze.DEFAULT_BUDGET
    )
    bad = MockMetaBrain(["import os"])
    for _ in range(2):
        with pytest.raises(ValueError, match="rejected all"):
            evolve_u1(locks[0], tmp_path, brain=bad)
    assert len(bad.calls) == 3
    assert not (tmp_path / "u1_manifest.json").exists()


def test_raw_canary_and_fallback_order(tmp_path):
    file = tmp_path / "echo.py"
    file.write_text(
        U0.read_text().replace("return {}", 'return {"echo":probe_summary["metrics"]}')
    )
    with pytest.raises(ValueError, match="canary"):
        verify_improver_file(file)
    with pytest.raises(ValueError):
        validate_output(
            "rank_for_validation",
            ["g1", "g1"],
            dict(trials=[{"key": "g1"}, {"key": "g2"}]),
        )


def test_transient_startup_then_completed_invalid(locks, tmp_path, offline):
    class Recover(local_runner.InMemoryRunner):
        attempts = 0

        def run(self, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                target = kwargs["output_dir"]
                target.mkdir(parents=True)
                (target / "trace.jsonl").touch()
                return dict(
                    task_id=kwargs["task_id"],
                    seed=kwargs["seed"],
                    valid=False,
                    readonly=True,
                    status="invalid",
                    reason="policy or simulator process failed",
                    wall_s=0,
                )
            result = super().run(**kwargs)
            if self.attempts == 2:
                result.update(
                    valid=False,
                    status="invalid",
                    reason="policy error",
                    infrastructure_error=True,
                )
            return result

    runner = Recover(prompts=PROMPTS)
    arm = MetaArmRunner(locks[0], tmp_path, runner=runner, **MODES)
    state = arm.run_one_task(TASKS[0])
    assert state["used_sim_episodes"] == runner.attempts == 6
    assert state["used_candidates"] == 0
    assert len(state["failures"]) == 1
    assert not state["steps"]["jobs/0/dev_0"]["valid"]
    assert arm.run_one_task(TASKS[0]) == state and runner.attempts == 6


def test_interrupted_after_checked_episode(offline, locks, tmp_path):
    f, _ = locks
    runner = local_runner.InMemoryRunner(prompts=PROMPTS)
    arm = MetaArmRunner(f, tmp_path, runner=runner, **MODES)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    arm.record = interrupt
    with pytest.raises(KeyboardInterrupt):
        arm.run_one_task(TASKS[0])
    assert len(runner.calls) == 1
    arm = MetaArmRunner(f, tmp_path, runner=runner, **MODES)
    with arm.session():
        row = arm.episode("jobs/0/dev_0", snapshot.K4 / "registry.json", TASKS[0], 0)
        assert row["valid"] and arm.state["used_sim_episodes"] == 1
        assert len(runner.calls) == 1


def test_meta_launcher_mounts_only_evidence(monkeypatch, tmp_path):
    from franka_rsi.rsi.v15_meta_rsi import meta_evolver as meta

    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    (home / ".codex/auth.json").write_text("{}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(meta.shutil, "which", lambda name: "/opt/client/bin/codex")
    ws = tmp_path / "ws"
    ws.mkdir()

    class Client:
        returncode = 0

        def __init__(self, command, env, **kwargs):
            assert command[0] == "bwrap"
            names = [
                Path(command[i + 1]).name
                for i, c in enumerate(command)
                if c == "--ro-bind" and Path(command[i + 1]).parent == ws
            ]
            assert sorted(names) == sorted(
                ["IMPROVER_API.md", U0.name, meta_archive.ARCHIVE]
            )
            config = (Path(env["CODEX_HOME"]) / "config.toml").read_text()
            assert 'model = "gpt-6.3-astra"' in config
            assert 'model_reasoning_effort = "high"' in config
            assert (
                "respect_system_proxy = true" in config and "service_tier" not in config
            )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def communicate(self, request, timeout):
            assert not any(k.encode() in request for k in TASKS)
            return b"", b""

    monkeypatch.setattr(meta.subprocess, "Popen", Client)
    meta.MetaBrain().generate(ws, 1)
