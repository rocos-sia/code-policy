"""Only historical Dev data, toy prompts and synthetic controllers are used."""

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from franka_rsi.rsi.v14_autonomous_acquisition import local_runner, registry, router
from franka_rsi.rsi.v14_autonomous_acquisition.audit import AuditChain
from franka_rsi.rsi.v15_meta_rsi import freeze as previous
from franka_rsi.rsi.v15_1_closed_loop_meta_rsi import (
    brain,
    freeze,
    meta_archive,
    snapshot,
    closed_loop_evolver as meta,
)
from franka_rsi.rsi.v15_1_closed_loop_meta_rsi.freeze import (
    BLIND_TASKS as TASKS,
    META_VAL_TASKS,
    U0,
)
from franka_rsi.rsi.v15_1_closed_loop_meta_rsi.improver_api import validate_output
from franka_rsi.rsi.v15_1_closed_loop_meta_rsi.improver_sandbox import ImproverSandbox
from franka_rsi.rsi.v15_1_closed_loop_meta_rsi.paired import PairedClosedLoopExperiment
from franka_rsi.rsi.v15_1_closed_loop_meta_rsi.scheduler import ClosedLoopArmRunner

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
        .replace(
            'return ""',
            'return "Change contact." if external_retry else "Check contact drift."',
        )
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

    # Temporary files retain atomic replace and journal semantics. No disk flush
    # is needed for these in-process interruption tests.
    monkeypatch.setattr("os.fsync", lambda fd: None)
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


def test_paired(frozen, offline, tmp_path):
    f, u = frozen, select(frozen, tmp_path / "meta", True)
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
        return PairedClosedLoopExperiment(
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

    p.arms["arm_u1_star"].run_one_task = stop
    with pytest.raises(KeyboardInterrupt):
        p.run_paired()
    assert len(read(work / "arm_u0/state.json")["completed_jobs"]) == 1
    assert not (work / "arm_u1_star/state.json").exists()
    p = pair()
    with pytest.raises((ValueError, FileNotFoundError)):
        p.run_sealed()
    data = p.run_paired()
    assert order == [(t, i) for t in TASKS for i in (False, True)]
    assert data["meta_val_comparison"] == read(u)["meta_val_comparison"]
    assert data["diff"] == u.with_name("u0_to_u1_star.diff").read_text()
    assert data["synthetic"] and data["R"]["final_full"] == 4
    assert data["R"]["final_sr"] == pytest.approx(1 / 3)
    assert data["R"]["tokens"] == 8 and data["R"]["episodes"] == 4
    assert data["R"]["legacy_failures"] == 0
    assert data["R"]["retention"] == 0
    assert all(t["final_full"] == 1 for t in data["R_by_task"].values())
    assert [t["memory_entries"] for t in data["decisions"]["arm_u1_star"]] == [
        1,
        2,
        3,
        4,
    ]
    assert read(work / "arm_u0/failure_memory.json") == []
    assert len(read(work / "arm_u1_star/failure_memory.json")) == 4
    for name, arm in p.arms.items():
        assert AuditChain(arm.work).verify()
        assert data["arms"][name]["phase"] == "sealed_complete"
        assert len(data["arms"][name]["legacy_comparisons"]) == 18
        assert not data["arms"][name]["legacy_regressions"]
        assert set(
            r["seed"]
            for k, r in arm.steps.items()
            if k.startswith("sealed/") and r["task_id"] in TASKS
        ) >= {8, 9, 10}
        assert all(
            r["readonly"] for k, r in arm.steps.items() if k.startswith("sealed/")
        )
        assert (arm.work / "snapshots/K8/snapshot_manifest.json").exists()
        assert (arm.work / "improver_trace.jsonl").read_bytes()
    assert (work / "paired_report.md").is_file()
    counts = [len(r.calls) for r in runners]
    assert pair().run_paired() == read(work / "paired_report.json") == data
    assert counts == [len(r.calls) for r in runners]
    assert pair().report() == data
    code = u.with_name("improver_u1_star.py")
    code.chmod(0o600)
    code.write_text("altered")
    with pytest.raises(ValueError, match="artifacts"):
        pair()


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    f = tmp_path_factory.mktemp("protocol") / "freeze_manifest.json"
    freeze.create_freeze_manifest(f)
    return f


META_PROMPTS = dict(zip(META_VAL_TASKS, ("rotate cobalt prism", "slide jade cylinder")))
MISS = {gen: {6: 0, 7: 0} for gen in range(1, 5)}


def select(frozen, root, win):
    class Interrupt(local_runner.InMemoryRunner):
        stopped = False

        def run(self, **kwargs):
            if win and not self.stopped and len(self.calls) == 1:
                self.stopped = True
                raise KeyboardInterrupt
            return super().run(**kwargs)

    runners = [
        local_runner.InMemoryRunner(prompts=META_PROMPTS, scores=MISS) for _ in range(2)
    ]
    runners.append(Interrupt(prompts=META_PROMPTS, scores={} if win else MISS))
    model = meta.MockMetaBrain(
        [
            "import os",
            evolved(),
            evolved().replace("Change contact.", "Adjust contact."),
        ]
    )

    def run():
        return meta.evolve_u1_closed_loop(
            frozen,
            root,
            brain=model,
            **MODES,
            runners=runners,
            brains=[brain.MockBrain(tokens=5) for _ in range(3)],
        )

    if win:
        with pytest.raises(KeyboardInterrupt):
            run()
        assert len(read(root / "meta_state.json")["rounds"]) == 1
        baseline_calls = len(runners[0].calls)
    record = run()
    if win:
        assert baseline_calls == len(runners[0].calls)
    assert record["meta_promoted"] is win
    assert record["winning_round"] == (2 if win else None)
    audit = record["meta_val_comparison"]
    assert (
        audit["u0_meta"]["promotions"] == audit["rounds"][0]["meta"]["promotions"] == 0
    )
    assert audit["rounds"][1]["meta"]["promotions"] == (2 if win else 0)
    assert all(c["seed"] not in [8, 9, 10] for runner in runners for c in runner.calls)
    assert len(model.calls) == 3 and meta.FEEDBACK not in model.calls[0]
    assert [r["offline_tries"] for r in audit["rounds"]] == [2, 1]
    assert model.feedback == [read(root / meta.FEEDBACK)]
    assert model.feedback[0]["delta"]["promotions"] == 0
    assert (
        model.feedback[0]["round_1"]["per_task"][0]["generations"][1]["diff_lines"] == 0
    )
    assert all(
        x not in (root / meta.FEEDBACK).read_text()
        for x in TASKS + META_VAL_TASKS + ["/home/", "/tmp/"]
    )
    assert run() == record and len(model.calls) == 3
    assert not (root / "u1_star_manifest.json").stat().st_mode & 0o222
    return root / "u1_star_manifest.json"


def test_nonpromotion(frozen, offline, tmp_path):
    lock = select(frozen, tmp_path / "meta", False)
    assert not lock.with_name("improver_u1_star.py").exists()
    with pytest.raises(ValueError, match="promoted"):
        PairedClosedLoopExperiment(frozen, lock, tmp_path / "blind", **MODES)


def test_external_retry(frozen, offline, tmp_path):
    class Sentinel(local_runner.InMemoryRunner):
        def run(self, **kwargs):
            row = super().run(**kwargs)
            if kwargs["seed"] in (6, 7):
                row.update(reason="VAL_CANARY", metrics={"sensitive": 123.456})
            return row

    runner = Sentinel(
        prompts=PROMPTS,
        scores={1: {0: 0, 1: 0, 5: 0}, 2: {6: 0, 7: 0}, 3: {0: 0, 1: 0, 5: 0}},
    )
    writer = brain.MockBrain()
    arm = ClosedLoopArmRunner(frozen, tmp_path, runner=runner, brain=writer, **MODES)
    call = arm.improver.call
    seen = []

    def check(method, **args):
        if method in ("diagnose_dev", "compose_brief"):
            seen.append(args["external_retry"])
            assert type(seen[-1]) is bool
        raw = json.dumps(args)
        assert all(
            x not in raw
            for x in ("VAL_CANARY", "123.456", '"seed": 6', '"seed": 7', '"val"')
        )
        return call(method, **args)

    arm.improver.call = check
    arm.run_one_task(TASKS[0])
    assert seen == [False, False, False, False, True, True, False, False]
    assert "jobs/0/gen_2/decision" in arm.steps
    assert len(writer.calls) == 4
    for result in writer.calls:
        assert "VAL_CANARY" not in result.prompt
        assert all(
            b"VAL_CANARY" not in f.read_bytes()
            for f in result.workspace.rglob("*.json")
        )
        assert not (result.workspace / "observations/diagnosis.json").exists()
    trace = (tmp_path / "improver_trace.jsonl").read_text()
    assert "VAL_CANARY" not in trace
    assert [
        e["external_retry"]
        for e in map(json.loads, trace.splitlines())
        if "external_retry" in e
    ] == seen


def test_retry_and_output_types():
    box = ImproverSandbox(U0)
    args = dict(
        mode="acquire",
        prompt="Lift",
        parent_dev=[],
        probe_summary=None,
        attempt_history=[],
    )
    for bad in [1, 0, "False", None, []]:
        with pytest.raises(ValueError):
            box.call("diagnose_dev", external_retry=bad, **args)
    for bit in (True, False):
        assert box.call("diagnose_dev", external_retry=bit, **args) == {}
    for word in [
        *TASKS,
        *META_VAL_TASKS,
        "/etc/config",
        "C:\\path",
        "token",
        "api_key",
        "secret",
        "scores",
        "val_reason",
        "sealed",
        "ruabench",
        "TRACK-PACK-01",
    ]:
        with pytest.raises(ValueError):
            validate_output("compose_brief", word, {})


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (
            lambda s: s.replace(
                "(failure_memory[-1:] + skill_cards)[:max_items]", "skill_cards[:2]"
            ),
            "retention",
        ),
        (lambda s: s.replace("if external_retry", "if False"), "external_retry"),
        (lambda s: "import os\n" + s, "import"),
        (lambda s: s.replace("Check contact drift.", "SEALED_CANARY"), "Forbidden"),
        (lambda s: s.replace("Check contact drift.", "W-U01"), "Forbidden"),
        (lambda s: s.replace("Check contact drift.", "secret"), "Forbidden"),
        (
            lambda s: s.replace(
                'return {"mode":mode,',
                'return {"echo":probe_summary["metrics"],"mode":mode,',
            ),
            "canary",
        ),
    ],
)
def test_meta_gate_rejections(frozen, tmp_path, mutation, reason):
    p = tmp_path / "bad.py"
    p.write_text(mutation(evolved()))
    with pytest.raises(ValueError, match=reason):
        meta.meta_gate(p, frozen.with_name(meta_archive.ARCHIVE))


def test_archive(frozen, tmp_path):
    archive = frozen.with_name(meta_archive.ARCHIVE)
    assert meta_archive.export_archive(tmp_path) == registry.digest(
        archive.read_bytes()
    )
    data = read(archive)
    assert len(data["v14_1"]["jobs"]) == len(data["v15"]["jobs"]) == 4
    assert data["v15"]["final_sr_gain"] == pytest.approx(-7 / 12)
    row = data["v15"]["jobs"][1]
    assert row["arm_u0"]["generations"][0]["select_memory"]["skill_cards"] == 6
    trial = row["arm_u1"]["generations"][2]
    assert trial["diff_lines"] == 0 and trial["dev_full"] == 3
    assert trial["select_memory"] == dict(available=6, selected=1, skill_cards=0)
    assert trial["repeat_pass_rate"] == 1 and trial["val"]["full"] == 1
    assert row["u1_minus_u0"]["sealed_delta"]["full"] == -2
    assert all(
        x not in archive.read_text()
        for x in TASKS
        + META_VAL_TASKS
        + meta_archive.prior.HISTORICAL
        + previous.TASKS
        + ["/home/", "/tmp/", "TRACK-PACK-01"]
    )
    fixtures = meta_archive.replay_fixtures(archive)
    a, b = fixtures[-2:]
    assert len(a["skill_cards"]) >= 5
    assert a["external_retry"] is False and dict(a, external_retry=True) == b
    assert [r["score"] for r in a["attempt_history"][-1]["dev_rows"]] == [100] * 3


def test_gate_boundaries():
    base = dict(promotions=1, val_full=2, val_mean=60, episodes=100, legacy_failures=0)

    def wins(**change):
        return meta.beats_u0_on_meta_val(dict(base, **change), base)

    assert wins(promotions=2, val_full=1) and wins(val_full=3)
    assert wins(val_mean=65) and wins(episodes=85)
    assert not wins(val_mean=64.99, episodes=86)
    assert not wins(legacy_failures=1, promotions=2)
    assert not wins(promotions=0, val_full=3)
    base["promotions"] = 0
    assert not wins(episodes=85)


def test_integrity(frozen, tmp_path):
    manifest = freeze.require_freeze(frozen)
    assert manifest["snapshot_sha256"] == snapshot.K7_SHA
    assert (
        manifest["meta_val_tasks"] == META_VAL_TASKS
        and manifest["curriculum_tasks"] == TASKS
    )
    assert not set(TASKS).intersection(META_VAL_TASKS)
    assert manifest["model"] == {
        "model": "gpt-6.3-astra",
        "model_reasoning_effort": "high",
    }
    assert manifest["budget"] == freeze.BLIND_BUDGET
    assert manifest["meta_val_budget"] == freeze.META_VAL_BUDGET
    assert all(
        str(p.relative_to(registry.ROOT)) in manifest["files"]
        for p in freeze.ENGINE.glob("*.py")
    )
    clone = Path(shutil.copy(frozen, tmp_path))
    archive = Path(shutil.copy(frozen.with_name(meta_archive.ARCHIVE), tmp_path))
    assert freeze.verify_freeze_manifest(clone)[0]
    archive.write_text("{}\n")
    assert not freeze.verify_freeze_manifest(clone)[0]
    shutil.copy(frozen.with_name(meta_archive.ARCHIVE), tmp_path)
    manifest["budget"]["max_total_tokens"] += 1
    registry.write_json(clone, manifest)
    assert not freeze.verify_freeze_manifest(clone)[0]
    blocks = (freeze.ENGINE / "README.md").read_text().split(chr(96) * 3 + "json")[1:]
    assert [json.loads(b.split(chr(96) * 3)[0]) for b in blocks] == [
        freeze.META_VAL_BUDGET,
        freeze.BLIND_BUDGET,
    ]


def test_archived_freezes_and_k7():
    for module, folder, sha in [
        (
            previous.prior.v14,
            "v14_frozen_k0",
            "bf4f79fa23923a4802b3f5f77a706d829de5d68e48d4470db4f72e5ba892a3f7",
        ),
        (
            previous.prior,
            "v14_1_frozen",
            "88c93b57c4c3f7f9ea4d906662497703f85ba356a8cd70c4f04e5051dc591425",
        ),
        (
            previous,
            "v15_frozen",
            "716f6d6859f2d9fd949329e33204604dee036b94105cb5e7a440090e82ea20a3",
        ),
    ]:
        assert module.verify_freeze_manifest(
            registry.ROOT / "skill_library" / folder / "freeze_manifest.json"
        ) == (True, [], sha)
    assert snapshot.require_k7()["synthetic"] is False
    assert len(read(snapshot.K7 / "registry.json")["skills"]) == 12
    assert all(
        b"TRACK-PACK-01" not in f.read_bytes()
        for f in snapshot.K7.rglob("*")
        if f.is_file()
    )


def test_meta_launcher_mounts_only_evidence(monkeypatch, tmp_path):
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    (home / ".codex/auth.json").write_text("{}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(meta.shutil, "which", lambda name: "/opt/client/bin/codex")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / meta.FEEDBACK).write_text("{}")

    class Client:
        returncode = 0

        def __init__(self, command, env, **kwargs):
            assert command[0] == "bwrap"
            assert env["PYTHONDONTWRITEBYTECODE"] == "1"
            names = [
                Path(command[i + 1]).name
                for i, c in enumerate(command)
                if c == "--ro-bind" and Path(command[i + 1]).parent == ws
            ]
            assert sorted(names) == sorted(
                ["IMPROVER_API.md", U0.name, meta_archive.ARCHIVE, meta.FEEDBACK]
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
    meta.MetaBrain().generate(ws, 1, tmp_path)
    assert read(tmp_path / "meta_brain.json")["returncode"] == 0
    assert all((tmp_path / name).exists() for name in ("stdout.jsonl", "stderr.log"))


def test_repeat_rejection_and_partial_external_pass(frozen, offline, tmp_path):
    class Unstable(local_runner.InMemoryRunner):
        def run(self, **kwargs):
            result = super().run(**kwargs)
            if "/gen_1/repeat_" in str(kwargs["output_dir"]):
                result.update(score=0, status="failure")
            return result

    runner = Unstable(prompts=META_PROMPTS, scores={2: {7: 0}})
    writer = brain.MockBrain()
    code = tmp_path / "candidate.py"
    code.write_text(evolved())
    arm = ClosedLoopArmRunner(
        frozen,
        tmp_path / "arm",
        phase="meta_val",
        runner=runner,
        candidate=code,
        candidate_sha256=registry.digest(code.read_bytes()),
        brain=writer,
        **MODES,
    )
    arm.run_one_task(META_VAL_TASKS[0])
    assert "jobs/0/gen_1/decision" not in arm.steps
    assert arm.steps["jobs/0/gen_2/decision"]["passed"]
    assert ["Change contact." in c.prompt for c in writer.calls] == [False, False, True]
    with pytest.raises(ValueError, match="no Sealed"):
        arm.run_sealed()


def test_startup_classification(frozen, tmp_path):
    from franka_rsi.rsi.v14_1_continuous_rsi.checkpoint import InfrastructureHalt

    class Crash(local_runner.InMemoryRunner):
        def run(self, **kw):
            self.calls.append(kw)
            folder = kw["output_dir"]
            folder.mkdir(parents=True)
            (folder / "trace.jsonl").touch()
            return dict(
                valid=False,
                status="invalid",
                reason="policy or simulator process failed",
                task_id=kw["task_id"],
                seed=kw["seed"],
                readonly=kw["readonly"],
                wall_s=0,
            )

    for phase in ("meta_val", "curriculum"):
        runner = Crash()
        arm = ClosedLoopArmRunner(
            frozen, tmp_path / phase, phase=phase, runner=runner, **MODES
        )
        with pytest.raises(InfrastructureHalt):
            arm.run_curriculum()
        assert len(runner.calls) == 3
        assert arm.state["phase"] == "halted_infra_failure"
