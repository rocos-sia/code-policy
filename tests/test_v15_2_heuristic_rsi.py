"""Offline only. Task identifiers index synthetic prompts, never benchmark files."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from franka_rsi.rsi.v14_1_continuous_rsi import brain as baseline
from franka_rsi.rsi.v14_autonomous_acquisition import local_runner, registry, router
from franka_rsi.rsi.v14_autonomous_acquisition.audit import AuditChain
from franka_rsi.rsi.v15_1_closed_loop_meta_rsi import freeze as closed
from franka_rsi.rsi.v15_1_closed_loop_meta_rsi import snapshot
from franka_rsi.rsi.v15_2_heuristic_rsi import (
    archive_ops as ops,
)
from franka_rsi.rsi.v15_2_heuristic_rsi import (
    brain,
    freeze,
    meta_archive,
)
from franka_rsi.rsi.v15_2_heuristic_rsi import (
    heuristic_api as api,
)
from franka_rsi.rsi.v15_2_heuristic_rsi import (
    heuristic_sandbox as sandbox,
)
from franka_rsi.rsi.v15_2_heuristic_rsi import (
    meta_evolver as meta,
)
from franka_rsi.rsi.v15_2_heuristic_rsi.freeze import BLIND_TASKS as TASKS
from franka_rsi.rsi.v15_2_heuristic_rsi.freeze import U0
from franka_rsi.rsi.v15_2_heuristic_rsi.paired import PairedHeuristicExperiment
from franka_rsi.rsi.v15_2_heuristic_rsi.scheduler import HeuristicArmRunner
from franka_rsi.rsi.v15_meta_rsi import freeze as previous
from franka_rsi.rsi.v15_meta_rsi import meta_archive as historical
from franka_rsi.rsi.v15_meta_rsi.snapshot import EXCLUDED

CODE = baseline.MOCK_CANDIDATE
PROMPTS = dict(
    zip(
        TASKS,
        (
            "rotate cobalt prism",
            "slide jade cylinder",
            "raise amber cube",
            "turn ivory wheel",
        ),
    )
)
MODES = dict(brain_mode="mock", runner_mode="local")


def evolved():
    s = U0.read_text()
    start = s.index("        return {")
    end = s.index("    def compose_micro_signal")
    return (
        (
            s[:start]
            + """
        valid=[r for r in archive if r["sandbox_passed"]]
        best=max(valid,key=lambda r:(r["dev_full"],r["dev_mean"]),default=None)
        other=next((r["gen"] for r in valid if any(
            v>best["dev_scores"][k] for k,v in r["dev_scores"].items())),None)
        return dict(primary_gen=best["gen"] if best else None,
            complement_gen=other,contrast_gen=other,strategy_tag="recover")

    def check_novelty(self, candidate_stats, archive, external_retry):
        reject=external_retry and (candidate_stats["exact_ast_duplicate"] or
            candidate_stats["max_similarity"]>=0.98)
        return dict(accept=not reject,reason="Change the control law." if reject else "")

"""
            + s[end:]
        )
        .replace('return ""', 'return "Compare contact."')
        .replace(
            "return existing_memory",
            'return existing_memory + [{"lesson":"Check contact."}]',
        )
    )


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    path = tmp_path_factory.mktemp("protocol") / "freeze_manifest.json"
    freeze.create_freeze_manifest(path)
    return path


@pytest.fixture(scope="module")
def locked(frozen, tmp_path_factory):
    root = tmp_path_factory.mktemp("meta")
    model = meta.MockMetaBrain(["import os", evolved()])
    result = meta.evolve_h1(frozen, root, brain=model)
    assert result["attempt"] == 2 and result["synthetic"]
    assert meta.evolve_h1(frozen, root, brain=model) == result
    assert (
        model.calls == [sorted([U0.name, "HEURISTIC_API.md", meta_archive.ARCHIVE])] * 2
    )
    assert all(
        not (root / name).stat().st_mode & 0o222
        for name in (
            "h1_manifest.json",
            "heuristic_h1.py",
            "u0_to_h1.diff",
            "meta_rationale.md",
        )
    )
    assert (root / "u0_to_h1.diff").read_bytes() == freeze.unified_diff(
        evolved().encode()
    )
    return root / "h1_manifest.json"


def test_lock(frozen, locked, tmp_path):
    path = shutil.copytree(locked.parent, tmp_path / "copy") / locked.name
    path.chmod(0o600)
    registry.write_json(path, dict(read(path), attempt=1))
    path.chmod(0o444)
    with pytest.raises(ValueError):
        freeze.verify_h1_manifest(path, read(frozen)["freeze_sha256"])
    model = meta.MockMetaBrain(["import os"])
    with pytest.raises(ValueError, match="rejected all"):
        meta.evolve_h1(frozen, tmp_path / "bad", brain=model)
    assert len(model.calls) == 3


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


def test_paired(frozen, locked, offline, tmp_path):
    f = frozen
    u = shutil.copytree(locked.parent, tmp_path / "pair_lock") / locked.name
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
        return PairedHeuristicExperiment(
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

    p.arms["arm_h1"].run_one_task = stop
    with pytest.raises(KeyboardInterrupt):
        p.run_paired()
    assert len(read(work / "arm_u0/state.json")["completed_jobs"]) == 1
    assert not (work / "arm_h1/state.json").exists()
    p = pair()
    with pytest.raises((ValueError, FileNotFoundError)):
        p.run_sealed()
    data = p.run_paired()
    assert order == [(t, i) for t in TASKS for i in (False, True)]
    assert data["R_heuristic"] == data["R"]
    assert data["diff"] == u.with_name("u0_to_h1.diff").read_text()
    assert data["synthetic"] and data["R"]["final_full"] == 4
    assert data["R"]["final_sr"] == pytest.approx(1 / 3)
    assert data["R"]["tokens"] == 8 and data["R"]["episodes"] == 0
    assert data["R"]["legacy_failures"] == 0
    assert data["R"]["retention"] == 0
    assert all(t["final_full"] == 1 for t in data["R_by_task"].values())
    assert data["telemetry"]["arm_h1"]["min_skill_cards_selected"] >= 5
    assert "Structural heuristic telemetry" in (work / "paired_report.md").read_text()
    assert all(
        name in (work / "paired_report.md").read_text()
        for name in data["telemetry"]["arm_h1"]
    )
    assert read(work / "arm_u0/failure_memory.json") == []
    assert len(read(work / "arm_h1/failure_memory.json")) == 4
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
        assert (arm.work / "heuristic_trace.jsonl").read_bytes()
    assert (work / "paired_report.md").is_file()
    counts = [len(r.calls) for r in runners]
    assert pair().run_paired() == read(work / "paired_report.json") == data
    assert counts == [len(r.calls) for r in runners]
    assert pair().report() == data
    code = u.with_name("heuristic_h1.py")
    code.chmod(0o600)
    code.write_text("altered")
    with pytest.raises(ValueError, match="artifacts"):
        pair()


def test_u0_workspace_and_recovery(frozen, offline, tmp_path):
    writer = brain.MockBrain([CODE, "import os", CODE])
    runner = local_runner.InMemoryRunner(prompts=PROMPTS, scores={1: {6: 0, 7: 0}})
    arm = HeuristicArmRunner(frozen, tmp_path, runner=runner, brain=writer, **MODES)
    arm.run_one_task(TASKS[0])
    assert len(writer.calls) == 3
    probe = arm.steps["jobs/0/probe"]
    cards = baseline.experience_cards(probe["prompt"], snapshot.K7 / "registry.json")
    for gen in (1, 2, 3):
        ws = tmp_path / f"reference_{gen}"
        ws.mkdir()
        feedback = None
        if gen == 2:
            feedback = [
                dict(arm.steps[f"jobs/0/gen_1/dev_{s}"], previous_code=CODE)
                for s in api.DEV
            ]
        if gen == 3:
            check = arm.steps["jobs/0/gen_2/sandbox"]
            feedback = dict(
                previous_code="import os",
                status="invalid",
                reason=" ".join(check["ast_errors"] + check["runtime_errors"]),
            )
        prompt, sha = baseline._prepare(
            ws, "acquire", probe["prompt"], cards, probe, None, None, feedback
        )
        result = writer.calls[gen - 1]
        assert (result.prompt, result.input_digest) == (prompt, sha)

        def files(root):
            return {
                p.relative_to(root): p.read_bytes()
                for p in root.rglob("*")
                if p.is_file() and p != root / "candidate_skill.py"
            }

        assert files(result.workspace) == files(ws)
    assert arm.state["telemetry"]["max_micro_signal_len"] == 0
    assert arm.state["failure_memory"] == []


@pytest.mark.parametrize("broken", [True, False])
def test_archive_parents(frozen, locked, offline, tmp_path, broken):
    second = "import os" if broken else CODE.replace("MOCK", "SECOND")
    writer = brain.MockBrain([CODE, second, CODE.replace("MOCK", "THIRD")])
    scores = {
        1: {0: 100, 1: 0, 5: 100, 6: 0, 7: 0},
        2: {0: 0, 1: 100, 5: 20, 6: 0, 7: 0},
    }
    runner = local_runner.InMemoryRunner(prompts=PROMPTS, scores=scores)
    arm = HeuristicArmRunner(
        frozen, tmp_path, h1_manifest=locked, runner=runner, brain=writer, **MODES
    )
    state = arm.run_one_task(TASKS[0])
    assert len(writer.calls) == 3
    obs = writer.calls[-1].workspace / "observations"
    assert (obs / "previous/candidate_skill.py").read_text() == CODE
    assert read(obs / "previous/dev_0/feedback.json")["score"] == 100
    assert "Compare contact." in writer.calls[-1].prompt
    archive = state["completed_jobs"][0]["dev_history"]
    api.validate_archive(archive)
    assert archive[1]["sandbox_passed"] is not broken
    assert state["telemetry"]["dgm_parent_recoveries"] == 1
    assert state["telemetry"]["max_micro_signal_len"] == len("Compare contact.")
    assert state["telemetry"]["eoh_complements_used"] == int(not broken)
    assert state["telemetry"]["reevo_contrasts_used"] == int(not broken)
    if not broken:
        folder = obs / "archive_complement"
        assert (folder / "candidate_skill.py").read_text() == second
        assert read(folder / "summary.json") == archive[1]
        assert read(obs / "contrast_diff.json")["dev_delta"] == {
            "0": -100,
            "1": 100,
            "5": -80,
        }
        assert all(
            not p.stat().st_mode & 0o222
            for p in [
                folder / "summary.json",
                folder / "candidate_skill.py",
                obs / "contrast_diff.json",
            ]
        )


def test_zero_sim_retry_resume(frozen, locked, offline, tmp_path):
    class Sentinel(local_runner.InMemoryRunner):
        def run(self, **kw):
            result = super().run(**kw)
            if kw["seed"] in (6, 7):
                result.update(reason="VAL_CANARY", metrics={"private": 123.456})
            return result

    runner = Sentinel(prompts=PROMPTS, scores={1: {6: 0, 7: 0}})
    writer = brain.MockBrain(tokens=[13, 17])

    def make():
        return HeuristicArmRunner(
            frozen, tmp_path, h1_manifest=locked, runner=runner, brain=writer, **MODES
        )

    arm = make()
    draft = arm._draft

    def interrupt(key, gen, inputs, retry):
        if retry:
            raise KeyboardInterrupt
        return draft(key, gen, inputs, retry)

    arm._draft = interrupt
    with pytest.raises(KeyboardInterrupt):
        arm.run_one_task(TASKS[0])
    assert len(writer.calls) == 2 and arm.state["used_tokens"] == 30
    assert not any(k.startswith("jobs/0/gen_2/dev_") for k in arm.steps)
    episodes = len(runner.calls)
    arm = make()
    call = arm.heuristic.call

    def inspect(method, **args):
        assert all(
            x not in json.dumps(args) for x in ("VAL_CANARY", "123.456", '"val"')
        )
        if method == "check_novelty":
            assert len(runner.calls) == episodes
            assert (
                args["external_retry"] is True
                and args["candidate_stats"]["exact_ast_duplicate"]
            )
        return call(method, **args)

    arm.heuristic.call = inspect
    state = arm.run_one_task(TASKS[0])
    assert len(writer.calls) == 3
    assert (
        state["used_candidates"] == 2
        and state["used_tokens"] == 47 == state["usage"][TASKS[0]]["tokens"]
    )
    assert "Novelty retry: Change the control law." in writer.calls[-1].prompt
    assert state["telemetry"]["shinka_novelty_rejections"] == 1
    log = (tmp_path / "heuristic_trace.jsonl").read_text()
    events = [
        e
        for e in map(json.loads, log.splitlines())
        if e.get("kind") == "novelty_rejected"
    ]
    assert len(events) == 1 and events[0]["sim_episodes"] == 0
    assert "VAL_CANARY" not in log and all(
        "VAL_CANARY" not in c.prompt for c in writer.calls
    )
    assert len(state["completed_jobs"][0]["dev_history"]) == 2
    assert read(tmp_path / "state.json") == state


def test_strict_schemas(frozen):
    archive = frozen.with_name(meta_archive.ARCHIVE)
    cases = meta_archive.heuristic_replay_fixtures(archive)
    broken = cases[1]["archive"]
    args = dict(mode="acquire", gen=3, max_gens=4, archive=broken, external_retry=False)
    box = sandbox.verify_heuristic_file(U0)
    assert box.call("select_parents", **args)["primary_gen"] == 2
    assert box.call(
        "rank_for_validation",
        trials=[
            dict(gen=1, key="a", dev=dict(full=0, mean=90, valid=3)),
            dict(gen=2, key="b", dev=dict(full=1, mean=55, valid=3)),
            dict(gen=3, key="c", dev=dict(full=1, mean=60, valid=3)),
        ],
        parent_dev_metrics=dict(full=0, mean=0, valid=3),
    ) == ["c", "b", "a"]
    for bad in (
        dict(external_retry=1),
        dict(archive=[dict(broken[0], val=9)]),
        dict(archive=[dict(broken[0], dev_scores={"6": 80})]),
        dict(gen=True),
    ):
        with pytest.raises(ValueError):
            box.call("select_parents", **dict(args, **bad))
    for g in (True, 2, 4, None):
        with pytest.raises(ValueError):
            api.validate_output(
                "select_parents",
                dict(
                    primary_gen=g,
                    complement_gen=None,
                    contrast_gen=None,
                    strategy_tag="test",
                ),
                args,
            )
    for word in [
        *TASKS,
        EXCLUDED,
        "VAL_REASON",
        "sealed",
        "holdout",
        "ruabench",
        "isaaclab",
        "omni",
        "pxr",
        "/tmp/input",
        "C:\\work",
        "secret",
        "token",
        "api_key",
        "scores",
        "a" * 301,
    ]:
        with pytest.raises(ValueError):
            api.validate_output("compose_micro_signal", word, {})
        if len(word) < 301:
            with pytest.raises(ValueError):
                box.call(
                    "select_memory",
                    prompt=word,
                    skill_cards=[],
                    failure_memory=[],
                    max_items=0,
                )
    api.validate_output("compose_micro_signal", "a" * 300, {})
    api.validate_output("check_novelty", dict(accept=False, reason="x" * 240), {})
    for invalid in [
        dict(accept=1, reason=""),
        dict(accept=False, reason=" "),
        dict(accept=True, reason="x" * 241),
        dict(accept=True, reason="", extra=0),
    ]:
        with pytest.raises(ValueError):
            api.validate_output("check_novelty", invalid, {})
    for invalid in [
        [dict(lesson=v)] for v in (True, 5, "ok²", "seed", "score", "a" * 512, "", {})
    ] + [[dict(lesson="ok")] * 13]:
        with pytest.raises(ValueError):
            api.validate_output("distill_memory", invalid, {})
    api.validate_output("distill_memory", [dict(lesson="Check grip.")] * 12, {})
    for method, result, kwargs in [
        (
            "rank_for_validation",
            ["a", "a"],
            dict(trials=[dict(key="a"), dict(key="b")]),
        ),
        (
            "select_memory",
            [dict(lesson="forged")],
            dict(skill_cards=[], failure_memory=[], max_items=1),
        ),
    ]:
        with pytest.raises(ValueError):
            api.validate_output(method, result, kwargs)


def test_isolation(tmp_path):
    for fragment in (
        "import os",
        "from pathlib import Path",
        "import socket",
        "import numpy as np; np.load('x')",
        "open('x')",
        "__import__('os')",
        "print(globals())",
        "x=().__class__",
        "import sys",
    ):
        with pytest.raises(ValueError):
            sandbox.validate_source(fragment + "\n" + U0.read_text())
    p = tmp_path / "test.py"
    p.write_text(
        "import numpy as np\n"
        + U0.read_text().replace("[:max_items]", "[:int(np.sum([max_items]))]")
    )
    assert (
        sandbox.HeuristicSandbox(p).call(
            "select_memory",
            prompt="Move",
            skill_cards=[],
            failure_memory=[],
            max_items=1,
        )
        == []
    )
    p.write_text(
        U0.read_text().replace("return skill_cards[:max_items]", "while True: pass")
    )
    with pytest.raises(ValueError, match="timed out"):
        sandbox.HeuristicSandbox(p, timeout_s=0.2).call(
            "select_memory", prompt="", skill_cards=[], failure_memory=[], max_items=1
        )


@pytest.mark.parametrize(
    "old,new,reason",
    [
        ('"Compare contact."', '"x"*301', "schema"),
        ("skill_cards[:max_items]", "skill_cards[:4]", "retention"),
        (
            'primary_gen=best["gen"] if best else None',
            'primary_gen=archive[-1]["gen"] if archive else None',
            "schema",
        ),
        ("best=max(valid", "best=min(valid", "DGM"),
        (
            "complement_gen=other,contrast_gen=other",
            "complement_gen=None,contrast_gen=None",
            "complement",
        ),
        ("reject=external_retry", "reject=False", "Duplicate"),
        (">=0.98", ">=1.0", "Duplicate"),
        (">=0.98", ">=0.50", "Novel"),
        ('"Check contact."', "prompt", "canary"),
        ('"Compare contact."', '"SEALED_CANARY"', "Forbidden"),
    ],
)
def test_meta_gate_rejections(frozen, tmp_path, old, new, reason):
    p = tmp_path / "bad.py"
    code = evolved().replace(old, new)
    assert code != evolved()
    p.write_text(code)
    with pytest.raises(ValueError, match=reason):
        meta.meta_gate(p, frozen.with_name(meta_archive.ARCHIVE))


def test_novelty_and_diff():
    a = dict(gen=1, source="x=1 # comment\n", dev_scores={"0": 0, "1": 50, "5": 100})
    b = dict(gen=2, source="y=2\n", dev_scores={0: 80, 1: 30, 5: 90})
    assert ops.ast_signature(a["source"]) == ops.ast_signature("  # noise\nx = 1")
    stats = ops.compute_novelty_stats("x = 1", [b, a], True)
    assert stats == dict(
        exact_ast_duplicate=True,
        nearest_gen=1,
        max_similarity=1.0,
        min_diff_lines=0,
        external_retry=True,
        code_lines=1,
    )
    assert ops.compute_novelty_stats("z=3", [], False)["nearest_gen"] is None
    b["source"] = "x='/tmp/file'\n# TEST-CASE-99\n# secret\n" + ("z='漢字'\n" * 200)
    diff = ops.build_contrast_diff(a, b)
    assert diff["dev_delta"] == {"0": 80, "1": -20, "5": -10}
    assert (
        len(registry.canonical(diff)) + 1 <= 4096
        and len(diff["diff"].splitlines()) <= 60
    )
    assert not api.unsafe(diff["diff"])
    for word in ("secret", "/tmp", "TEST-CASE-99"):
        assert word not in diff["diff"]


def test_archive(frozen, tmp_path):
    path = frozen.with_name(meta_archive.ARCHIVE)
    assert meta_archive.export_archive(tmp_path) == registry.digest(path.read_bytes())
    data = read(path)
    assert len(data["v14_1"]["jobs"]) == len(data["v15"]["jobs"]) == 4
    assert data["v15"]["final_sr_gain"] == pytest.approx(-7 / 12)
    assert data["v15_1"]["u0_meta"]["val_mean"] == 87.5
    assert data["v15_1"]["round_2"]["val_mean"] == 5
    assert data["v15_1"]["meta_promoted"] is False
    assert "1,200–2,000" in data["findings"] and "gpt-6.3-astra" in data["findings"]
    assert all(
        x not in path.read_text()
        for x in [
            *TASKS,
            *closed.META_VAL_TASKS,
            *previous.TASKS,
            *closed.v15.prior.FREEZE_SPEC["legacy_tasks"],
            EXCLUDED,
            "/home/",
            "/tmp/",
            "task_id",
        ]
    )
    assert not any(task in path.read_text() for task in historical.HISTORICAL)
    assert len(data["skill_cards"]) >= 6
    assert all(c["experience_card"] for c in data["skill_cards"])
    assert not any(api.unsafe(c["experience_card"]) for c in data["skill_cards"])


def test_freeze(frozen, tmp_path):
    data = freeze.require_freeze(frozen)
    assert data["snapshot_sha256"] == freeze.K7_SHA
    assert data["curriculum_tasks"] == TASKS and data["budget"] == freeze.BLIND_BUDGET
    assert data["model"] == {"model": "gpt-6.3-astra", "model_reasoning_effort": "high"}
    assert data["service_tier"] == "standard"
    assert data["budget"]["max_total_sim_episodes"] == 240
    assert data["budget"]["max_sim_episodes_per_task"] == 48
    for folder in (
        freeze.ENGINE,
        closed.ENGINE,
        previous.ENGINE,
        previous.prior.ENGINE,
    ):
        assert all(
            str(p.relative_to(registry.ROOT)) in data["files"]
            for p in folder.glob("*.py")
        )
    block = (
        (freeze.ENGINE / "README.md")
        .read_text()
        .split(chr(96) * 3 + "json")[1]
        .split(chr(96) * 3)[0]
    )
    assert json.loads(block) == data["budget"]
    clone = Path(shutil.copy(frozen, tmp_path))
    archive = Path(shutil.copy(frozen.with_name(meta_archive.ARCHIVE), tmp_path))
    assert freeze.verify_freeze_manifest(clone)[0]
    archive.write_text("{}\n")
    assert not freeze.verify_freeze_manifest(clone)[0]
    shutil.copy(frozen.with_name(meta_archive.ARCHIVE), tmp_path)
    data["budget"]["max_total_tokens"] += 1
    registry.write_json(clone, data)
    assert not freeze.verify_freeze_manifest(clone)[0]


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
        (
            closed,
            "v15_1_frozen",
            "e2a08f2bc2736daefb55794108b52225f158a9972d7f80f9155d48b736bd11c9",
        ),
    ]:
        assert module.verify_freeze_manifest(
            registry.ROOT / "skill_library" / folder / "freeze_manifest.json"
        ) == (True, [], sha)
    assert snapshot.require_k7()["synthetic"] is False
    assert len(read(snapshot.K7 / "registry.json")["skills"]) == 12
    assert all(
        EXCLUDED.encode() not in f.read_bytes()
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
                ["HEURISTIC_API.md", U0.name, meta_archive.ARCHIVE]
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


def test_replay_and_baseline_guards(frozen, tmp_path, monkeypatch):
    candidate = tmp_path / "copy.py"
    candidate.write_text(U0.read_text() + "\n# Only a comment changed.\n")
    with pytest.raises(ValueError, match="Unchanged"):
        meta.meta_gate(candidate, frozen.with_name(meta_archive.ARCHIVE))
    decisions = iter(["first", "second"])
    monkeypatch.setattr(sandbox, "exercise", lambda *args: next(decisions))
    with pytest.raises(ValueError, match="deterministic"):
        sandbox.verify_heuristic_file(U0)


def test_refine_workspace_and_input_boundaries(frozen, tmp_path):
    rows = []
    for seed in api.DEV:
        directory = tmp_path / str(seed)
        directory.mkdir()
        (directory / "trace.jsonl").write_text("{}\n")
        rows.append(
            dict(frames_dir=str(directory), seed=seed, score=50, status="failure")
        )
    args = ("refine", "Move the object.", [], None, CODE, rows, None)

    def prepare(fn, name, *values, **kwargs):
        ws = tmp_path / name
        ws.mkdir()
        return fn(ws, *values, **kwargs)

    assert prepare(brain._prepare, "actual", *args) == prepare(
        baseline._prepare, "expected", *args
    )
    with pytest.raises(ValueError):
        prepare(brain._prepare, "leak", *args, contrast_diff=dict(val=100))
    with pytest.raises(ValueError):
        prepare(brain._prepare, "oversize", *args, micro_signal="x" * 301)
    with pytest.raises(ValueError):
        prepare(brain._prepare, "forbidden", "refine", EXCLUDED, *args[2:])
    with pytest.raises(ValueError):
        prepare(brain._prepare, "wrong_seed", *args[:-1], [dict(rows[0], seed=6)])
    cases = meta_archive.heuristic_replay_fixtures(
        frozen.with_name(meta_archive.ARCHIVE)
    )
    summary = cases[1]["archive"][0]
    with pytest.raises(ValueError):
        prepare(
            brain._prepare,
            "bad_archive",
            *args,
            complement_info=dict(
                source=CODE, summary=dict(summary, val_reason="canary")
            ),
        )


def test_null_score_invalid_episode_does_not_crash(frozen, locked, offline, tmp_path):
    class OverrunRunner(local_runner.InMemoryRunner):
        def run(self, **kwargs):
            result = super().run(**kwargs)
            if "/gen_1/dev_5/" in str(kwargs["output_dir"]):
                result.update(
                    valid=False,
                    complete=False,
                    status="invalid",
                    score=None,
                    reason="policy or simulator process failed",
                )
            return result

    runner = OverrunRunner(prompts=PROMPTS)
    writer = brain.MockBrain([CODE, CODE.replace("MOCK", "RECOVERED")])
    arm = HeuristicArmRunner(
        frozen, tmp_path, h1_manifest=locked, runner=runner, brain=writer, **MODES
    )
    state = arm.run_one_task(TASKS[0])
    job = state["completed_jobs"][0]
    assert job["outcome"] == "val_promoted" and job["generation"] == 2
    assert job["dev_history"][0]["sandbox_passed"] is False
    assert job["dev_history"][0]["dev_scores"] == {}
    assert state["steps"]["jobs/0/gen_1/dev_5"]["score"] == 0
    assert state["steps"]["jobs/0/gen_1/dev_5"]["valid"] is False


def test_antigravity_bridge_and_transcript_firewall(monkeypatch, tmp_path):
    from franka_rsi.rsi.v15_2_heuristic_rsi import ag_bridge
    import threading

    ws = tmp_path / "ws"
    ws.mkdir()
    tpath = tmp_path / "transcript.jsonl"
    tpath.write_text(
        json.dumps(
            {
                "model": "gemini-4-carbon-medium",
                "input_tokens": 1000,
                "cache_read_tokens": 500,
                "output_tokens": 200,
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": str(ws / "API_REFERENCE.md")}},
                    {"name": "write_file", "args": {"Path": str(ws / "candidate_skill.py")}},
                    {"name": "run_command", "args": {"CommandLine": f"python3 -m py_compile {ws}/candidate_skill.py"}},
                    {"name": "finish", "args": {}},
                ],
            }
        )
        + "\n"
    )
    audit = ag_bridge.audit_agent_transcript(tpath, ws)
    assert audit["ok"] and audit["total_tokens"] == 1700 and audit["tool_calls"] == 4

    for bad_call in [
        {"name": "search_web", "args": {"query": "ruabench"}},
        {"name": "read_file", "args": {"Path": "/home/rocos/sia/code-policy/README.md"}},
        {"name": "read_file", "args": {"Path": "../outside.py"}},
        {"name": "run_command", "args": {"CommandLine": f"cat /home/rocos/x {ws}"}},
        {"name": "run_command", "args": {"CommandLine": "python3 -c 'print(1)'"}},
    ]:
        bad_t = tmp_path / "bad_transcript.jsonl"
        bad_t.write_text(json.dumps({"tool_calls": [bad_call]}) + "\n")
        with pytest.raises(ValueError, match="Transcript firewall"):
            ag_bridge.audit_agent_transcript(bad_t, ws)

    ipc = tmp_path / "ipc"

    def responder():
        req_dir = ipc / "requests"
        resp_dir = ipc / "responses"
        for _ in range(40):
            if req_dir.exists():
                files = list(req_dir.glob("*.json"))
                if files:
                    req = json.loads(files[0].read_bytes())
                    (Path(req["ws"]) / req["outputs"][0]).write_text(CODE)
                    registry.write_json(
                        resp_dir / files[0].name,
                        dict(
                            conversation_id="cid-123",
                            input_tokens=1200,
                            cache_read_tokens=300,
                            output_tokens=100,
                            total_tokens=1600,
                            audit=audit,
                            error=None,
                        ),
                    )
                    return
            threading.Event().wait(0.05)

    t = threading.Thread(target=responder, daemon=True)
    t.start()
    monkeypatch.setenv(ag_bridge.IPC_ENV, str(ipc))
    out, err, error = ag_bridge.invoke_via_ipc(
        ipc_dir=ipc,
        kind="policy",
        ws=ws,
        request="write policy",
        outputs=("candidate_skill.py",),
        timeout_s=5.0,
    )
    t.join(timeout=2)
    assert error is None and brain.v14._tokens(out) == 1600
