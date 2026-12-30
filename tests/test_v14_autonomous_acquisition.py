"""All observations here are synthetic, including the two legacy smoke checks."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
import zipfile

import numpy as np
from PIL import Image
import pytest

from franka_rsi.rsi.v13_ruabench_multitask.kinematics import Q_HI_SAFE, Q_LO_SAFE
from franka_rsi.rsi.v14_autonomous_acquisition import brain, freeze, router, sandbox
from franka_rsi.rsi.v14_autonomous_acquisition.acquirer import (
    run_acquisition,
    run_experiment_b,
)
from franka_rsi.rsi.v14_autonomous_acquisition.audit import AuditChain
from franka_rsi.rsi.v14_autonomous_acquisition.brain import MockBrain, MOCK_CANDIDATE
from franka_rsi.rsi.v14_autonomous_acquisition.evaluator import run_cold_start_eval
from franka_rsi.rsi.v14_autonomous_acquisition.local_runner import (
    InMemoryRunner,
    LEGACY_PROMPTS,
    observation,
)
from franka_rsi.rsi.v14_autonomous_acquisition.registry import (
    build_k0_registry,
    digest,
    load_registry,
    load_skill_class,
    match_prompt,
    module_file,
    retrieve_experience_cards,
    write_json,
)
from franka_rsi.rsi.v14_autonomous_acquisition.remote_runner import _collect, _deploy
from franka_rsi.rsi.v14_autonomous_acquisition.server import V14Backend

NOVEL = "Calibrate the test fixture using visual servoing."
ATOMIC = {"C-TR-01", "W-U12", "W-U17", "W-U07", "D-LEAK-02", "BALL-REFLECT-01"}


@pytest.fixture
def k0(tmp_path):
    return build_k0_registry(tmp_path / "k0")


@pytest.fixture
def manifest(k0):
    path = k0.with_name("freeze_manifest.json")
    freeze.create_freeze_manifest(k0.parent, path)
    return path


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_only_atomic_registry_and_imports(k0):
    registry = load_registry(k0)
    assert len(registry["skills"]) == 6
    assert {e["skill_id"] for e in registry["skills"]} == ATOMIC
    for row in registry["skills"]:
        assert row["origin"] == "k0_seed" and row["experience_card"]
        assert load_skill_class(row).__name__ == row["class_name"]
        assert match_prompt(row["skill_id"], k0)[0] == row["skill_id"]
        assert digest(module_file(row).read_bytes()) == row["module_sha256"]
    assert "TRACK-PACK-01" not in k0.read_text()
    assert "track_pack" not in k0.read_text()
    assert not any(n.endswith(".track_pack") for n in sys.modules)
    for path in freeze.ENGINE.glob("*.py"):
        text = path.read_text()
        assert "track_pack" not in text and "TRACK-PACK-01" not in text
        assert not any(
            isinstance(n, ast.ImportFrom)
            and n.module
            and n.module.endswith("v13_ruabench_multitask.router")
            for n in ast.walk(ast.parse(text))
        )
    assert {
        c["skill_id"]
        for c in retrieve_experience_cards("motion prediction", registry, 99)
    } == ATOMIC
    assert (
        "motion"
        in retrieve_experience_cards("motion prediction", registry, 1)[0]["keywords"]
    )


def test_registry_removal_quarantine_and_hash(k0):
    registry = load_registry(k0)
    prompt = LEGACY_PROMPTS["W-U12"]
    entry = next(r for r in registry["skills"] if r["skill_id"] == "W-U12")
    assert match_prompt(prompt, k0)[0] == "W-U12"
    with pytest.raises(ValueError, match="SHA-256"):
        load_skill_class(dict(entry, module_sha256="0" * 64))
    with pytest.raises(ValueError):
        load_skill_class(dict(entry, module_path="unregistered.controller"))
    entry["quarantined"] = True
    assert match_prompt(prompt, registry)[0] is None
    assert all(
        c["skill_id"] != "W-U12"
        for c in retrieve_experience_cards(prompt, registry, 99)
    )
    registry["skills"].remove(entry)
    write_json(k0, registry)
    assert match_prompt(prompt, k0) == (None, 0.0, [])
    assert match_prompt("W-U12", k0)[0] is None


def test_gap_nonblocking_dedup_and_readonly(k0, tmp_path, monkeypatch):
    gate = threading.Event()
    original = router._append_once

    def slow_disk(*args):
        assert gate.wait(3)
        original(*args)

    monkeypatch.setattr(router, "_append_once", slow_disk)
    gap = tmp_path / "gap.jsonl"
    obs = observation(NOVEL)
    obs["state"] = [8.0] * 8
    policy = router.V14Router(k0, gap)
    try:
        start = time.perf_counter()
        result = policy(obs)
        elapsed = time.perf_counter() - start
        assert elapsed < 0.005 and not gap.exists()
        assert policy.last_trace["phase"] == router.HOLD
        q = np.array(result["actions"][0][:7])
        assert (Q_LO_SAFE <= q).all() and (q <= Q_HI_SAFE).all()
        assert result["actions"][0][7] == 0.08
        policy(obs)
        policy(dict(obs, first=False, env_id=1))
        policy.reset()
        policy(obs)
        policy(dict(obs, first=False, episode_id=1))
        policy(dict(obs, first=False, prompt="Another fixture"))
    finally:
        gate.set()
        policy.close()
    restarted = router.V14Router(k0, gap)
    restarted(obs)
    restarted.close()
    assert len({r["event_id"] for r in lines(gap)}) == len(lines(gap)) == 3
    frozen = k0.read_bytes()
    path = tmp_path / "readonly.jsonl"
    policy = router.V14Router(k0, path, readonly=True)
    policy(obs)
    policy.close()
    assert not path.exists() and k0.read_bytes() == frozen


def test_paired_sim_time_capture(k0, tmp_path):
    backend = V14Backend(
        k0, tmp_path, sample_interval_s=2.0, max_frames=3, readonly=True
    )
    try:
        for i, t in enumerate((0, 0.05, 1.95, 2, 2.05, 4, 6)):
            obs = observation(NOVEL, i, t)
            obs["image_sim_time_s"] = t - 0.01
            backend(obs)
            obs["main_rgb"].fill(255)
        backend(observation("W-U12", seed=1))
    finally:
        backend.close()
    rows = lines(tmp_path / "trace.jsonl")
    frames = [r for r in rows if r["keyframe"]]
    assert len(rows) == 8 and len(frames) == 4
    assert [r["state_sim_time_s"] for r in frames[:-1]] == [0, 2, 4]
    assert all(r["phase"] == router.HOLD for r in rows[:-1])
    assert rows[3]["image_sim_time_s"] == 1.99 and len(rows[3]["tcp"]) == 3
    assert all(len(r["state"]) == len(r["action"]) == 8 for r in rows)
    assert rows[-1]["skill"] == "W-U12" and len(rows[-1]["module_sha256"]) == 64
    for row in frames:
        for view in ("main", "wrist"):
            with Image.open(tmp_path / f"{row['keyframe']}_{view}.png") as img:
                assert img.size == (640, 480) and img.getpixel((0, 0)) == (0, 0, 0)


def test_phase_changes_between_periodic_samples(k0, tmp_path):
    backend = V14Backend(k0, tmp_path, readonly=True)
    try:
        backend(observation(NOVEL))
        original = backend.router._streams[("fixture", 0)]

        class Step:
            def __call__(self, obs):
                self.last_trace = {"phase": "NEXT", "tcp": [0, 0, 0]}
                return {"actions": [obs["state"]]}

        backend.router._streams[("fixture", 0)] = (*original[:-1], Step())
        backend(observation(NOVEL, 1, 0.05))
        backend(observation(NOVEL, 2, 0.1))
    finally:
        backend.close()
    assert [bool(r["keyframe"]) for r in lines(tmp_path / "trace.jsonl")] == [
        True,
        True,
        False,
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "import ruabench",
        "from isaaclab import x",
        "import subprocess as sp",
        "import socket",
        "open('file')",
        "import track_pack",
        "x = 'TRACK-PACK-01'",
        "import sys",
        "import os",
        "from pathlib import Path",
        "import scipy.io",
        "globals()",
        "getattr(object, '__class__')",
        "import numpy as np\nnp.load('data')",
        "exec('pass')",
        "from builtins import eval",
        "from franka_rsi.rsi.v13_ruabench_multitask.skills import probe_buttons",
    ],
)
def test_ast_denials(tmp_path, bad):
    file = tmp_path / "test.py"
    file.write_text(bad + "\n" + MOCK_CANDIDATE)
    assert sandbox.verify_candidate_ast(file)
    assert not sandbox.verify_candidate_subprocess(file).passed


def test_worker_environment_and_real_samples(k0, tmp_path, monkeypatch):
    sample = tmp_path / "probe"
    InMemoryRunner().run(
        task_id=NOVEL, seed=7, registry_path=k0, output_dir=sample, readonly=False
    )
    real = subprocess.Popen
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "never-forward")

    def capture(*args, **kwargs):
        calls.append(kwargs["env"])
        assert list(Path(kwargs["cwd"]).iterdir()) == []
        return real(*args, **kwargs)

    monkeypatch.setattr(sandbox.subprocess, "Popen", capture)
    file = tmp_path / "candidate.py"
    file.write_text(
        MOCK_CANDIDATE.replace(
            "state = panda_state(obs)",
            """assert obs["state_sim_time_s"] == obs["request_id"] / 20
        assert obs["wrist_rgb"].shape == (480,640,3)
        assert (obs["main_rgb"][4,4,0] > 0) == (obs["request_id"] < 3)
        state = panda_state(obs)""",
        )
    )
    assert not sandbox.verify_candidate_ast(file)
    result = sandbox.verify_candidate_subprocess(file, sample)
    assert (
        result.passed
        and 0 < result.mean_cpu_ms < 15
        and result.max_cpu_ms >= result.mean_cpu_ms
    )
    assert result.module_sha256 == digest(file.read_bytes())
    assert len(calls) == 1 and set(calls[0]) == {
        "PATH",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONPATH",
    }
    assert "never-forward" not in repr(calls)


@pytest.mark.parametrize(
    "command",
    [
        "state[0] = 5",
        "state[1] += .251",
        "state[7] = .081",
        "state[0] = float('nan')",
        "state = state[:6]",
        "for _ in range(5000000): pass",
    ],
)
def test_sandbox_invalid_runtime(tmp_path, command):
    path = tmp_path / "candidate.py"
    path.write_text(
        MOCK_CANDIDATE.replace(
            "arm + [float(np.clip(state[7], 0, .08))]", "state.tolist()"
        ).replace("return {", command + "\n        return {")
    )
    result = sandbox.verify_candidate_subprocess(path)
    assert not result.passed and result.runtime_errors and not result.ast_errors
    if command.startswith("for"):
        assert result.mean_cpu_ms >= 15


def test_timeout_recovery(tmp_path):
    path = tmp_path / "candidate.py"
    path.write_text(
        MOCK_CANDIDATE.replace("return {", "while True: pass\n        return {")
    )
    result = sandbox.verify_candidate_subprocess(path, timeout_s=1)
    assert not result.passed and "timeout" in str(result.runtime_errors)
    path.write_text(MOCK_CANDIDATE)
    assert sandbox.verify_candidate_subprocess(path).passed


def test_freeze_detects_each_input(k0, manifest, monkeypatch):
    frozen = json.loads(manifest.read_bytes())
    assert freeze.verify_freeze_manifest(manifest) == (
        True,
        [],
        frozen["freeze_sha256"],
    )
    assert frozen["budget"]["max_candidates"] == 4
    assert frozen["worker_dependencies"].keys() == frozen["dependencies"].keys()
    for name in ("camera", "motion", "kinematics", "http_contract"):
        assert any(
            s.endswith(f"v13_ruabench_multitask/{name}.py") for s in frozen["files"]
        )
    # Simulate a changed byte at the read boundary. Never modify shared source files.
    real = Path.read_bytes
    targets = [
        freeze.ENGINE / "router.py",
        freeze.ENGINE.parent / "v13_ruabench_multitask" / "camera.py",
        module_file(load_registry(k0)["skills"][0]),
        k0,
        manifest,
    ]
    for target in targets:
        with monkeypatch.context() as patch:
            patch.setattr(
                Path,
                "read_bytes",
                lambda path: real(path) + (b" " if path == target else b""),
            )
            assert not freeze.verify_freeze_manifest(manifest)[0]
    with monkeypatch.context() as patch:
        patch.setattr(brain, "PROMPT_TEMPLATE", brain.PROMPT_TEMPLATE + " ")
        assert not freeze.verify_freeze_manifest(manifest)[0]
    with monkeypatch.context() as patch:
        patch.setitem(freeze.BUDGET, "max_candidates", 5)
        assert not freeze.verify_freeze_manifest(manifest)[0]
    with monkeypatch.context() as patch:
        patch.setitem(brain.MODEL_CONFIG, "service_tier", "other")
        assert not freeze.verify_freeze_manifest(manifest)[0]
    assert freeze.verify_freeze_manifest(manifest)[0]


def test_freeze_blocks_before_any_episode(manifest, tmp_path):
    runner = InMemoryRunner()
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Freeze"):
        run_acquisition(
            NOVEL, manifest, "A", tmp_path / "bad", brain=MockBrain(), runner=runner
        )
    assert not runner.calls
    assert (
        json.loads((tmp_path / "bad" / "report.json").read_bytes())["outcome"]
        == "aborted"
    )


def test_audit_parent_links_and_independent_head(tmp_path):
    audit = AuditChain(tmp_path)
    one = audit.append("probe", {"frames": 3})
    two = AuditChain(tmp_path).append(
        "candidate", {"score": 99}, wall_s=0.123, tokens=121
    )
    assert two["parent_event_id"] == one["event_id"]
    assert two["prev_chain_hash"] == one["event_hash"]
    assert two["tokens"] == 121 and audit.verify(two["event_hash"])
    assert json.loads(audit.head.read_bytes())["count"] == 2
    original = audit.path.read_bytes()
    audit.path.write_bytes(original.replace(b'"score":99', b'"score":89'))
    assert not audit.verify()
    with pytest.raises(ValueError):
        audit.append("continued")
    audit.path.write_bytes(original.splitlines(keepends=True)[0])
    assert not audit.verify()
    audit.path.write_bytes(original)
    write_json(audit.head, {})
    assert not audit.verify()


def test_isolated_brain_invocation_without_live_credentials(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".codex").mkdir(parents=True)
    (home / ".codex" / "auth.json").write_text('{"test":true}')
    (home / ".codex" / "config.toml").write_text("[mcp_servers.forbidden]")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("RSI_V14_SSH_PASSWORD", "sensitive")
    monkeypatch.setattr(brain.shutil, "which", lambda _: "/usr/bin/fake-client")
    observed = {}

    class Process:
        returncode = 0

        def __init__(self, args, **kwargs):
            observed.update(kwargs)
            env = kwargs["env"]
            isolated = Path(env["CODEX_HOME"])
            assert set(p.name for p in isolated.iterdir()) == {
                "config.toml",
                "auth.json",
            }
            assert "mcp_servers" not in (isolated / "config.toml").read_text()
            assert "sensitive" not in repr(env)
            assert args[-3:] == ["-s", "workspace-write", "-"]
            assert "--ephemeral" in args and "--skip-git-repo-check" in args
            assert "gpt-6.3-astra" in args and 'model_reasoning_effort="ultra"' in args
            assert 'service_tier="fast"' in args and args[0] == "bwrap"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def communicate(self, raw, timeout):
            assert timeout == 900 and NOVEL.encode() in raw
            (observed["cwd"] / "candidate_skill.py").write_text(MOCK_CANDIDATE)
            return (
                b'{"type":"turn.completed","usage":{"input_tokens":121,"output_tokens":42}}\n',
                b"log",
            )

    monkeypatch.setattr(brain.subprocess, "Popen", Process)
    result = brain.CodexBrain().generate(
        run_id=uuid.uuid4().hex,
        generation=1,
        prompt=NOVEL,
        cards=[],
        probe_dir=tmp_path,
        output_dir=tmp_path / "out",
    )
    assert result.tokens == 163 and result.code_path.read_text() == MOCK_CANDIDATE
    assert not Path(observed["env"]["CODEX_HOME"]).exists()
    assert (tmp_path / "out" / "stderr.log").read_text() == "log"


def test_remote_runtime_allowlist_and_artifact_boundary(k0, tmp_path):
    registry = load_registry(k0)
    registry["skills"] = [r for r in registry["skills"] if r["skill_id"] != "W-U12"]
    write_json(k0, registry)
    archive = io.BytesIO()
    _deploy(archive, k0)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        for suffix in (
            "probe_buttons.py",
            "track_pack.py",
            "brain.py",
            "acquirer.py",
            "auth.json",
            "v13_ruabench_multitask/router.py",
        ):
            assert not any(name.endswith(suffix) for name in names)
        assert "registry.json" in names and any(n.endswith("spec.py") for n in names)
        assert any(n.endswith("v13_ruabench_multitask/http_contract.py") for n in names)
    for filename in ("../not-allowed.png", "result.json", "gap_queue.jsonl"):
        bad = io.BytesIO()
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr(filename, "data")
        with pytest.raises(ValueError):
            _collect(bad, tmp_path / "bad", "abc", True)
    assert not (tmp_path / "bad").exists()


def test_experiment_b_isolated_reacquisition(tmp_path):
    model = MockBrain()
    report = run_experiment_b(tmp_path, "mock", "local", brain=model)
    assert report["baseline"][0]["skill"] == "W-U12"
    assert not (tmp_path / "present" / "gap_queue.jsonl").exists()
    assert report["probe"]["phase"] == router.HOLD
    assert report["probe"]["first_http_ms"] < 5
    assert len(lines(tmp_path / "probe" / "gap_queue.jsonl")) == 1
    assert report["promoted_generation"] == 1 and len(model.calls) == 1
    ws = model.calls[0].workspace
    assert {p.name for p in ws.iterdir()} == {
        "API_REFERENCE.md",
        "EXPERIENCE_CARDS.json",
        "observations",
        "candidate_skill.py",
    }
    assert not list(ws.rglob("probe_buttons.py"))
    assert "W-U12" not in (ws / "EXPERIENCE_CARDS.json").read_text()
    assert report["candidates"][0]["sandbox"]["passed"]
    assert [r["score"] for r in report["candidates"][0]["dev"]] == [100, 100]
    assert AuditChain(tmp_path).verify(report["audit_head"])
    assert len(load_registry(tmp_path / "original" / "registry.json")["skills"]) == 6
    assert len(load_registry(tmp_path / "reduced" / "registry.json")["skills"]) == 5
    assert (tmp_path / "report.md").exists()


def test_acquisition_promotion_and_cold_controls(tmp_path, k0, manifest):
    work = tmp_path / "A"
    model = MockBrain([MOCK_CANDIDATE + "# gen one", MOCK_CANDIDATE])
    runner = InMemoryRunner({1: [82, 100]})
    report = run_acquisition(NOVEL, manifest, "A", work, brain=model, runner=runner)
    assert report["promoted_generation"] == 2 and len(model.calls) == 2
    assert len(runner.calls) == 7 and [r["seed"] for r in runner.calls[:3]] == [0, 1, 0]
    assert all(r["readonly"] and r["phase"] == router.HOLD for r in report["baseline"])
    assert not (model.calls[0].workspace / "observations" / "feedback.json").exists()
    obs = model.calls[1].workspace / "observations"
    feedback = json.loads((obs / "feedback.json").read_bytes())
    assert feedback["score"] == [82, 100] and "gen one" in feedback["previous_code"]
    assert feedback["trace_summary"] and list((obs / "previous").glob("*.png"))
    new = load_registry(work / "registry_k1.json")["skills"][-1]
    assert new["lineage"]["dev_scores"] == [100, 100]
    assert new["lineage"]["candidate_gen"] == 2 and new["origin"] == "v14_acquired"
    assert match_prompt(NOVEL, k0)[0] is None
    assert match_prompt(NOVEL, work / "registry_k1.json")[0] == new["skill_id"]
    control = tmp_path / "C"
    c_model = MockBrain([MOCK_CANDIDATE + "# first secret", MOCK_CANDIDATE])
    c = run_acquisition(
        NOVEL, manifest, "C", control, brain=c_model, runner=InMemoryRunner({1: [0, 0]})
    )
    assert c["promoted_generation"] == 2
    assert c_model.calls[0].input_digest == c_model.calls[1].input_digest
    assert "first secret" not in c_model.calls[1].prompt
    assert all(not list(r.workspace.rglob("feedback.json")) for r in c_model.calls)
    cold = run_cold_start_eval(
        k0.parent,
        work,
        NOVEL,
        work_dir=tmp_path / "cold",
        runner_mode="local",
        include_gen1=True,
        exp_c_dir=control,
    )
    assert cold["outcome"] == "passed" and cold["synthetic"]
    assert cold["successes"] == {
        "K0": 0,
        "K1": 3,
        "K1_minus_new": 0,
        "ExpC": 3,
        "ExpA_gen1": 3,
    }
    assert cold["net_successes"] == 3 and cold["regression_failures"] == []
    assert all(
        r["module_sha256"] == new["module_sha256"] for r in cold["episodes"]["K1"][:3]
    )
    for rows in cold["episodes"].values():
        assert [r["seed"] for r in rows[:3]] == [2, 3, 4]
        assert all(r["readonly"] and r["pid"] != os.getpid() for r in rows)
    assert len(cold["episodes"]["K0"]) == len(cold["episodes"]["K1"]) == 7
    assert not list((tmp_path / "cold").rglob("gap_queue.jsonl"))
    assert AuditChain(tmp_path / "cold").verify(cold["audit_head"])
    assert freeze.verify_freeze_manifest(manifest)[0]
    path = module_file(new)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_skill_class(new)
    sealed = InMemoryRunner()
    with pytest.raises(ValueError, match="SHA-256"):
        run_cold_start_eval(
            k0.parent, work, NOVEL, work_dir=tmp_path / "tamper", runner=sealed
        )
    assert not sealed.calls


def test_invalid_and_unsafe_generations_consume_budget(tmp_path, k0, manifest):
    work = tmp_path / "fail"
    model = MockBrain(
        [
            "import socket",
            MOCK_CANDIDATE.replace("return {", "arm[0] = 4\n        return {"),
            MOCK_CANDIDATE,
            MOCK_CANDIDATE,
        ]
    )
    runner = InMemoryRunner(
        {3: [100, {"rejected_replies": 1}], 4: [{"out_of_limit_count": 1}, 100]}
    )
    report = run_acquisition(NOVEL, manifest, "A", work, brain=model, runner=runner)
    assert report["outcome"] == "budget_exhausted" and len(model.calls) == 4
    assert len(runner.calls) == 7
    assert report["candidates"][0]["sandbox"]["ast_errors"]
    assert report["candidates"][1]["sandbox"]["runtime_errors"]
    assert not (work / "registry_k1.json").exists()
    assert [r["kind"] for r in lines(work / "audit_chain.jsonl")].count("brain") == 4
    with pytest.raises(ValueError, match="ineligible for sealed evaluation"):
        run_cold_start_eval(
            k0.parent, work, NOVEL, work_dir=tmp_path / "blocked", runner=runner
        )
    assert len(runner.calls) == 7 and freeze.verify_freeze_manifest(manifest)[0]


def test_existing_transfer_no_model_call(tmp_path, manifest):
    model = MockBrain()
    report = run_acquisition(
        "W-U12", manifest, "A", tmp_path / "transfer", runner_mode="local", brain=model
    )
    assert report["outcome"] == "existing_transfer"
    assert not model.calls and "probe" not in report


def test_remote_official_horizon_and_invalid_telemetry(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from franka_rsi.rsi.v14_autonomous_acquisition import _remote_host as host

    def preview(cmd, **kwargs):
        assert kwargs["stdin"] == subprocess.DEVNULL and "--dry-run" in cmd
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps([host.PACKAGE + ".spec:build", "--steps", "12345"]),
        )

    monkeypatch.setattr(host.subprocess, "run", preview)
    assert host._official_steps("python", [], tmp_path, {}, None) == [
        "--steps",
        "12345",
    ]

    trace = tmp_path / "trace"
    trace.mkdir()
    (trace / "trace.jsonl").write_text(
        '{"prompt":"Fixture","router_ms":0.3,"backend_ms":0.6}\n'
    )
    args = SimpleNamespace(task="Fixture", seed=0, difficulty="realtime", readonly=True)
    data = tmp_path / "result"
    top = dict(
        versions=dict(isaacsim="5.1.0"),
        difficulty=dict(preset="realtime"),
        rtf=1.0,
        sim_time_s=90.0,
        wall_time_s=90.0,
        realtime_timing={k: dict(peak_s=0.02, hard_s=0.2) for k in ("clock", "image")},
    )
    episode = dict(
        environment="ruabench",
        method_kind="vla",
        status="success",
        task_score=dict(total=100),
        execution=dict(physics_hz=200, control_hz=20, num_envs=1, max_env_steps=12345),
        metrics=dict(rejected_replies=0, out_of_limit_count=0),
    )
    write_json(data / "result.json", top)
    dest = data / "env_0" / "episodes" / "fixture" / "episode_metrics.json"
    write_json(dest, episode)
    host._report(tmp_path, trace, args, None, 92)
    summary = json.loads((trace / "summary.json").read_bytes())
    assert (
        summary["valid"]
        and summary["score"] == 100
        and summary["max_env_steps"] == 12345
    )
    assert summary["first_http_ms"] == 0.6
    del episode["metrics"]["out_of_limit_count"]
    write_json(dest, episode)
    host._report(tmp_path, trace, args, None, 92)
    assert not json.loads((trace / "summary.json").read_bytes())["valid"]


def test_reloads_between_episodes_only(k0, tmp_path):
    live = router.V14Router(k0, tmp_path / "queue.jsonl")
    try:
        prompt = LEGACY_PROMPTS["W-U12"]
        live(observation(prompt))
        assert live.last_trace["skill"] == "W-U12"
        original = load_registry(k0)
        write_json(
            k0, dict(skills=[r for r in original["skills"] if r["skill_id"] != "W-U12"])
        )
        live(observation(prompt, 1, 0.05))
        assert live.last_trace["skill"] == "W-U12"
        live(observation(prompt, seed=1))
        assert live.last_trace["skill"] is None
    finally:
        live.close()
    assert len(lines(tmp_path / "queue.jsonl")) == 1


def test_midrun_tampering_prevents_promotion(tmp_path, manifest):
    class ChangedInputs(MockBrain):
        def generate(self, **kwargs):
            result = super().generate(**kwargs)
            manifest.write_bytes(manifest.read_bytes() + b" ")
            return result

    work = tmp_path / "changed"
    with pytest.raises(ValueError, match="Freeze integrity failure"):
        run_acquisition(
            NOVEL, manifest, "A", work, brain=ChangedInputs(), runner_mode="local"
        )
    assert not (work / "registry_k1.json").exists()
    assert (
        json.loads((work / "report.json").read_bytes())["outcome"] == "freeze_violation"
    )


def test_control_exhaustion_gets_identical_inputs(tmp_path, manifest):
    model = MockBrain(
        ["invalid syntax", "import os", "import sys", "class Policy: pass"]
    )
    report = run_acquisition(
        NOVEL, manifest, "C", tmp_path / "exhausted", brain=model, runner_mode="local"
    )
    assert report["outcome"] == "budget_exhausted"
    assert len(model.calls) == 4 and len({r.input_digest for r in model.calls}) == 1
    assert all(
        not (r.workspace / "observations" / "feedback.json").exists()
        for r in model.calls
    )


def test_seccomp_worker_allows_numpy_reductions_and_linalg(tmp_path):
    code = tmp_path / "numpy_methods.py"
    code.write_text(
        """import numpy as np
from franka_rsi.rsi.v13_ruabench_multitask.kinematics import fk, Q_LO_SAFE, Q_HI_SAFE
from franka_rsi.rsi.v13_ruabench_multitask.motion import panda_state

class Policy:
    def reset(self):
        self.last_trace = {}

    def __call__(self, obs):
        img = obs["main_rgb"]
        _ = float(img.mean()), float(img.std()), float(np.median(img[:8, :8]))
        s = panda_state(obs)
        _ = float(np.linalg.norm(s[:3]))
        self.last_trace = {"phase": "OK", "tcp": fk(s[:7])[0].tolist()}
        arm = np.clip(s[:7], Q_LO_SAFE, Q_HI_SAFE).tolist()
        return {"actions": [arm + [float(np.clip(s[7], 0, 0.08))]], "model_inference_s": 0.0}
""",
        encoding="utf-8",
    )
    report = sandbox.verify_candidate_subprocess(code)
    assert report.passed, report.ast_errors + report.runtime_errors
    assert report.mean_cpu_ms < 15.0


def test_paraphrase_matching_for_acquired_skill(k0, tmp_path):
    reg = load_registry(k0)
    mod = tmp_path / "promoted" / "V14-0123456789abcdef.py"
    mod.parent.mkdir(parents=True, exist_ok=True)
    mod.write_bytes(b"class Policy:\n    pass\n")
    reg["skills"].append(
        dict(
            skill_id="V14-0123456789abcdef",
            module_path="promoted/V14-0123456789abcdef.py",
            class_name="Policy",
            module_sha256=digest(mod.read_bytes()),
            keywords=["catch", "balls", "basket"],
            prompt_patterns=["Catch the moving balls with the basket."],
            description="Catch moving balls",
            experience_card="Track ball trajectory.",
            origin="v14_acquired",
            lineage={},
        )
    )
    path = write_json(tmp_path / "registry.json", reg)
    sid, score, _ = match_prompt("Use the basket to catch the rolling balls.", path)
    assert sid == "V14-0123456789abcdef" and score >= 0.45
    assert match_prompt("Stack the wooden cubes neatly.", path)[0] is None
    # Verify real RUABench W-U12 paraphrase pair matches when W-U12 is replaced by an acquired entry.
    reg2 = dict(skills=[r for r in reg["skills"] if r["skill_id"] != "W-U12"])
    reg2["skills"][-1]["prompt_patterns"] = [
        "Adjust the diverter with the buttons so the ball enters the yellow bin."
    ]
    path2 = write_json(tmp_path / "registry2.json", reg2)
    sid2, score2, _ = match_prompt(
        "Use the buttons to route the ball into the yellow bin.", path2
    )
    assert sid2 == "V14-0123456789abcdef" and score2 >= 0.60
