"""Resume an audited baseline, bounded synthesis attempts and live selection."""

import ast
import json
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

from ..v14_autonomous_acquisition.registry import canonical, digest, write_json
from .brain import MODEL_CONFIG, v14
from .freeze import (
    MAX_META_ROUNDS,
    MAX_OFFLINE_TRIES,
    beats_u0_on_meta_val,
    U0,
    require_freeze,
    unified_diff,
    verify_u1_star_manifest,
)
from .improver_api import IMPROVER_API_DOC
from .improver_sandbox import exercise, verify_improver_file
from .meta_archive import ARCHIVE, replay_fixtures, forensics
from .scheduler import ClosedLoopArmRunner
from .snapshot import EXCLUDED

FEEDBACK = "meta_round_1_feedback.json"

REQUEST = """Develop a better general-purpose Improver from the historical archive.
Use only IMPROVER_API.md, improver_u0.py and v15_1_archive_summary.json as data.
If provided, use meta_round_1_feedback.json to correct the first round's failures.
Infer transferable causes of failures, cost and replay instability. Write
candidate_improver.py and meta_rationale.md only. Explain causal hypotheses.
No task-specific rules or identifiers. Produce actionable Dev diagnostics
that respond to the evidence. Do not access other files or external services.
"""
OUTPUTS = ("candidate_improver.py", "meta_rationale.md")


class MetaBrain:
    def generate(self, ws, attempt, out_dir=None):
        executable = shutil.which("codex")
        if not executable:
            raise FileNotFoundError("codex")
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            home = Path(tmp) / "codex"
            home.mkdir(mode=0o700)
            auth = home / "auth.json"
            shutil.copyfile(Path.home() / ".codex/auth.json", auth)
            auth.chmod(0o600)
            config = "".join(f"{k} = {v14._json(v)}\n" for k, v in MODEL_CONFIG.items())
            (home / "config.toml").write_text(
                config
                + (
                    'approval_policy = "never"\nweb_search = "disabled"\n'
                    "[features]\nrespect_system_proxy = true\n"
                    "[sandbox_workspace_write]\nnetwork_access = false\n"
                    "exclude_slash_tmp = true\nexclude_tmpdir_env_var = true\n"
                )
            )
            requirements = Path(tmp) / "requirements.toml"
            requirements.write_text(
                f'[mcp_servers]\n[plugins]\n[permissions.filesystem]\ndeny_read = ["{auth}"]\n'
            )
            command, env = v14._isolate(ws, home, requirements, executable)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            # Reuse only the runtime mounts, replacing all three policy inputs.
            mapping = {
                str(ws / a): str(ws / b)
                for a, b in zip(
                    ("API_REFERENCE.md", "EXPERIENCE_CARDS.json", "observations"),
                    ("IMPROVER_API.md", U0.name, ARCHIVE),
                )
            }
            command = [mapping.get(c, c) for c in command]
            if (ws / FEEDBACK).exists():
                feedback = str(ws / FEEDBACK)
                command[-1:-1] = ["--ro-bind", feedback, feedback]
            command += [
                "codex",
                "exec",
                "--json",
                "--ephemeral",
                "--skip-git-repo-check",
                "-C",
                str(ws),
                "-m",
                MODEL_CONFIG["model"],
                "-c",
                f"model_reasoning_effort={v14._json(MODEL_CONFIG['model_reasoning_effort'])}",
                "-s",
                "workspace-write",
                "-",
            ]
            started = time.monotonic()
            with subprocess.Popen(
                command,
                env=env,
                cwd=ws,
                start_new_session=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as process:
                out = err = b""
                try:
                    out, err = process.communicate(REQUEST.encode(), timeout=1200)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    out, err = process.communicate()
                    raise
                finally:
                    if out_dir is not None:
                        folder = Path(out_dir)
                        folder.mkdir(parents=True, exist_ok=True)
                        (folder / "stdout.jsonl").write_bytes(out or b"")
                        (folder / "stderr.log").write_bytes(err or b"")
                        write_json(
                            folder / "meta_brain.json",
                            dict(
                                attempt=attempt,
                                tokens=v14._tokens(out or b""),
                                wall_s=time.monotonic() - started,
                                returncode=process.returncode,
                            ),
                        )
                if process.returncode:
                    raise RuntimeError(
                        f"Isolated meta generation failed (rc={process.returncode})"
                    )


class MockMetaBrain:
    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = []
        self.feedback = []

    def generate(self, ws, attempt):
        if (ws / FEEDBACK).exists():
            self.feedback.append(json.loads((ws / FEEDBACK).read_bytes()))
        self.calls.append(sorted(p.name for p in ws.iterdir()))
        (ws / OUTPUTS[0]).write_text(
            self.candidates[min(attempt, len(self.candidates)) - 1]
        )
        (ws / OUTPUTS[1]).write_text("Offline fixture only.")


def meta_gate(candidate, archive):
    box = verify_improver_file(candidate)
    if ast.dump(ast.parse(box.source)) == ast.dump(ast.parse(U0.read_bytes())):
        raise ValueError("Unchanged baseline")
    diagnoses = {}
    responsive = False
    for case in replay_fixtures(archive):
        outputs = exercise(box, case)
        cards = case["skill_cards"]
        if len(cards) >= 3 and sum(c in cards for c in outputs["select_memory"]) < 3:
            raise ValueError("Skill-card retention floor")
        if case["external_retry"]:
            if [r["score"] for r in case["attempt_history"][-1]["dev_rows"]] != [
                100
            ] * 3:
                raise ValueError("Expected perfect Dev replay")
            responsive = (
                outputs["compose_brief"].strip() != outputs["without_retry"].strip()
            )
            if not responsive:
                raise ValueError("Frozen brief on external_retry")
        diagnosis = outputs["diagnose_dev"]
        if not diagnosis or canonical(outputs) != canonical(exercise(box, case)):
            raise ValueError("Empty or nondeterministic replay")
        if not case["external_retry"]:
            diagnoses.setdefault((case["mode"], case["prompt"]), set()).add(
                canonical(diagnosis)
            )
    if not responsive or not any(len(values) > 1 for values in diagnoses.values()):
        raise ValueError("Missing retry or evidence-dependent diagnosis")
    return box.sha256


def _synthesize(brain, attempt, archive, frozen, out_dir, feedback):
    inputs = {
        "IMPROVER_API.md": IMPROVER_API_DOC.encode(),
        U0.name: U0.read_bytes(),
        ARCHIVE: archive.read_bytes(),
    }
    if feedback is not None:
        inputs[FEEDBACK] = canonical(feedback) + b"\n"
    if (
        digest(inputs[ARCHIVE]) != frozen["archive_sha256"]
        or digest(inputs[U0.name]) != frozen["u0_sha256"]
    ):
        raise ValueError("Meta evidence changed")
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        ws = Path(tmp)
        for name, data in inputs.items():
            (ws / name).write_bytes(data)
            (ws / name).chmod(0o400)
        if isinstance(brain, MetaBrain):
            brain.generate(ws, attempt, out_dir=out_dir)
        else:
            brain.generate(ws, attempt)
        pycache = ws / "__pycache__"
        if pycache.is_dir() and not pycache.is_symlink():
            shutil.rmtree(pycache)
        if set(p.name for p in ws.iterdir()) != set(inputs) | set(OUTPUTS):
            raise ValueError("Unexpected workspace contents")
        for p in ws.iterdir():
            if p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1:
                raise ValueError("Unexpected file type")
            if p.name in inputs and p.read_bytes() != inputs[p.name]:
                raise ValueError("Modified evidence")
            if p.name in OUTPUTS and not 0 < p.stat().st_size <= 65536:
                raise ValueError("Invalid candidate size")
        source, rationale = ((ws / name).read_bytes() for name in OUTPUTS)
        if EXCLUDED.encode() in (source + rationale).upper():
            raise ValueError("Excluded content")
        if not rationale.decode().strip():
            raise ValueError("Missing rationale")
        return source, rationale


def meta_summary(arm):
    state = arm.state
    if state["phase"] != "curriculum_complete":
        raise ValueError("Incomplete Meta-Val")
    tasks = []
    for job in state["completed_jobs"]:
        generations = forensics(arm.work, state, job)
        # Count all regressions, including failed promotion attempts. Preserve
        # partial credit for validated trials even when none could be published.
        scores = [g["val"] for g in generations if g["val"] and g["val"]["valid"] == 2]
        best = max(
            scores, key=arm._rank, default=job.get("parent_val", dict(full=0, mean=0))
        )
        tasks.append(
            dict(
                promoted=job["outcome"] == "val_promoted",
                val=best,
                legacy_failures=sum(g["legacy_failures"] for g in generations),
                generations=generations,
            )
        )
    return dict(
        promotions=sum(t["promoted"] for t in tasks),
        val_full=sum(t["val"]["full"] for t in tasks),
        val_mean=sum(t["val"]["mean"] for t in tasks) / len(tasks),
        episodes=state["used_sim_episodes"],
        tokens=state["used_tokens"],
        wall_s=state["used_wall_s"],
        legacy_failures=sum(t["legacy_failures"] for t in tasks),
        per_task=tasks,
    )


def _readonly(path, data):
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(data)
        Path(f.name).chmod(0o444)
        os.replace(f.name, path)
    if path.is_symlink() or path.read_bytes() != data:
        raise ValueError("Conflicting selection artifacts")
    path.chmod(0o444)


def _lock(root, state, winner=None):
    rounds = state["rounds"]
    comparison = dict(u0_meta=state["u0_meta"], rounds=rounds)
    record = dict(
        **state["identity"],
        meta_promoted=winner is not None,
        winning_round=winner,
        meta_val_comparison=comparison,
    )
    if winner:
        candidate = state["candidate"]
        folder = root / candidate["folder"]
        source, notes = [(folder / name).read_bytes() for name in OUTPUTS]
        if (
            digest(source) != candidate["sha256"]
            or digest(notes) != candidate["rationale_sha256"]
        ):
            raise ValueError("Candidate artifacts changed")
        diff = unified_diff(source)
        for name, raw in (
            ("improver_u1_star.py", source),
            ("meta_rationale.md", notes),
            ("u0_to_u1_star.diff", diff),
        ):
            _readonly(root / name, raw)
        record.update(
            u1_sha256=digest(source),
            diff_sha256=digest(diff),
            rationale_sha256=digest(notes),
        )
    _readonly(root / "meta_val_comparison.json", canonical(comparison) + b"\n")
    record["manifest_sha256"] = digest(canonical(record))
    path = root / "u1_star_manifest.json"
    _readonly(path, canonical(record) + b"\n")
    return verify_u1_star_manifest(path, record["freeze_sha256"])


def evolve_u1_closed_loop(
    freeze_manifest,
    out_dir,
    *,
    brain=None,
    brain_mode="real",
    runner_mode="remote",
    brains=None,
    runners=None,
):
    """Optional policy writers and runners are indexed by arm, baseline first."""
    frozen = require_freeze(freeze_manifest)
    archive = Path(freeze_manifest).with_name(ARCHIVE)
    root = Path(out_dir).resolve()
    if root.is_relative_to(Path(frozen["start_snapshot_dir"])):
        raise ValueError("Keep selection outside K7")
    root.mkdir(parents=True, exist_ok=True)
    brain = brain or MetaBrain()
    identity = dict(
        freeze_sha256=frozen["freeze_sha256"],
        archive_sha256=frozen["archive_sha256"],
        u0_sha256=frozen["u0_sha256"],
        runner_mode=runner_mode,
        brain_mode=brain_mode,
        synthetic=type(brain) is not MetaBrain
        or brain_mode == "mock"
        or runner_mode == "local"
        or runners is not None
        or brains is not None,
    )
    manifest = root / "u1_star_manifest.json"
    checkpoint = root / "meta_state.json"

    def save():
        write_json(checkpoint, dict(state, state_sha256=digest(canonical(state))))

    def evaluate(index, folder, **kwargs):
        arm = ClosedLoopArmRunner(
            freeze_manifest,
            root / "meta_val" / folder,
            phase="meta_val",
            brain_mode=brain_mode,
            runner_mode=runner_mode,
            brain=brains[index] if brains else None,
            runner=runners[index] if runners else None,
            **kwargs,
        )
        arm.run_curriculum()
        return meta_summary(arm)

    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            record = verify_u1_star_manifest(manifest, identity["freeze_sha256"])
            if any(record[k] != v for k, v in identity.items()):
                raise ValueError("Different selection session")
            return record
        state = dict(identity=identity, rounds=[], attempts=[], candidate=None)
        if checkpoint.exists():
            state = json.loads(checkpoint.read_bytes())
            if (
                state.pop("state_sha256") != digest(canonical(state))
                or state["identity"] != identity
            ):
                raise ValueError("Different or modified meta session")
        else:
            save()
        if "u0_meta" not in state:
            state["u0_meta"] = evaluate(0, "arm_u0")
            save()
        baseline = state["u0_meta"]
        for r in range(1, MAX_META_ROUNDS + 1):
            if len(state["rounds"]) >= r:
                row = state["rounds"][r - 1]
                if row["meta"] and beats_u0_on_meta_val(row["meta"], baseline):
                    return _lock(root, state, r)
                continue
            feedback = None
            if r == 2:
                first = state["rounds"][0]["meta"]
                feedback = dict(
                    u0=baseline,
                    round_1=first,
                    delta={
                        k: first[k] - baseline[k] for k in baseline if k != "per_task"
                    }
                    if first
                    else None,
                )
                _readonly(root / FEEDBACK, canonical(feedback) + b"\n")
            for attempt in range(1, MAX_OFFLINE_TRIES + 1):
                folder = root / f"round_{r}_try_{attempt}"
                if state["candidate"] or folder.name in state["attempts"]:
                    continue
                interrupted = folder.exists()
                folder.mkdir(exist_ok=True)
                path = folder / OUTPUTS[0]
                try:
                    if interrupted and not path.exists():
                        raise ValueError("Interrupted synthesis")
                    if not path.exists():
                        code, notes = _synthesize(
                            brain,
                            len(state["attempts"]) + 1,
                            archive,
                            frozen,
                            folder,
                            feedback,
                        )
                        _readonly(folder / OUTPUTS[1], notes)
                        _readonly(path, code)
                    sha = meta_gate(path, archive)
                    state["candidate"] = dict(
                        folder=folder.name,
                        sha256=sha,
                        rationale_sha256=digest((folder / OUTPUTS[1]).read_bytes()),
                    )
                except (
                    SyntaxError,
                    ValueError,
                    RuntimeError,
                    TypeError,
                    subprocess.SubprocessError,
                ) as exc:
                    write_json(folder / "rejected.json", dict(reason=str(exc)[:1024]))
                state["attempts"].append(folder.name)
                save()
            candidate = state["candidate"]
            meta = None
            if candidate:
                meta = evaluate(
                    r,
                    f"round_{r}_arm",
                    candidate=root / candidate["folder"] / OUTPUTS[0],
                    candidate_sha256=candidate["sha256"],
                )
            state["rounds"].append(
                dict(
                    round=r,
                    gate_passed=bool(candidate),
                    offline_tries=sum(
                        name.startswith(f"round_{r}_") for name in state["attempts"]
                    ),
                    meta=meta,
                    u1_sha256=candidate and candidate["sha256"],
                )
            )
            won = meta is not None and beats_u0_on_meta_val(meta, baseline)
            if not won:
                state["candidate"] = None
            save()
            require_freeze(freeze_manifest, identity["freeze_sha256"])
            if won:
                return _lock(root, state, r)
        return _lock(root, state)
