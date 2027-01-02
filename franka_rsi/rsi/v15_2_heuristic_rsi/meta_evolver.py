"""First passing candidate wins. Each launch sees the same three evidence files."""

import ast
import fcntl
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from ..v14_autonomous_acquisition.registry import canonical, digest, write_json
from .ag_bridge import IPC_ENV, invoke_via_ipc
from .brain import MODEL_CONFIG, v14
from .freeze import (
    MAX_META_CANDIDATES,
    U0,
    require_freeze,
    unified_diff,
    verify_h1_manifest,
)
from .heuristic_api import HEURISTIC_API_DOC
from .heuristic_sandbox import deterministic_replay, verify_heuristic_file
from .meta_archive import ARCHIVE, heuristic_replay_fixtures

REQUEST = """Develop a general-purpose HeuristicPolicy using only HEURISTIC_API.md,
heuristic_u0.py and v15_2_archive_summary.json. Write candidate_heuristic.py
and meta_rationale.md only. Explain transferable hypotheses. Conserve cards,
recover strong parents, exploit complementary behavior and contrast, and
reject duplicate retries before simulation. Avoid long instructions, hidden
inputs, task-specific rules, identifiers, other files and external services.
"""
OUTPUTS = ("candidate_heuristic.py", "meta_rationale.md")


class MetaBrain:
    def generate(self, ws, attempt, out_dir=None):
        ipc_dir = os.environ.get(IPC_ENV)
        if ipc_dir:
            started = time.monotonic()
            out, err, error = invoke_via_ipc(
                ipc_dir=Path(ipc_dir),
                kind="meta",
                ws=ws,
                request=REQUEST,
                outputs=OUTPUTS,
                timeout_s=1200,
            )
            wall_s = time.monotonic() - started
            if out_dir is not None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                (Path(out_dir) / "stdout.jsonl").write_bytes(out)
                (Path(out_dir) / "stderr.log").write_bytes(err)
                write_json(
                    Path(out_dir) / "meta_brain.json",
                    dict(
                        attempt=attempt,
                        tokens=v14._tokens(out),
                        wall_s=wall_s,
                        returncode=0 if not error else 1,
                        error=error,
                    ),
                )
            if error:
                raise RuntimeError(f"Isolated meta generation failed ({error})")
            return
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
                    ("HEURISTIC_API.md", U0.name, ARCHIVE),
                )
            }
            command = [mapping.get(c, c) for c in command]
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
                expired = False
                try:
                    out, err = process.communicate(REQUEST.encode(), timeout=1200)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    out, err = process.communicate()
                    expired = True
                wall_s = time.monotonic() - started
                if out_dir is not None:
                    out_bytes, err_bytes = out or b"", err or b""
                    Path(out_dir).mkdir(parents=True, exist_ok=True)
                    (Path(out_dir) / "stdout.jsonl").write_bytes(out_bytes)
                    (Path(out_dir) / "stderr.log").write_bytes(err_bytes)
                    write_json(
                        Path(out_dir) / "meta_brain.json",
                        dict(
                            attempt=attempt,
                            tokens=v14._tokens(out_bytes),
                            wall_s=wall_s,
                            returncode=process.returncode,
                        ),
                    )
                if expired:
                    raise RuntimeError("Meta generation timed out")
                if process.returncode:
                    raise RuntimeError(
                        f"Isolated meta generation failed (rc={process.returncode})"
                    )


class MockMetaBrain:
    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = []

    def generate(self, ws, attempt):
        self.calls.append(sorted(p.name for p in ws.iterdir()))
        (ws / OUTPUTS[0]).write_text(
            self.candidates[min(attempt, len(self.candidates)) - 1]
        )
        (ws / OUTPUTS[1]).write_text("Offline fixture only.")


def meta_gate(candidate, archive):
    box = verify_heuristic_file(candidate)
    if ast.dump(ast.parse(box.source)) == ast.dump(ast.parse(U0.read_bytes())):
        raise ValueError("Unchanged baseline")
    for case in heuristic_replay_fixtures(archive):
        outputs = deterministic_replay(box, case)
        cards = case["skill_cards"]
        if sum(c in cards for c in outputs["select_memory"]) < min(5, len(cards)):
            raise ValueError("Skill-card retention failed")
        label = case["label"]
        p = outputs["select_parents"]
        if label in ("broken", "regressed", "complement") and p["primary_gen"] != 1:
            raise ValueError("DGM recovery failed")
        if label == "complement" and 2 not in (p["complement_gen"], p["contrast_gen"]):
            raise ValueError("Missing complement or contrast")
        choice = outputs["check_novelty"]
        if label in ("duplicate", "near", "near_two") and choice["accept"]:
            raise ValueError("Duplicate novelty rejection failed")
        if label == "novel" and not choice["accept"]:
            raise ValueError("Novel candidate rejected")
    return box.sha256


def _synthesize(brain, attempt, archive, frozen, out_dir=None):
    inputs = {
        "HEURISTIC_API.md": HEURISTIC_API_DOC.encode(),
        U0.name: U0.read_bytes(),
        ARCHIVE: archive.read_bytes(),
    }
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
        if not rationale.decode().strip():
            raise ValueError("Missing rationale")
        return source, rationale


def evolve_h1(freeze_manifest, out_dir, *, brain=None):
    frozen = require_freeze(freeze_manifest)
    archive = Path(freeze_manifest).with_name(ARCHIVE)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "h1_manifest.json"
    brain = brain or MetaBrain()
    identity = dict(
        freeze_sha256=frozen["freeze_sha256"],
        synthetic=type(brain) is not MetaBrain,
    )
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = root / "binding.json"
        if not binding.exists():
            write_json(binding, identity)
        if binding.read_bytes() != canonical(identity) + b"\n":
            raise ValueError("Different evolution session")
        if manifest.exists():
            return verify_h1_manifest(manifest, frozen["freeze_sha256"])
        for i in range(1, MAX_META_CANDIDATES + 1):
            folder = root / f"attempt_{i}"
            if (folder / "rejected.json").exists():
                continue
            candidate = folder / OUTPUTS[0]
            rationale = folder / OUTPUTS[1]
            try:
                if not folder.exists():
                    folder.mkdir()
                    code, notes = _synthesize(brain, i, archive, frozen, out_dir=folder)
                    rationale.write_bytes(notes)
                    candidate.write_bytes(code)
                if not candidate.exists():
                    raise ValueError("Interrupted generation")
                sha = meta_gate(candidate, archive)
            except (
                SyntaxError,
                ValueError,
                RuntimeError,
                TypeError,
                RecursionError,
                subprocess.SubprocessError,
            ) as exc:
                write_json(folder / "rejected.json", dict(reason=str(exc)[:1024]))
                continue
            require_freeze(freeze_manifest, frozen["freeze_sha256"])
            code, notes = candidate.read_bytes(), rationale.read_bytes()
            if digest(code) != sha:
                raise ValueError("Winning candidate changed")
            diff = unified_diff(code)
            for name, data in (
                ("heuristic_h1.py", code),
                ("u0_to_h1.diff", diff),
                ("meta_rationale.md", notes),
            ):
                path = root / name
                if not path.exists():
                    with path.open("xb") as stream:
                        stream.write(data)
                    path.chmod(0o444)
                if path.read_bytes() != data:
                    raise ValueError("Conflicting H1 artifacts")
            record = dict(
                **identity,
                attempt=i,
                gate_passed=True,
                h1_sha256=sha,
                u0_sha256=frozen["u0_sha256"],
                diff_sha256=digest(diff),
                rationale_sha256=digest(notes),
                archive_sha256=frozen["archive_sha256"],
            )
            record["manifest_sha256"] = digest(canonical(record))
            write_json(manifest, record).chmod(0o444)
            return verify_h1_manifest(manifest, frozen["freeze_sha256"])
    raise ValueError("Frozen Meta-Gate rejected all candidates")
