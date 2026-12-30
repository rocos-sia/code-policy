"""One native RUABench episode per SSH connection, using a minimal runtime bundle."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
from pathlib import Path
import pty
import re
import select
import shlex
import signal
import sys
import tempfile
import time
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

from ._remote_host import PACKAGE, TIMEOUTS, authorized_artifact
from .local_runner import FakeIsaacRunner, InMemoryRunner
from .registry import load_registry, module_file

__all__ = ["RemoteIsaacRunner", "InMemoryRunner", "FakeIsaacRunner"]

_ROOT = Path(__file__).resolve().parents[3]
_RUNTIME = (
    "__init__",
    "__main__",
    "registry",
    "router",
    "server",
    "spec",
    "http_contract",
    "sandbox",
    "_worker",
    "_remote_host",
)
_TOOLS = ("camera", "kinematics", "motion", "http_contract")
_PARCEL_DEPS = (
    "franka_rsi/rsi/v12_ruabench_live/kinematics.py",
    "franka_rsi/rsi/v12_ruabench_live/perception.py",
    "franka_rsi/rsi/v10_ruabench/visual_servo.py",
    "franka_rsi/core/frames.py",
)


def _deploy(archive, registry_path):
    """Copy only explicitly active module bytes. Never copy an experiment tree."""
    registry = load_registry(registry_path)
    sources = {f"{PACKAGE.replace('.', '/')}/{name}.py" for name in _RUNTIME}
    sources.update(
        f"franka_rsi/rsi/v13_ruabench_multitask/{name}.py" for name in _TOOLS
    )
    files = {}
    entries = []
    for entry in registry["skills"]:
        if entry.get("quarantined") or not entry.get("enabled", True):
            continue
        data = module_file(entry).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if entry["module_sha256"] != digest:
            raise ValueError("module digest changed before deployment")
        if entry["origin"] == "k0_seed":
            name = entry["module_path"].replace(".", "/") + ".py"
            if entry["skill_id"] == "C-TR-01":
                sources.update(_PARCEL_DEPS)
        else:
            name = f"promoted/{entry['skill_id']}.py"
            entry = dict(entry, module_path=name)
        files[name] = data
        entries.append(entry)
    for name in sources:
        files[name] = (_ROOT / name).read_bytes()
    # Empty parent packages prevent unrelated package imports at startup.
    for name in list(files):
        for parent in Path(name).parents:
            if parent.parts and parent.parts[0] == "franka_rsi":
                files.setdefault(f"{parent}/__init__.py", b"")
    files["registry.json"] = json.dumps(
        dict(registry, skills=entries), allow_nan=False
    ).encode()
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        for name, data in sorted(files.items()):
            bundle.writestr(name, data)
    archive.seek(0)
    digest = hashlib.sha256(archive.read()).hexdigest()
    archive.seek(0)
    return digest


def _transfer(host, command, password, upload, download, timeout):
    """Use the controlling PTY only for authentication, keeping zip streams binary."""
    pid, terminal = pty.fork()
    if pid == 0:
        try:
            os.dup2(upload.fileno(), 0)
            os.dup2(download.fileno(), 1)
            os.environ.pop("RSI_V14_SSH_PASSWORD", None)
            args = [
                "ssh",
                "-T",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ForwardAgent=no",
                "-o",
                "ForwardX11=no",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "NumberOfPasswordPrompts=1",
                "-o",
                "ConnectTimeout=15",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=3",
                "--",
                host,
                command,
            ]
            os.execvp("ssh", args)
        finally:
            os._exit(127)
    end = time.monotonic() + timeout
    pending = b""
    status = None
    try:
        while True:
            if time.monotonic() >= end:
                raise TimeoutError("SSH episode deadline exceeded")
            done, code = os.waitpid(pid, os.WNOHANG)
            if done:
                status = os.waitstatus_to_exitcode(code)
                break
            if select.select([terminal], [], [], 0.25)[0]:
                try:
                    chunk = os.read(terminal, 4096)
                except OSError:
                    chunk = b""
                if not chunk:
                    time.sleep(0.05)
                    continue
                pending = (pending + chunk)[-512:]
                if re.search(rb"(?i)password:\s*$", pending):
                    if password is None:
                        if not sys.stdin.isatty():
                            raise RuntimeError(
                                "set RSI_V14_SSH_PASSWORD or configure SSH key access"
                            )
                        password = getpass.getpass(f"SSH password for {host}: ")
                    os.write(terminal, password.encode() + b"\n")
                    pending = b""
        if status:
            raise RuntimeError(
                f"remote evaluation failed (SSH exit {status}), inspect host logs"
            )
    finally:
        os.close(terminal)
        if status is None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)


def _collect(archive, target, run_id, readonly):
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if (
            len(names) != len(set(names))
            or not all(map(authorized_artifact, names))
            or sum(item.file_size for item in bundle.infolist()) > 512 * 1024**2
        ):
            raise ValueError("unexpected remote artifacts")
        if readonly and "gap_queue.jsonl" in names:
            raise ValueError("read-only policy emitted a gap")
        summary = json.loads(bundle.read("summary.json"))
        if summary["run_id"] != run_id or "trace.jsonl" not in names:
            raise ValueError("remote episode identity or trace missing")
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            with (target / name).open("xb") as output:
                output.write(bundle.read(name))
        return summary


class RemoteIsaacRunner:
    """Use a known SSH host key and agent or RSI_V14_SSH_PASSWORD for login."""

    def __init__(self, host="sun@192.168.1.133", password=None):
        self.host = host
        self._password = password

    def run(
        self,
        *,
        task_id,
        seed,
        registry_path,
        output_dir,
        readonly,
        sample_interval_s=2.0,
        difficulty="realtime",
    ):
        mode = "realtime" if difficulty == "normal" else difficulty
        timeout = TIMEOUTS[mode]
        run_id = uuid.uuid4().hex
        folder = f"v14_runs/{run_id}"
        args = [
            "-B",
            "-m",
            f"{PACKAGE}._remote_host",
            "--task",
            task_id,
            "--seed",
            str(int(seed)),
            "--difficulty",
            mode,
            "--sample-interval-s",
            str(float(sample_interval_s)),
        ]
        if readonly:
            args.append("--readonly")
        with tempfile.TemporaryFile() as upload, tempfile.TemporaryFile() as download:
            digest = _deploy(upload, registry_path)
            command = " && ".join(
                (
                    "umask 077",
                    'cd "$HOME/rua5080"',
                    "mkdir -p v14_runs",
                    f"mkdir {folder}",
                    f"cd {folder}",
                    "cat > runtime.zip",
                    f"echo '{digest}  runtime.zip' | sha256sum --check --status",
                    "python3 -I -m zipfile -e runtime.zip .",
                    '"$HOME/rua5080/RUABench/.venv-isaac/bin/python" '
                    + shlex.join(args)
                    + " >host.log 2>&1",
                    "cat artifacts.zip",
                )
            )
            try:
                _transfer(
                    self.host,
                    command,
                    self._password or os.environ.get("RSI_V14_SSH_PASSWORD"),
                    upload,
                    download,
                    timeout + 240,
                )
            except (RuntimeError, TimeoutError) as exc:
                raise type(exc)(f"{exc} in ~/rua5080/{folder}") from exc
            download.seek(0)
            return _collect(download, Path(output_dir), run_id, readonly)
