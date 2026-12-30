"""Screen source, then run the checked bytes in a resource-limited worker.

The policy server uses the same process boundary as the offline verifier. Only
JSON and raw RGB bytes cross that boundary. The host never unpickles a reply.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import re
import select
import stat
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

from ..v13_ruabench_multitask.kinematics import Q_HI_SAFE, Q_INIT, Q_LO_SAFE

_HELPERS = "franka_rsi.rsi.v13_ruabench_multitask"
_PUBLIC = {"motion", "camera", "kinematics"}
_LIBRARIES = {
    "__future__",
    "math",
    "dataclasses",
    "collections",
    "typing",
    "numpy",
    "numpy.typing",
    "numpy.linalg",
    "numpy.random",
    "cv2",
}
_SCIPY = {"ndimage", "spatial", "optimize"}
_MODULE_NAMES = frozenset(
    """
    ruabench isaaclab omni pxr subprocess socket urllib requests http ftplib
    ctypes shutil pathlib os sys importlib builtins pickle marshal tempfile
    pty multiprocessing signal
""".split()
)
_FORBIDDEN = _MODULE_NAMES | frozenset(
    """
    open eval exec compile __import__ globals locals
    vars dir input breakpoint help exit quit setattr delattr memoryview
    read_bytes write_bytes fromfile tofile memmap load save savez savez_compressed
    loadtxt savetxt genfromtxt ctypeslib imread imwrite imshow waitKey VideoCapture
    VideoWriter FileStorage system popen fork spawn
""".split()
)
# Reject embedded benchmark selectors and references to dedicated pack modules.
_SELECTOR = re.compile(r"\b(?:[A-Z][A-Z0-9]*-[A-Z][A-Z0-9]*-\d+|\w+_pack)\b")
_MAX_SOURCE = 512 * 1024
_MAX_REPLY = 16 * 1024
_FIELDS = (
    "stream",
    "env_id",
    "episode_id",
    "request_id",
    "prompt",
    "first",
    "state_sim_time_s",
    "image_sim_time_s",
)


@dataclass
class SandboxReport:
    passed: bool
    ast_errors: list[str]
    runtime_errors: list[str]
    mean_cpu_ms: float
    max_cpu_ms: float
    module_sha256: str


def _worker_env():
    return {
        "PATH": os.defpath,
        "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def worker_versions() -> dict[str, str]:
    """Freeze the worker environment too. -s deliberately removes user-site packages."""
    command = (
        "import platform, json, numpy, cv2, PIL, scipy; "
        "print(json.dumps(dict(python=platform.python_version(), "
        "numpy=numpy.__version__, cv2=cv2.__version__, PIL=PIL.__version__, "
        "scipy=scipy.__version__)))"
    )
    with tempfile.TemporaryDirectory(prefix="v14_versions_") as directory:
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-Bs", "-c", command],
                cwd=directory,
                env=_worker_env(),
                stdin=subprocess.DEVNULL,
                timeout=10,
            )
        )


def allowed_import(module: str, names=()) -> bool:
    if any(n.startswith("_") or n == "*" or n in _FORBIDDEN for n in names):
        return False
    if module in _LIBRARIES or module in {_HELPERS + "." + h for h in _PUBLIC}:
        return True
    if module == _HELPERS:
        return bool(names) and set(names) <= _PUBLIC
    if module == "scipy":
        return bool(names) and set(names) <= _SCIPY
    parts = module.split(".")
    return (
        parts[0] == "scipy"
        and len(parts) >= 2
        and parts[1] in _SCIPY
        and all(not p.startswith("_") for p in parts[2:])
    )


def _source(path: Path) -> bytes:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("candidate must be a regular file")
    with path.open("rb") as handle:
        data = handle.read(_MAX_SOURCE + 1)
    if len(data) > _MAX_SOURCE:
        raise ValueError("candidate source exceeds 512 KiB")
    return data


def _inspect(source: bytes) -> list[str]:
    try:
        tree = ast.parse(source.decode("utf-8"), filename="candidate_skill.py")
    except (ValueError, SyntaxError, RecursionError) as exc:
        return [str(exc)]
    errors = []
    aliases = set()
    getters = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        reason = None
        if isinstance(node, ast.Import):
            for item in node.names:
                if not allowed_import(item.name):
                    reason = f"forbidden import {item.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level or not allowed_import(
                node.module or "", [a.name for a in node.names]
            ):
                reason = f"forbidden import from {node.module}"
            if node.module == _HELPERS + ".motion":
                aliases.update(
                    a.asname or a.name for a in node.names if a.name == "Skill"
                )
        elif isinstance(node, (ast.Name, ast.Attribute, ast.alias, ast.arg)):
            if isinstance(node, ast.Name):
                name = node.id
            elif isinstance(node, ast.Attribute):
                name = node.attr
            elif isinstance(node, ast.arg):
                name = node.arg
            else:
                name = node.asname or ""
            if (
                name in _FORBIDDEN
                or _SELECTOR.search(name)
                or (name == "getattr" and node not in getters)
                or (name.startswith("__") and name not in {"__init__", "__call__"})
            ):
                reason = f"forbidden reference {name}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _SELECTOR.search(node.value) or node.value in _MODULE_NAMES:
                reason = "forbidden module, benchmark selector or builtin"
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
        ):
            if (
                len(node.args) < 2
                or not isinstance(node.args[1], ast.Constant)
                or not isinstance(node.args[1].value, str)
                or node.args[1].value.startswith("_")
            ):
                reason = "getattr requires a literal public attribute"
        if reason:
            errors.append(f"line {node.lineno}: {reason}")
            if len(errors) >= 16:
                break

    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    if "Policy" not in classes:
        errors.append("missing class Policy")
    else:
        methods = set()
        todo = [classes["Policy"]]
        seen = set()
        while todo:
            cls = todo.pop()
            if cls.name in seen:
                continue
            seen.add(cls.name)
            methods.update(n.name for n in cls.body if isinstance(n, ast.FunctionDef))
            if any(
                (isinstance(n, ast.Attribute) and n.attr == "last_trace")
                or (isinstance(n, ast.Name) and n.id == "last_trace")
                for n in ast.walk(cls)
            ):
                methods.add("last_trace")
            for base in cls.bases:
                if isinstance(base, ast.Name) and base.id in classes:
                    todo.append(classes[base.id])
                elif (isinstance(base, ast.Name) and base.id in aliases) or (
                    isinstance(base, ast.Attribute) and base.attr == "Skill"
                ):
                    methods.update(("reset", "__call__", "last_trace"))
        if not {"reset", "__call__", "last_trace"} <= methods:
            errors.append("Policy requires reset(), __call__(obs) and last_trace")
    return errors


def verify_candidate_ast(code_path) -> list[str]:
    """An empty error list passes this screen. Execution still requires isolation."""
    try:
        return _inspect(_source(Path(code_path)))
    except (ValueError, OSError) as exc:
        return [str(exc)]


def _remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("candidate timeout")
    return seconds


def _read_exact(pipe, size, deadline):
    data = bytearray()
    while len(data) < size:
        if not select.select([pipe], [], [], _remaining(deadline))[0]:
            raise TimeoutError("candidate timeout")
        chunk = os.read(pipe.fileno(), size - len(data))
        if not chunk:
            raise RuntimeError("candidate worker exited without a reply")
        data.extend(chunk)
    return data


def _vector(values, size):
    if (
        not isinstance(values, list)
        or len(values) != size
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
    ):
        raise ValueError(f"expected {size} finite numbers")
    return np.asarray(values, dtype=float)


class IsolatedPolicy:
    """One persistent, independently resettable interpreter for one policy."""

    def __init__(self, path, expected_sha256, *, timeout_s=20.0):
        deadline = time.monotonic() + timeout_s
        source = _source(Path(path))
        if hashlib.sha256(source).hexdigest() != expected_sha256:
            raise ValueError("candidate SHA-256 mismatch")
        errors = _inspect(source)
        if errors:
            raise ValueError("; ".join(errors))
        self._previous = None
        self.last_trace = {}
        self._tmp = tempfile.TemporaryDirectory(prefix="v14_policy_")
        self._proc = None
        try:
            self._proc = subprocess.Popen(
                [
                    sys.executable,
                    "-Bs",
                    str(Path(__file__).with_name("_worker.py").resolve()),
                ],
                cwd=self._tmp.name,
                env=_worker_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                bufsize=0,
            )
            os.set_blocking(self._proc.stdin.fileno(), False)
            self._exchange(
                {"source": source.decode("utf-8"), "digest": expected_sha256},
                (),
                deadline,
            )
        except BaseException:
            self.close()
            raise

    def _exchange(self, header, images, deadline):
        try:
            payload = json.dumps(header, allow_nan=False).encode()
            stdin, stdout = self._proc.stdin, self._proc.stdout
            for data in (struct.pack("!I", len(payload)), payload, *images):
                view = memoryview(data)
                while view:
                    if not select.select([], [stdin], [], _remaining(deadline))[1]:
                        raise TimeoutError("candidate timeout")
                    view = view[os.write(stdin.fileno(), view) :]
            (size,) = struct.unpack("!I", _read_exact(stdout, 4, deadline))
            if not 0 < size <= _MAX_REPLY:
                raise ValueError("invalid worker reply length")
            reply = json.loads(_read_exact(stdout, size, deadline))
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply
        except BaseException:
            self.close()
            raise

    def reset(self):
        self._exchange({"reset": True}, (), time.monotonic() + 2.0)
        self.last_trace = {}
        self._previous = None

    def __call__(self, obs):
        return self._infer(obs, time.monotonic() + 1.0)

    def _infer(self, obs, deadline):
        started = time.perf_counter()
        state = _vector(np.asarray(obs["state"]).tolist(), 8)
        public = {k: obs[k] for k in _FIELDS if k in obs}
        public["state"] = state.tolist()
        frames, shapes = [], {}
        for name in ("main_rgb", "wrist_rgb"):
            if obs.get(name) is None:
                continue
            image = np.ascontiguousarray(obs[name], dtype=np.uint8)
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"expected RGB array for {name}")
            frames.append(memoryview(image).cast("B"))
            shapes[name] = image.shape
        reply = self._exchange({"obs": public, "shapes": shapes}, frames, deadline)
        actions = reply["actions"]
        if not isinstance(actions, list) or len(actions) != 1:
            raise ValueError("expected exactly one HTTP action")
        action = _vector(actions[0], 8)
        q = action[:7]
        if np.any(q < Q_LO_SAFE) or np.any(q > Q_HI_SAFE):
            raise ValueError("Panda joint limit exceeded")
        if not 0.0 <= action[7] <= 0.08:
            raise ValueError("gripper width outside [0, 0.08]")
        if np.max(np.abs(q - state[:7])) > 0.25 + 1e-9 or (
            self._previous is not None
            and np.max(np.abs(q - self._previous)) > 0.25 + 1e-9
        ):
            raise ValueError("joint step exceeds 0.25 rad")
        timing = reply["model_inference_s"]
        if type(timing) not in (float, int) or not math.isfinite(timing) or timing < 0:
            raise ValueError("invalid model_inference_s")
        phase = reply["phase"]
        if not isinstance(phase, str) or not phase or len(phase) > 128:
            raise ValueError("invalid last_trace.phase")
        self.last_trace = {"phase": phase, "tcp": _vector(reply["tcp"], 3).tolist()}
        self._previous = q
        self.cpu_ms = float(reply["cpu_ms"])
        if not math.isfinite(self.cpu_ms) or self.cpu_ms < 0:
            raise ValueError("invalid CPU timing")
        return dict(
            env_id=obs["env_id"],
            episode_id=obs["episode_id"],
            request_id=obs["request_id"],
            actions=[action.tolist()],
            model_inference_s=time.perf_counter() - started,
        )

    def close(self):
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.kill()
            self._proc.wait()
            self._proc.stdin.close()
            self._proc.stdout.close()
        self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _samples(directory):
    from PIL import Image

    records = {}
    if directory is not None:
        directory = Path(directory)
        trace = directory / "trace.jsonl"
        if trace.is_file():
            with trace.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row.get("keyframe"):
                        records[row["keyframe"]] = row
        for path in sorted(directory.glob("*_main*.png")):
            for suffix in ("_main.png", "_main_rgb.png"):
                if path.name.endswith(suffix):
                    records.setdefault(path.name[: -len(suffix)], {})
    pairs = []
    for stem, row in records.items():
        if not isinstance(stem, str) or Path(stem).name != stem:
            continue
        for suffix in (".png", "_rgb.png"):
            paths = [directory / (stem + "_" + k + suffix) for k in ("main", "wrist")]
            if all(p.is_file() and not p.is_symlink() for p in paths):
                pairs.append((row, paths))
                break

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    prompt = next(
        (r["prompt"] for r in records.values() if r.get("prompt")), "synthetic"
    )
    for i in range(40):
        main = wrist = blank
        state = [*Q_INIT, 0.08]
        # Retain temporal order and let the policy see a real first frame.
        # Reserve at least eight synthetic ticks even for a full 32-pair probe.
        if i < min(32, len(pairs)):
            row, paths = pairs[i]
            images = []
            for path in paths:
                with Image.open(path) as image:
                    images.append(np.asarray(image.convert("RGB").resize((640, 480))))
            main, wrist = images
            state = row.get("state", state)
        yield dict(
            first=i == 0,
            env_id=0,
            episode_id=0,
            request_id=i,
            stream="sandbox",
            prompt=prompt,
            state=state,
            state_sim_time_s=i / 20,
            image_sim_time_s=i / 20,
            main_rgb=main,
            wrist_rgb=wrist,
        )


def verify_candidate_subprocess(
    code_path, sample_frames_dir=None, timeout_s=20.0
) -> SandboxReport:
    """Smoke-test 40 ticks. Independently time the full call as well as worker CPU."""
    deadline = time.monotonic() + timeout_s
    digest = ""
    cpu, wall = [], []
    errors = []
    try:
        data = _source(Path(code_path))
        digest = hashlib.sha256(data).hexdigest()
        ast_errors = _inspect(data)
        if ast_errors:
            return SandboxReport(False, ast_errors, [], 0.0, 0.0, digest)
        with IsolatedPolicy(
            code_path, digest, timeout_s=_remaining(deadline)
        ) as policy:
            for obs in _samples(sample_frames_dir):
                result = policy._infer(obs, deadline)
                wall.append(1000 * result["model_inference_s"])
                cpu.append(policy.cpu_ms)
        if max(sum(cpu), sum(wall)) / len(cpu) >= 15.0:
            errors.append("mean CPU or end-to-end inference latency >= 15 ms")
    except TimeoutError:
        errors.append("candidate timeout")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}"[:512])
    return SandboxReport(
        not errors,
        [],
        errors,
        sum(cpu) / max(len(cpu), 1),
        max(cpu, default=0.0),
        digest,
    )
