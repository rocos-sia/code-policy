"""Private host entry point for a single official episode, never imported by policy code."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from zipfile import ZIP_DEFLATED, ZipFile

PACKAGE = "franka_rsi.rsi.v14_autonomous_acquisition"
TIMEOUTS = {"realtime": 900, "medium": 1800, "low": 2700, "offline": 3600}


def authorized_artifact(name):
    return name in {"summary.json", "trace.jsonl", "gap_queue.jsonl"} or bool(
        re.fullmatch(r"(?:[a-zA-Z0-9_-]+_(?:main|wrist)|review_\d+)\.png", name)
    )


def _stop(proc, sig=signal.SIGTERM):
    if proc.poll() is None:
        os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def _official_steps(binary, options, root, env, log):
    """Resolve the public launcher horizon without reading task definitions."""
    args = ["--spec", PACKAGE + ".spec", *options, "--dry-run"]
    # Some installations expose the launcher's Python API without the eval alias.
    for entrypoint in (
        ["-m", "ruabench", "eval"],
        [
            "-c",
            "from ruabench.runner.evaluation.launcher import main; import sys; "
            "raise SystemExit(main(sys.argv[1:]))",
        ],
    ):
        preview = subprocess.run(
            [str(binary), *entrypoint, *args],
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            timeout=45,
        )
        if preview.returncode:
            continue
        try:
            official = json.loads(preview.stdout)
        except ValueError:
            continue
        if isinstance(official, dict):
            official = official.get("command", official.get("cmd"))
        if not isinstance(official, list) or PACKAGE + ".spec:build" not in official:
            continue
        if "--steps" in official:
            steps = int(official[official.index("--steps") + 1])
            if steps <= 0:
                raise ValueError("invalid official step count")
            return ["--steps", str(steps)]
        # Without an override the official runner owns max_env_steps.
        return []
    raise RuntimeError("official launcher did not resolve the V14 policy")


def _episode(args, work, root, trace):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    binary = Path(sys.executable)
    scratch = work / "policy_home"
    scratch.mkdir(mode=0o700)
    # Neither the SSH session nor the simulator environment is inherited by the policy.
    policy_env = dict(
        HOME=str(scratch),
        PATH=f"{binary.parent}:/usr/bin:/bin",
        PYTHONPATH=f"{work}:{root}",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    server = [
        str(binary),
        "-m",
        PACKAGE,
        "--port",
        str(port),
        "--registry",
        str(work / "registry.json"),
        "--trace-dir",
        str(trace),
        "--sample-interval-s",
        str(args.sample_interval_s),
        "--max-frames",
        "32",
    ]
    if args.readonly:
        server.extend(["--readonly", "--improver", "off"])
    else:
        server.extend(["--gap-queue", str(trace / "gap_queue.jsonl")])

    sim_env = policy_env.copy()
    sim_env.update(
        {
            key: os.environ[key]
            for key in (
                "HOME",
                "USER",
                "LANG",
                "LD_LIBRARY_PATH",
                "DISPLAY",
                "XAUTHORITY",
                "XDG_RUNTIME_DIR",
            )
            if key in os.environ
        }
    )
    sim_env.update(
        OMNI_KIT_ACCEPT_EULA="YES",
        ACCEPT_EULA="Y",
        CUDA_VISIBLE_DEVICES="0",
        VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/nvidia_icd.json",
        RUABENCH_ROOT=str(root),
        RUABENCH_USD_ASSETS=str(root / "assets"),
        RSI_V14_ENDPOINT=endpoint,
        VIRTUAL_ENV=str(binary.parent.parent),
    )
    options = [
        "--task",
        args.task,
        "--seed",
        str(args.seed),
        "--difficulty",
        args.difficulty,
        "--output",
        str(work / "result"),
    ]
    factory = f"{PACKAGE}.spec:build"
    run = [str(binary), "-m", "ruabench", "run", *options, "--policy-factory", factory]
    with (
        (work / "sim.log").open("wb") as log,
        (work / "policy.log").open("wb") as policy_log,
    ):
        run.extend(_official_steps(binary, options, root, sim_env, log))
        service = subprocess.Popen(
            server,
            cwd=work,
            env=policy_env,
            stdin=subprocess.DEVNULL,
            stdout=policy_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 60
            health = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while service.poll() is None and time.monotonic() < deadline:
                try:
                    with health.open(endpoint + "/metadata", timeout=2):
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("policy startup failed")
            sim = subprocess.Popen(
                run,
                cwd=root,
                env=sim_env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                result = sim.wait(timeout=TIMEOUTS[args.difficulty])
            except subprocess.TimeoutExpired:
                return "timeout"
            finally:
                _stop(sim)
            if result or service.poll() is not None:
                return "policy or simulator process failed"
        finally:
            # Let the V14 server drain the PNG and gap writers before collecting.
            _stop(service, signal.SIGINT)
        if service.returncode:
            return "policy shutdown failed"
    return None


def _counter(data, key):
    """Allow nesting in runner diagnostics, but never count absent telemetry as zero."""
    counts = []
    if isinstance(data, dict):
        for name, value in data.items():
            if name == key:
                if type(value) is int and value >= 0:
                    counts.append(value)
                elif isinstance(value, list):
                    counts.append(len(value))
            elif isinstance(value, (dict, list)):
                counts.append(_counter(value, key))
    elif isinstance(data, list):
        counts.extend(
            _counter(item, key) for item in data if isinstance(item, (dict, list))
        )
    return max((n for n in counts if n is not None), default=None)


def _valid(top, episode, difficulty):
    mode = top.get("difficulty", {})
    execution = episode.get("execution", {})
    isaac_ver = str(top.get("versions", {}).get("isaacsim") or "")
    if not (
        isaac_ver.startswith("5.1.0")
        and not top.get("infrastructure_error")
        and mode.get("preset") == difficulty
        and episode.get("environment") == "ruabench"
        and not episode.get("manual_intervention")
        and episode.get("method_kind") in ("vla", "unclassified")
        and episode.get("status") in ("success", "failure")
        and execution.get("physics_hz") == 200
        and execution.get("control_hz") == 20
        and execution.get("num_envs") == 1
        and top.get("rtf", 0) > 0
        and top.get("wall_time_s", 0) > 0
        and math.isclose(
            top["rtf"], top["sim_time_s"] / top["wall_time_s"], rel_tol=1e-5
        )
    ):
        return False
    if difficulty != "offline":
        for kind in ("clock", "image"):
            guard = top.get("realtime_timing", {}).get(kind, {})
            if not 0 <= guard.get("peak_s", -1) <= guard.get("hard_s", -1):
                return False
            if any(
                i["outcome"] not in ("recovered", "episode_ended")
                for i in guard.get("incidents", [])
            ):
                return False
    return True


def _reviews(videos, trace):
    if not videos:
        return
    import cv2
    import numpy as np

    # Include both endpoints of the review. Never return the original video.
    for path in videos:
        capture = cv2.VideoCapture(str(path))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if count <= 0:
                continue
            for i, frame in enumerate(
                np.linspace(0, count - 1, min(count, 8), dtype=int)
            ):
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
                ok, rgb = capture.read()
                if ok:
                    cv2.imwrite(str(trace / f"review_{i:03}.png"), rgb)
            break
        finally:
            capture.release()


def _report(work, trace, args, failure, elapsed):
    path = trace / "trace.jsonl"
    path.touch(exist_ok=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    first = rows[0] if rows else {}
    result = work / "result"
    videos = sorted(result.rglob("*.mp4"))
    summary = dict(
        run_id=work.name,
        difficulty=args.difficulty,
        task_id=args.task,
        seed=args.seed,
        readonly=args.readonly,
        status="invalid",
        score=0,
        valid=False,
        reason=failure or "missing native results or policy trace",
        metrics={},
        rejected_replies=None,
        out_of_limit_count=None,
        wall_s=elapsed,
        video_count=len(videos),
        prompt=first.get("prompt"),
        skill=first.get("skill"),
        phase=first.get("phase"),
        module_sha256=first.get("module_sha256"),
        router_ms=first.get("router_ms"),
        first_http_ms=first.get("backend_ms"),
        max_router_ms=max((r["router_ms"] for r in rows), default=None),
    )
    metrics = list((result / "env_0/episodes").glob("*/episode_metrics.json"))
    if len(metrics) == 1 and (result / "result.json").is_file() and rows:
        top = json.loads((result / "result.json").read_text())
        episode = json.loads(metrics[0].read_text())
        env_result_path = result / "env_0/result.json"
        env_result = (
            json.loads(env_result_path.read_text()) if env_result_path.is_file() else {}
        )
        rejected = _counter([top, episode, env_result], "rejected_replies")
        limits = _counter([top, episode, env_result], "out_of_limit_count")
        score = episode["task_score"]["total"]
        valid = (
            failure is None
            and _valid(top, episode, args.difficulty)
            and rejected is not None
            and limits is not None
            and 0 <= score <= 100
            and (score == 100) == (episode["status"] == "success")
        )
        task_metrics = dict(
            episode.get("metrics")
            or env_result.get("task_result", {}).get("metrics")
            or {}
        )
        if isinstance(episode.get("task_score"), dict):
            pts = episode["task_score"].get("points")
            if isinstance(pts, dict):
                task_metrics.setdefault("score_points", pts)
        summary.update(
            valid=valid,
            status=episode["status"] if valid else "invalid",
            score=score,
            reason=failure
            or episode.get("native_task_reason")
            or episode.get("reason")
            or env_result.get("task_result", {}).get("reason")
            or ("" if valid else "invalid native telemetry"),
            metrics=task_metrics,
            rejected_replies=rejected,
            out_of_limit_count=limits,
            realtime_timing=top.get("realtime_timing"),
            rtf=top.get("rtf"),
            max_env_steps=episode.get("execution", {}).get("max_env_steps"),
        )
    _reviews(videos, trace)
    (trace / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2))
    with ZipFile(work / "artifacts.zip", "w", ZIP_DEFLATED) as archive:
        for artifact in sorted(trace.iterdir()):
            if authorized_artifact(artifact.name) and not artifact.is_symlink():
                archive.write(artifact, artifact.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--difficulty", choices=TIMEOUTS, required=True)
    parser.add_argument("--sample-interval-s", type=float, required=True)
    parser.add_argument("--readonly", action="store_true")
    args = parser.parse_args()
    work = Path.cwd()
    root = work.parents[1] / "RUABench"
    trace = work / "trace"
    trace.mkdir()
    with (root.parent / "gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        failure = _episode(args, work, root, trace)
        _report(work, trace, args, failure, time.monotonic() - start)


if __name__ == "__main__":
    main()
