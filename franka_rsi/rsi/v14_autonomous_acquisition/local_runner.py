"""Synthetic HTTP fixtures and a deterministic scorer for offline integration tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

import numpy as np

from ..v13_ruabench_multitask.kinematics import Q_INIT, Q_LO_SAFE, Q_HI_SAFE
from .registry import ROOT, load_registry, write_json
from .router import V14Router
from .server import V14Backend

LEGACY_PROMPTS = {
    "W-U12": "Use the buttons to divert the ball to the yellow bin.",
    "C-TR-01": "Pick parcel 5 and place it in the basket.",
}


def observation(prompt, index=0, stamp=0.0, seed=0):
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb[4:8, 4:8, 0] = (index + seed) % 256
    return dict(
        first=index == 0,
        prompt=prompt,
        stream="fixture",
        env_id=0,
        episode_id=seed,
        request_id=index,
        state=[*Q_INIT, 0.08],
        state_sim_time_s=stamp,
        image_sim_time_s=stamp,
        main_rgb=rgb,
        wrist_rgb=rgb,
    )


def legacy_regression(registry_path):
    router = V14Router(registry_path, readonly=True)
    try:
        for sid, prompt in LEGACY_PROMPTS.items():
            for i in range(2):
                result = router(observation(prompt, i, i / 20))
                a = np.asarray(result["actions"])
                if (
                    router.last_trace["skill"] != sid
                    or a.shape != (1, 8)
                    or not np.isfinite(a).all()
                    or (a[0, :7] < Q_LO_SAFE).any()
                    or (a[0, :7] > Q_HI_SAFE).any()
                    or np.max(np.abs(a[0, :7] - Q_INIT)) > 0.25
                    or not 0 <= a[0, 7] <= 0.08
                ):
                    return False
        return True
    finally:
        router.close()


def _simulate(registry_path, output_dir, prompt, seed, readonly, interval):
    started = time.monotonic()
    target = Path(output_dir)
    backend = V14Backend(
        registry_path, target, target / "gap_queue.jsonl", readonly, interval
    )
    try:
        backend.router.prewarm()
        for i, stamp in enumerate([0.0, 0.05, 2.0, 4.0]):
            obs = observation(prompt, i, stamp, seed)
            t = time.perf_counter()
            backend(obs)
            if not i:
                first_ms = (time.perf_counter() - t) * 1000
                first = backend.router.last_trace
    finally:
        backend.close()
    return dict(
        pid=os.getpid(),
        prompt=prompt,
        seed=seed,
        readonly=readonly,
        phase=first["phase"],
        skill=first["skill"],
        module_sha256=first["module_sha256"],
        router_ms=first["router_ms"],
        first_http_ms=first_ms,
        wall_s=time.monotonic() - started,
        video_count=0,
        metrics={},
        valid=True,
        reason="synthetic fixture",
        rejected_replies=0,
        out_of_limit_count=0,
        difficulty="synthetic",
    )


class InMemoryRunner:
    """No physics. Scores can be scripted per generation and seed, never used as real evidence."""

    def __init__(self, scores=None, prompts=None):
        self.scores = scores or {}
        self.prompts = {**LEGACY_PROMPTS, **(prompts or {})}
        self.calls = []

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
        prompt = self.prompts.get(task_id, task_id)
        target = Path(output_dir).resolve()
        registry = load_registry(registry_path)
        if readonly:
            # Fresh, minimal runtime for each cold/baseline episode, no improver or dev data.
            from .remote_runner import _deploy

            with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as f:
                _deploy(f, registry_path)
                with ZipFile(f) as z:
                    z.extractall(tmp)
                local = Path(__file__).resolve()
                (Path(tmp) / local.relative_to(ROOT)).write_bytes(local.read_bytes())
                args = [
                    "registry.json",
                    str(target),
                    prompt,
                    seed,
                    True,
                    sample_interval_s,
                ]
                process = subprocess.run(
                    [sys.executable, "-Bs", "-m", __package__ + ".local_runner"],
                    input=json.dumps(args),
                    capture_output=True,
                    text=True,
                    timeout=40,
                    cwd=tmp,
                    env={
                        "PATH": os.defpath,
                        "PYTHONPATH": tmp,
                        "PYTHONDONTWRITEBYTECODE": "1",
                    },
                )
                if process.returncode:
                    raise RuntimeError(process.stderr[-1200:])
                result = json.loads(process.stdout)
        else:
            result = _simulate(
                registry_path, target, prompt, seed, readonly, sample_interval_s
            )
        row = next(
            (r for r in registry["skills"] if r["skill_id"] == result["skill"]), None
        )
        score = 100 if row else 0
        if row and row["origin"] == "v14_acquired":
            gen = row["lineage"]["candidate_gen"]
            overrides = self.scores.get(gen, {})
            if isinstance(overrides, (tuple, list)):
                override = overrides[seed] if seed < len(overrides) else 100
            else:
                override = overrides.get(seed, 100)
            if isinstance(override, dict):
                result.update(override)
                score = result.get("score", score)
            else:
                score = override
        result.update(task_id=task_id, score=score)
        result.setdefault("status", "success" if score == 100 else "failure")
        write_json(target / "summary.json", result)
        self.calls.append(result)
        return result


FakeIsaacRunner = InMemoryRunner


if __name__ == "__main__":
    print(json.dumps(_simulate(*json.load(sys.stdin)), allow_nan=False))
