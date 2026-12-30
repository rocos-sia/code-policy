"""HTTP backend with asynchronous paired frame and action traces."""

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time

from PIL import Image

from .router import V14Router


def _record(log, directory, trace, images):
    for name, rgb in images.items():
        Image.fromarray(rgb).save(
            directory / f"{trace['keyframe']}_{name}.png", compress_level=1
        )
    log.write(json.dumps(trace, allow_nan=False) + "\n")


class V14Backend:
    def __init__(
        self,
        registry_path,
        trace_dir=None,
        gap_queue_path=None,
        readonly=False,
        sample_interval_s=2.0,
        max_frames=32,
    ):
        if (
            not math.isfinite(sample_interval_s)
            or sample_interval_s <= 0
            or max_frames < 0
        ):
            raise ValueError("Invalid capture settings")
        self.router = V14Router(registry_path, gap_queue_path, readonly)
        self.interval = sample_interval_s
        self.limit = max_frames
        self.previous = {}
        self.run = time.time_ns()
        self.sequence = 0
        self.writer = None
        if trace_dir is not None:
            self.directory = Path(trace_dir)
            self.directory.mkdir(parents=True, exist_ok=True)
            self.log = (self.directory / "trace.jsonl").open("a", buffering=1)
            self.writer = ThreadPoolExecutor(max_workers=1)
            self.pending = []
            self.writer.submit(lambda: None).result()

    def reset(self):
        self.router.reset()
        self.previous.clear()

    def close(self):
        try:
            self.router.close()
        finally:
            if self.writer:
                self.writer.shutdown()
                self.log.close()
                for future in self.pending:
                    future.result()

    def __call__(self, obs):
        started = time.perf_counter()
        result = self.router(obs)
        if not self.writer:
            return result
        trace = self.router.last_trace
        stream = (trace["stream"], trace["env_id"])
        episode = (trace["episode_id"], trace["prompt"])
        current = (trace["skill"], trace["phase"])
        now = trace["state_sim_time_s"]
        prior, phase, count, due = self.previous.get(stream, (None, None, 0, None))
        if obs.get("first") or prior != episode:
            phase, count, due = None, 0, None
        periodic = now is not None and (due is None or now + 1e-8 >= due)
        images = {}
        if count < self.limit and (phase != current or periodic):
            images = {
                name: obs[name + "_rgb"][..., :3].copy()
                for name in ("main", "wrist")
                if obs.get(name + "_rgb") is not None
            }
            if images:
                count += 1
                self.sequence += 1
                trace["keyframe"] = f"{self.run}_{self.sequence:06d}"
                if periodic:
                    due = now + self.interval
        self.previous[stream] = episode, current, count, due
        while self.pending and self.pending[0].done():
            self.pending.pop(0).result()
        trace["backend_ms"] = (time.perf_counter() - started) * 1000
        self.pending.append(
            self.writer.submit(_record, self.log, self.directory, trace, images)
        )
        return result
