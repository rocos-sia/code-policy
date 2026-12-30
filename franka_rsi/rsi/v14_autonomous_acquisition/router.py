"""Per-stream policies. The only outgoing work on a gap is a queue insertion."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

from ..v13_ruabench_multitask.kinematics import fk, Q_HI_SAFE, Q_LO_SAFE
from ..v13_ruabench_multitask.motion import panda_state, response
from .registry import canonical, digest, load_registry, load_skill_class, match_prompt

HOLD = "CAPABILITY_GAP_HOLD"


def _append_once(path, event):
    # A single writer per router, plus a lock for restarts and concurrent processes.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b", buffering=0) as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        if any(json.loads(line)["event_id"] == event["event_id"] for line in f):
            return
        record = canonical(event) + b"\n"
        if os.write(f.fileno(), record) != len(record):
            raise OSError("Incomplete gap record")
        os.fsync(f.fileno())


class V14Router:
    def __init__(self, registry_path, gap_queue_path=None, readonly=False):
        self.path = Path(registry_path)
        self._version = self._registry_version()
        self.registry = load_registry(self.path)
        self.readonly = readonly
        self.queue = Path(gap_queue_path) if gap_queue_path and not readonly else None
        self._lock = threading.RLock()
        self._streams = OrderedDict()
        self._seen = set()
        self._pending = []
        self._warm = {}
        self.last_trace = {}
        self.writer = None
        if self.queue:
            self.writer = ThreadPoolExecutor(max_workers=1)
            self.writer.submit(lambda: None).result()

    def prewarm(self):
        """Move module imports and worker boot off the first HTTP request."""
        for row in self.registry["skills"]:
            if not row.get("quarantined") and row.get("enabled", True):
                cls = load_skill_class(row)
                if row["module_sha256"] not in self._warm:
                    self._warm[row["module_sha256"]] = cls()

    def flush(self):
        for future in self._pending:
            future.result()
        self._pending.clear()

    @staticmethod
    def _dispose(entry):
        if entry and hasattr(entry[-1], "close"):
            entry[-1].close()

    def reset(self):
        with self._lock:
            for entry in self._streams.values():
                self._dispose(entry)
            self._streams.clear()
            self.last_trace = {}

    def close(self):
        self.reset()
        for policy in self._warm.values():
            self._dispose((policy,))
        self._warm.clear()
        if self.writer:
            self.writer.shutdown()
            self.flush()

    def _registry_version(self):
        metadata = self.path.stat()
        return metadata.st_ino, metadata.st_mtime_ns, metadata.st_size

    def _start(self, episode):
        if not self.readonly and (version := self._registry_version()) != self._version:
            self.registry = load_registry(self.path)
            self._version = version
        sid, score, terms = match_prompt(episode[1], self.registry)
        sha = policy = None
        if sid is not None:
            row = next(r for r in self.registry["skills"] if r["skill_id"] == sid)
            sha = row["module_sha256"]
            factory = load_skill_class(row)
            policy = self._warm.pop(sha, None) or factory()
        elif self.writer and episode not in self._seen:
            self._seen.add(episode)
            event = dict(
                kind="CapabilityGap",
                event_id=digest(canonical(episode)),
                episode_id=episode[0],
                prompt=episode[1],
                phase=HOLD,
            )
            self._pending.append(self.writer.submit(_append_once, self.queue, event))
        return episode, sid, sha, score, terms, policy

    def __call__(self, obs):
        with self._lock:
            started = time.perf_counter()
            stream = (obs.get("stream"), obs["env_id"])
            episode = (obs["episode_id"], obs["prompt"])
            entry = self._streams.get(stream)
            if obs.get("first") or not entry or entry[0] != episode:
                self._dispose(entry)
                entry = self._streams[stream] = self._start(episode)
            self._streams.move_to_end(stream)
            if len(self._streams) > 32:
                self._dispose(self._streams.popitem(last=False)[1])
            _, sid, sha, score, terms, policy = entry
            state = panda_state(obs)
            if policy is None:
                q = np.clip(state[:7], Q_LO_SAFE, Q_HI_SAFE)
                result = response(obs, q, state[7], started)
                phase, tcp = HOLD, fk(state[:7])[0].tolist()
            else:
                result = policy(obs)
                phase, tcp = policy.last_trace["phase"], policy.last_trace["tcp"]
            self.last_trace = dict(
                stream=stream[0],
                env_id=stream[1],
                episode_id=episode[0],
                prompt=episode[1],
                request_id=obs["request_id"],
                skill=sid,
                module_sha256=sha,
                match_score=score,
                matched_terms=terms,
                phase=phase,
                tcp=tcp,
                state=state.tolist(),
                action=result["actions"][0],
                state_sim_time_s=obs.get("state_sim_time_s"),
                image_sim_time_s=obs.get("image_sim_time_s"),
                keyframe=None,
                router_ms=(time.perf_counter() - started) * 1000,
            )
            return result
