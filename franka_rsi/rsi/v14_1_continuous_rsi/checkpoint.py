"""Durable operation reservations backed by V14's hash chain."""

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import signal
import time

from ..v14_autonomous_acquisition.audit import AuditChain
from ..v14_autonomous_acquisition.registry import canonical, digest, write_json


class Exhausted(RuntimeError):
    """A frozen resource limit would be exceeded."""


class InfrastructureHalt(RuntimeError):
    """Too many successive infrastructure failures."""


def read(path):
    return json.loads(Path(path).read_bytes())


@contextmanager
def deadline(seconds):
    """Bound a blocking CLI operation and preserve any previous process timer."""
    if seconds <= 0:
        raise TimeoutError("Wall budget expired")

    def expired(*_):
        raise TimeoutError("Wall budget expired")

    previous = signal.signal(signal.SIGALRM, expired)
    old, interval = signal.getitimer(signal.ITIMER_REAL)
    start = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, min(seconds, old) if old else seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if old:
            signal.setitimer(
                signal.ITIMER_REAL,
                max(1e-6, old - (time.monotonic() - start)),
                interval,
            )


class Checkpoint:
    def __init__(self, work, manifest, runner_mode, brain_mode, clock=time.monotonic):
        self.work = Path(work).resolve()
        self.manifest = manifest
        self.budget = manifest["budget"]
        self.runner_mode = runner_mode
        self.brain_mode = brain_mode
        self.clock = clock
        self.owner = None
        self._state_path = self.work / "state.json"
        self._pending = self.work / ".pending.json"

    def _recover(self):
        """Replay only checkpoints whose digest was actually appended to the audit."""
        if not self._pending.exists():
            return
        journal = read(self._pending)
        before, target = journal["before"], journal["state"]
        head = read(self.audit.head) if self.audit.head.exists() else None
        lines = (
            self.audit.path.read_bytes().splitlines()
            if self.audit.path.exists()
            else []
        )
        count = before["count"] if before else 0
        if len(lines) == count and head == before:
            # No side effects can start until reserve() returns.
            if before and not self.audit.verify(before["event_hash"]):
                raise ValueError("Corrupt prior checkpoint")
        elif len(lines) == count + 1:
            event = json.loads(lines[-1])
            value = event.pop("event_hash")
            if (
                value != digest(canonical(event))
                or event["output_sha256"] != digest(canonical(target))
                or event["prev_chain_hash"] != (before and before["event_hash"])
                or event["run_id"] != target["run_id"]
            ):
                raise ValueError("Invalid checkpoint journal")
            after = dict(
                run_id=event["run_id"],
                event_id=event["event_id"],
                count=len(lines),
                event_hash=value,
            )
            # V14 fsyncs the record before atomically replacing its head.
            if head == before:
                write_json(self.audit.head, after)
                self.audit = AuditChain(self.work)
            if not self.audit.verify(value):
                raise ValueError("Invalid checkpoint audit")
            write_json(self._state_path, target)
        else:
            raise ValueError("Out-of-order checkpoint")
        self._pending.unlink()

    def _load(self, sealed):
        self.audit = AuditChain(self.work)
        self._recover()
        if self._state_path.exists():
            raw = self._state_path.read_bytes()
            self.state = json.loads(raw)
            if (
                raw != canonical(self.state) + b"\n"
                or not self.audit.verify()
                or self.state["run_id"] != self.audit.run_id
                or json.loads(self.audit.path.read_bytes().splitlines()[-1])[
                    "output_sha256"
                ]
                != digest(canonical(self.state))
            ):
                raise ValueError("Checkpoint or audit integrity failure")
            if (
                self.state["freeze_sha256"] != self.manifest["freeze_sha256"]
                or self.state["runner_mode"] != self.runner_mode
                or not sealed
                and self.state["brain_mode"] != self.brain_mode
            ):
                raise ValueError("Checkpoint freeze or mode differs")
            active = self.state["in_flight"]
            if active:
                self.owner = active["owner"]
                if self.state["phase"] == "sealing":
                    self.state["phase"] = "sealed_incomplete"
                generation = active["resource"] == "candidates"
                self.record(
                    active["key"],
                    {"error": "interrupted generation"} if generation else None,
                    error="interrupted",
                    kind="interrupted",
                    tokens=self.budget["max_tokens_per_candidate"] if generation else 0,
                    elapsed=max(0.0, time.time() - active["started"]),
                )
                self.owner = None
            return
        if sealed or self.audit.head.exists() or self.audit.path.exists():
            raise ValueError("Missing curriculum checkpoint")
        self.state = dict(
            freeze_sha256=self.manifest["freeze_sha256"],
            run_id=self.audit.run_id,
            brain_mode=self.brain_mode,
            runner_mode=self.runner_mode,
            active_snapshot_dir=self.manifest["start_snapshot_dir"],
            active_snapshot_sha256=self.manifest["snapshot_sha256"],
            used_candidates=0,
            used_tokens=0,
            used_sim_episodes=0,
            used_wall_s=0.0,
            consecutive_infra_failures=0,
            completed_jobs=[],
            steps={},
            usage={},
            phase="curriculum",
            in_flight=None,
            failures=[],
        )
        self.commit("start")

    @contextmanager
    def session(self, sealed=False):
        self.work.mkdir(parents=True, exist_ok=True)
        with (self.work / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.owner = None
            self._last = self.clock()
            self._load(sealed)
            yield self

    def usage(self, task):
        return self.state["usage"].setdefault(
            task, dict(candidates=0, sim_episodes=0, tokens=0, wall_s=0.0)
        )

    def commit(self, kind, key=None, *, tokens=0, elapsed=0.0):
        now = self.clock()
        seconds = max(elapsed, now - self._last, 0.0)
        self._last = now
        self.state["used_tokens"] += tokens
        self.state["used_wall_s"] += seconds
        if self.owner is not None:
            account = self.usage(self.owner)
            account["tokens"] += tokens
            account["wall_s"] += seconds
        before = read(self.audit.head) if self.audit.head.exists() else None
        write_json(self._pending, dict(before=before, state=self.state))
        event = self.audit.append(
            kind,
            dict(key=key, task=self.owner, phase=self.state["phase"]),
            output_sha256=digest(canonical(self.state)),
            wall_s=seconds,
            tokens=tokens,
        )
        write_json(self._state_path, self.state)
        self._pending.unlink()
        return event

    def remaining_wall(self):
        remaining = self.budget["max_batch_wall_s"] - self.state["used_wall_s"]
        if self.owner is not None:
            remaining = min(
                remaining,
                self.budget["max_task_wall_s"] - self.usage(self.owner)["wall_s"],
            )
        return remaining - max(0, self.clock() - self._last)

    def guard(self, resource=None, task=None, count=1):
        if (
            self.state["consecutive_infra_failures"]
            >= self.budget["max_consecutive_infra_failures"]
        ):
            raise InfrastructureHalt("Consecutive infrastructure failure limit")
        task = task if task is not None else self.owner
        if self.remaining_wall() <= 0:
            raise Exhausted("Wall budget exhausted")
        if resource is None:
            return
        account = self.usage(task) if task is not None else None
        for name in (resource, "tokens") if resource == "candidates" else (resource,):
            needed = count if name == resource else 1
            if self.state[f"used_{name}"] + needed > self.budget[f"max_total_{name}"]:
                raise Exhausted(f"Batch {name} exhausted")
            if (
                account is not None
                and account[name] + needed > self.budget[f"max_{name}_per_task"]
            ):
                raise Exhausted(f"Task {name} exhausted")

    def reserve(self, key, resource, task):
        if self.state["in_flight"] or key in self.state["steps"]:
            raise ValueError("Duplicate or concurrent operation")
        self.guard(resource, task)
        self.state[f"used_{resource}"] += 1
        self.usage(task)[resource] += 1
        self.state["in_flight"] = dict(
            key=key, resource=resource, task=task, owner=self.owner, started=time.time()
        )
        self.commit("reserved", key)

    def record(self, key, result, *, error=None, tokens=0, elapsed=0.0, kind="episode"):
        active = self.state["in_flight"]
        if active and active["key"] != key:
            raise ValueError("Mismatched operation")
        self.state["in_flight"] = None
        if result is not None:
            self.state["steps"][key] = result
        if error is not None:
            self.state["consecutive_infra_failures"] += 1
            self.state["failures"].append(
                dict(key=key, task=self.owner, error=str(error))
            )
        else:
            self.state["consecutive_infra_failures"] = 0
        return self.commit(kind, key, tokens=tokens, elapsed=elapsed)
