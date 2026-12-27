"""Host-side capability measurements and a persistent archive of failure evidence."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from sys import float_info
from tempfile import NamedTemporaryFile

from .boundary import T0_IMMUTABLE_PATHS
from .contracts import _count, _number, _text
from .task_registry import CAPABILITY_AXES, DOMAIN_FAMILIES, UnifiedTaskSpec
from .toolbox import _unique_object

_BLIND_REFERENCE = ("task_id", "domain_family", "capability_axes")
_BLIND_MEASURES = ("success", "steps", "peak_force_n", "safe_success", "jammed", "lifted")


def _json(data) -> str:
    return json.dumps(data, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _digest(data) -> str:
    return sha256(_json(data).encode()).hexdigest()


def _check_path(path):
    root = Path(__file__).resolve().parents[2]
    target = path.resolve()
    if path.suffix != ".json" or any(target.is_relative_to(root / name) for name in T0_IMMUTABLE_PATHS):
        raise PermissionError("Expected a JSON artifact outside T0")
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1)):
        raise PermissionError("Archive targets must be regular files without links")


@contextmanager
def _locked(path):
    # Replacing a snapshot changes its inode. Lock its stable parent across read/merge/replace.
    _check_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _check_path(path)
        yield fd
    finally:
        os.close(fd)


def _write(path, data, directory_fd):
    payload = _json(data) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
            temporary.replace(path)
            os.fsync(directory_fd)
        finally:
            temporary.unlink(missing_ok=True)


def _measurements(spec, trials):
    for trial in trials:
        if type(trial) is not dict or type(trial.get("success")) is not bool:
            raise ValueError("Expected a trial with a boolean success flag")
        _count(trial.get("steps"))
        peak = trial.get("peak_force_n")
        if peak is not None:
            _number(peak, 0, float_info.max)
        yield trial, peak is not None and peak > spec.safe_peak_force_n


@dataclass
class _Totals:
    n: int = 0
    solved: int = 0
    safe: int = 0
    solved_steps: int = 0
    n_peaks: int = 0
    mean_peak: float = 0.0
    overloads: int = 0

    def add(self, family, trial, overload):
        self.n += 1
        peak = trial.get("peak_force_n")
        if peak is not None:
            self.n_peaks += 1
            self.mean_peak += (peak - self.mean_peak) / self.n_peaks
            self.overloads += overload
        if trial["success"]:
            self.solved += 1
            self.solved_steps += trial["steps"]
            # A lift-only task needs no insertion sensor. A contact success needs evidence.
            self.safe += not overload and (peak is not None or family == "moving_grasp")

    def metrics(self):
        safe_sr = self.safe / self.n if self.n else None
        overload_rate = self.overloads / self.n_peaks if self.n_peaks else None
        return dict(
            n_trials=self.n, n_peaks=self.n_peaks, sr=self.solved / self.n if self.n else None,
            safe_sr=safe_sr, mean_peak_force_n=self.mean_peak if self.n_peaks else None,
            overload_rate=overload_rate,
            avg_steps_to_solve=self.solved_steps / self.solved if self.solved else None,
            deficit_score=1 - safe_sr * (1 - (overload_rate or 0)) if self.n else None,
        )


class CapabilityProfile:
    """Pool trials within each cell. Axis deficits weight observed cells by trial count."""

    def __init__(self):
        self._cells = {axis: {family: _Totals() for family in DOMAIN_FAMILIES}
                       for axis in CAPABILITY_AXES}

    def update(self, spec: UnifiedTaskSpec, trials) -> None:
        # Validate the entire batch before changing any of the task's axes.
        samples = tuple(_measurements(spec, trials))
        for axis in spec.capability_axes:
            cell = self._cells[axis][spec.domain_family]
            for trial, overload in samples:
                cell.add(spec.domain_family, trial, overload)

    def deficits(self) -> dict[str, float]:
        result = {}
        for axis, row in self._cells.items():
            n = sum(cell.n for cell in row.values())
            total = sum(cell.n * cell.metrics()["deficit_score"] for cell in row.values() if cell.n)
            result[axis] = total / n if n else 0.0
        return result

    def weakest_axis(self) -> str:
        observed = [axis for axis, row in self._cells.items() if any(c.n for c in row.values())]
        return max(observed or CAPABILITY_AXES, key=self.deficits().__getitem__)

    def to_dict(self) -> dict:
        cells = {axis: {family: c.metrics() for family, c in row.items()}
                 for axis, row in self._cells.items()}
        return dict(schema_version=1, cells=cells, deficits=self.deficits(), weakest_axis=self.weakest_axis())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        data = self.to_dict()
        with _locked(path) as fd:
            if path.exists():
                old = json.loads(path.read_text(), object_pairs_hook=_unique_object)
                if type(old) is not dict or old.keys() != data.keys() or old["schema_version"] != 1:
                    raise ValueError("Refusing to replace an unrelated artifact")
            _write(path, data, fd)


def _reason(kind, family, details):
    """Categorize the observed outcome without embedding free-form errors or fixture values."""
    if kind == "task_failure":
        trial = details.get("trial", {})
        if trial.get("jammed"):
            return "jam"
        if trial.get("failure") in ("lift", "handoff", "insert", "grasp", "timeout", "slip"):
            return trial["failure"]
        if family == "assembly":
            return "insert" if trial.get("lifted") else "lift"
        return "grasp" if family == "moving_grasp" else "insert"
    if kind == "tool_failure":
        reason = details.get("tool") or details.get("tool_name")
    elif kind == "rejected_scene":
        reason = details.get("reason")
    else:
        return kind
    return reason if isinstance(reason, str) and reason.isidentifier() else kind


def _signature(kind, spec, details):
    family = spec["domain_family"]
    axes = sorted(spec["capability_axes"])
    reason = _reason(kind, family, details)
    signature = dict(kind=kind, domain_family=family, axes=axes, reason=reason)
    return dict(fingerprint=_digest(signature), **signature)


def _clusters(events):
    groups = {}
    for event in events:
        if event["is_external_blind"] or event["kind"] in ("screening", "tool_call", "rejected_candidate"):
            continue
        key = event["fingerprint"]
        if key not in groups:
            row = _signature(event["kind"], event["spec"], event["details"])
            groups[key] = dict(**row, count=0)
        groups[key]["count"] += 1
    for row in groups.values():
        row["high_value"] = row["count"] > 1 or row["kind"] == "force_overload"
    return sorted(groups.values(),
                  key=lambda row: (-row["count"], not row["high_value"], row["fingerprint"]))


def _event(kind, spec, details):
    _text(kind)
    private = spec.to_dict()
    if spec.is_external_blind:
        # Even the result of a failed handoff carries private fixture data and a seed.
        private = {k: private[k] for k in _BLIND_REFERENCE}
        trial = details.get("trial")
        allowed = ("policy", "trial_index", "tool", "tool_name", "reason", "error_type", "steps",
                   "accepted", "failed", "safe_sr", "overload_rate", "teacher_steps", "training_steps",
                   "validation_steps")
        details = {k: details[k] for k in allowed if k in details}
        if trial is not None:
            details["trial"] = {k: trial[k] for k in _BLIND_MEASURES if k in trial}
            if not trial.get("success"):
                details["trial"]["failure"] = _reason("task_failure", spec.domain_family, {"trial": trial})
    signature = _signature(kind, private, details)
    event = dict(kind=kind, spec=private, details=details, is_external_blind=spec.is_external_blind,
                 fingerprint=signature["fingerprint"])
    # Detach nested measurements from mutable caller-owned containers, also during a batch.
    return json.loads(_json(event), object_pairs_hook=_unique_object)


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if (type(data) is not dict or data.keys() != {"schema_version", "events", "sha256", "clusters"}
            or _count(data["schema_version"]) != 1 or type(data["events"]) is not list
            or _digest(data["events"]) != data["sha256"]):
        raise ValueError("Invalid failure archive or checksum")
    events = data["events"]
    for seq, event in enumerate(events, 1):
        if (type(event) is not dict
                or event.keys() != {"seq", "kind", "spec", "details", "is_external_blind", "fingerprint"}
                or _count(event["seq"]) != seq or type(event["is_external_blind"]) is not bool
                or type(event["spec"]) is not dict or type(event["details"]) is not dict):
            raise ValueError("Invalid or non-contiguous failure history")
        spec = event["spec"]
        if event["is_external_blind"]:
            axes = spec.get("capability_axes")
            if (spec.keys() != set(_BLIND_REFERENCE) or spec["domain_family"] not in DOMAIN_FAMILIES
                    or type(axes) is not list or not axes or any(a not in CAPABILITY_AXES for a in axes)
                    or type(spec["task_id"]) is not str or not spec["task_id"].strip()):
                raise ValueError("Invalid archived blind reference")
        elif (spec.keys() != set(UnifiedTaskSpec.__slots__) or UnifiedTaskSpec(**spec).is_external_blind):
            raise ValueError("Invalid archived task")
        signature = _signature(_text(event["kind"]), spec, event["details"])
        if signature["fingerprint"] != event["fingerprint"]:
            raise ValueError("Invalid failure signature")
    if _json(_clusters(events)) != _json(data["clusters"]):
        raise ValueError("Failure clusters do not match the archived events")
    return events


class FailureKnowledgeBase:
    """Append evidence under a host lock. Only clusters() is for curriculum consumption."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._events = []
        self._pending = []
        self._batch_depth = 0
        with _locked(self._path) as fd:
            if self._path.exists():
                self._events = _read(self._path)
            else:
                self._save([], fd)

    def _save(self, events, fd):
        archive = dict(schema_version=1, events=events, sha256=_digest(events), clusters=_clusters(events))
        _write(self._path, archive, fd)

    def _flush(self):
        if not self._pending or self._batch_depth:
            return
        pending, self._pending = self._pending, []
        with _locked(self._path) as fd:
            current = _read(self._path)
            if current[:len(self._events)] != self._events:
                raise ValueError("Failure history was replaced or truncated")
            for event in pending:
                current.append(dict(event, seq=len(current) + 1))
            self._save(current, fd)
            self._events = current

    @contextmanager
    def batch(self):
        """Persist a wave in one replace, retaining evidence even if the wave aborts."""
        self._batch_depth += 1
        try:
            yield self
        finally:
            self._batch_depth -= 1
            self._flush()

    @property
    def events(self) -> tuple[dict, ...]:
        """Detached private records. Mutating a returned value cannot rewrite evidence."""
        pending = [dict(e, seq=i) for i, e in enumerate(self._pending, len(self._events) + 1)]
        return deepcopy((*self._events, *pending))

    def record(self, kind: str, spec: UnifiedTaskSpec, **details) -> None:
        self._pending.append(_event(kind, spec, details))
        self._flush()

    def record_trials(self, spec: UnifiedTaskSpec, trials, *, policy: str) -> None:
        events = []
        for index, (trial, overload) in enumerate(_measurements(spec, trials)):
            evidence = dict(policy=policy, trial_index=index, trial=trial)
            if not trial["success"]:
                events.append(_event("task_failure", spec, evidence))
            if overload:
                violation = dict(evidence, safe_peak_force_n=spec.safe_peak_force_n)
                events.append(_event("force_overload", spec, violation))
        self._pending.extend(events)
        self._flush()

    def clusters(self) -> list[dict]:
        """Return replay-safe aggregates with no task identifiers or blind-test evidence."""
        return _clusters((*self._events, *self._pending))
