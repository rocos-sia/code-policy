"""Level 1 V6 skill library. Writers are trusted host operations between episodes.

The index is the sole commit point. Immutable JSON objects are durable before
they can appear there. A reader uses one generation of the index per operation.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import secrets

from ..boundary import BoundaryEnforcer
from ..contracts import EvolutionTier, _count, _digest, _number, _text
from ..toolbox import SkillTuple, _unique_object
from . import runtime
from .channels import Channels, PUBLIC


# Captured at import, before the evaluation host drops filesystem access.
_RUNTIME = sha256(Path(runtime.__file__).read_bytes()).hexdigest()
_GOAL = "orient_and_release"
_MAX_BYTES = 8 * 1024 * 1024


def _encode(data):
    raw = json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if len(raw) > _MAX_BYTES:
        raise ValueError("Oversized library record")
    return raw


def _hash(data):
    return sha256(_encode(data)).hexdigest()


def _manifest(spec, weights, generation):
    """Adapt V6 semantics to a SkillTuple without adding to the legacy registry."""
    required = {
        "goal",
        "program",
        "source",
        "kind",
        "trigger",
        "method",
        "teacher_steps",
    }
    optional = {"parent", "dependencies", "mode", "scope", "action_limit_m", "skill_id"}
    if (
        type(spec) is not dict
        or required - spec.keys()
        or spec.keys() - required - optional
    ):
        raise ValueError("Unexpected or missing skill fields")
    if spec["goal"] not in (_GOAL, "translate_and_release") or spec["source"] not in (
        "seed",
        "engineered",
        "autonomous",
        "assisted",
    ):
        raise ValueError("Unknown effect or provenance")
    if spec["kind"] not in (
        "new_skill",
        "revision",
        "composition",
        "calibration",
        "learning_rule",
    ):
        raise ValueError("Unknown artifact kind")
    for key in ("trigger", "method"):
        _text(spec[key], 2048)
    _count(spec["teacher_steps"])
    parent = spec.get("parent")
    if parent is not None:
        _digest(parent)
    deps = spec.get("dependencies", [])
    if type(deps) is not list or len(deps) > 16:
        raise ValueError("Expected exact dependency versions")
    for dep in deps:
        _digest(dep)
    linear = spec["goal"] == "translate_and_release"
    scope = spec.get(
        "scope", [0.025, 0.205] if linear else [0.10, 0.15]
    )  # planar marker distance with measurement error
    if (
        type(scope) is not list
        or len(scope) != 2
        or not 0 < _number(scope[0]) < _number(scope[1])
    ):
        raise ValueError("Invalid geometry interval")
    limit = _number(spec.get("action_limit_m", 0.008), 1e-8, 0.008)
    program = spec["program"]
    runtime.validate(program, weights)
    model = _hash(weights) if weights is not None else None
    mode = {None: "pure_code", "bc": "il_skill", "residual": "code_residual"}[
        program.get("model")
    ]
    if spec.get("mode", mode) != mode:
        raise ValueError("Model and control mode disagree")
    skill = SkillTuple(
        spec["goal"],
        generation,
        mode,
        _hash(program),
        f"{model}.weights.json" if model else None,
        {"action_limit_m": limit, "rate_hz": 20},
        ("world markers", "within radius interval"),
        "translate_release_v6" if linear else "orient_release_v6",
        PUBLIC,
    )
    return dict(
        schema=1,
        skill=skill.to_dict(),
        goal=spec["goal"],
        mode=mode,
        source=spec["source"],
        kind=spec["kind"],
        trigger=spec["trigger"],
        method=spec["method"],
        teacher_steps=spec["teacher_steps"],
        parent=parent,
        dependencies=deps,
        scope=scope,
        scope_metric="planar marker radius (m)",
        program=program,
        weights_sha256=model,
        runtime_sha256=_RUNTIME,
        input_order=list(PUBLIC),
        frame="world",
        action_limit_m=limit,
        model_inputs=list(runtime.INPUTS) if model else [],
        policy_hz=20,
        units={"position": "m", "time": "s", "angle": "rad", "action": "delta m"},
        postcondition="Contact, then detached within 5 mm and 5 mm/s for 0.3 s"
        if linear
        else "Contact, then detached within 5 deg and 5 deg/s for 0.3 s",
        failure="Timeout 8 s, >15 N, forbidden contact, invalid state or out of bounds",
        recovery="Stop and return control to the host",
    )


def _empty():
    return dict(schema=1, published={}, statuses={}, records={}, history=[], memory=[])


class Store:
    def __init__(self, root: Path, library_id: str, channels: Channels, readonly=False):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", library_id):
            raise ValueError("Invalid library identifier")
        if type(readonly) is not bool or type(channels) is not Channels:
            raise ValueError("Invalid host authority")
        self.boundary = BoundaryEnforcer(root, blind_test_frozen=readonly)
        self.channels = channels
        self.path = self.boundary.repo_root / "skill_library" / "branches" / library_id
        self.readonly = readonly
        if not readonly:
            self._authorize("index.json")
            self.path.mkdir(parents=True, exist_ok=True)
            if not (self.path / "index.json").exists():
                with self._authorize(".lock").open("ab") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if not (self.path / "index.json").exists():
                        if any(p.name != ".lock" for p in self.path.iterdir()):
                            raise ValueError("Missing index in a populated library")
                        self._write("index.json", _empty())
        elif not self.path.is_dir():
            raise FileNotFoundError(self.path)

    def _authorize(self, name):
        path = self.path / name
        self.boundary.assert_write_allowed(
            EvolutionTier.LEVEL1, path.relative_to(self.boundary.repo_root)
        )
        return path

    def _read(self, name, expected=None):
        path = self.path / name
        if (
            path.resolve(strict=True) != path
            or path.stat().st_nlink != 1
            or not path.is_file()
        ):
            raise PermissionError("Refusing linked or irregular library file")
        with path.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES or expected and sha256(raw).hexdigest() != expected:
            raise ValueError(f"Bad size or digest: {name}")
        data = json.loads(raw, object_pairs_hook=_unique_object)
        if _encode(data) != raw:
            raise ValueError("Noncanonical JSON object")
        return data

    def _write(self, name, data):
        target = self._authorize(name)
        if name != "index.json" and target.exists():
            if self._read(name) != data:
                raise ValueError("Immutable object conflict")
            return
        temp = self._authorize(f".tmp-{secrets.token_hex(12)}")
        try:
            with temp.open("xb") as stream:
                stream.write(_encode(data))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, target)
            fd = os.open(self.path, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temp.unlink(missing_ok=True)

    def _index(self):
        index = self._read("index.json")
        if index["schema"] != 1 or index.keys() != _empty().keys():
            raise ValueError("Unknown library schema")
        return index

    @contextmanager
    def _transaction(self):
        with self._authorize(".lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            index = self._index()
            before = _hash(index)
            yield index
            if _hash(index) != before:
                self._write("index.json", index)

    def snapshot(self, *, expected_sha256=None):
        index = self._index()
        digest = _hash(index)
        if expected_sha256 is not None:
            _digest(expected_sha256)
            if digest != expected_sha256:
                raise ValueError("Unexpected library snapshot")
            for version in index["published"].values():
                self._checked(index, version)
        return dict(
            sha256=digest,
            published=index["published"],
            statuses=index["statuses"],
            history=index["history"],
        )

    def restore(self, expected_sha256):
        """Revalidate a resume checkpoint under current host grants."""
        _digest(expected_sha256)
        return self.snapshot(expected_sha256=expected_sha256)

    def _checked(self, index, version, *, preview=False, seen=None):
        _digest(version)
        state = index["statuses"].get(version)
        if state not in ("published", "retired") and not (
            preview and state == "candidate"
        ):
            raise PermissionError("Not an approved skill version")
        spec = self._read(f"{version}.json", version)
        skill = SkillTuple.from_dict(spec["skill"])
        self.channels.require(skill.observation_keys)
        if skill.observation_keys != PUBLIC or spec["runtime_sha256"] != _RUNTIME:
            raise ValueError("Incompatible runtime or sensor contract")
        weights = None
        digest = spec["weights_sha256"]
        if digest is not None:
            _digest(digest)
            weights = self._read(f"{digest}.weights.json", digest)
        # Rebuild the complete host contract, including the model path and shape.
        fields = (
            "goal",
            "program",
            "source",
            "kind",
            "trigger",
            "method",
            "teacher_steps",
            "parent",
            "dependencies",
            "mode",
            "scope",
            "action_limit_m",
        )
        rebuilt = _manifest({key: spec[key] for key in fields}, weights, skill.version)
        if (
            _hash(rebuilt) != version
            or spec["goal"] != index["records"][version]["goal"]
        ):
            raise ValueError("Program or metadata digest mismatch")
        seen = set() if seen is None else seen
        seen.add(version)
        for dep in spec["dependencies"]:
            if dep not in seen:
                self._checked(index, dep, seen=seen)
        return spec, weights

    def propose(self, spec: dict, weights=None):
        spec, weights = json.loads(_encode([spec, weights]))
        self.channels.require(PUBLIC)
        with self._transaction() as index:
            records = index["records"]
            manifest = _manifest(spec, weights, len(records) + 1)
            parents = [manifest["parent"]] if manifest["parent"] else []
            for dep in parents + manifest["dependencies"]:
                self._checked(index, dep)
            # Names, training stories and routing metadata never establish novelty.
            identity = _hash([manifest["program"], weights])
            for version, record in records.items():
                if record["identity"] == identity:
                    return version
            if (
                manifest["kind"] == "new_skill"
                and manifest["goal"] in index["published"]
            ):
                manifest["kind"] = "revision"
            version = _hash(manifest)
            if weights is not None:
                self._write(manifest["skill"]["weights_path"], weights)
            self._write(f"{version}.json", manifest)
            records[version] = dict(identity=identity, goal=manifest["goal"])
            index["statuses"][version] = "candidate"
            self._checked(index, version, preview=True)
            index["history"].append(dict(event="propose", version=version))
            return version

    def validate(self, version):
        self._checked(self._index(), version, preview=True)

    def load(self, version):
        return self._checked(self._index(), version)

    @staticmethod
    def _switch(index, version, event):
        goal = index["records"][version]["goal"]
        old = index["published"].get(goal)
        if old is not None:
            index["statuses"][old] = "retired"
        index["statuses"][version] = "published"
        index["published"][goal] = version
        index["history"].append(dict(event=event, version=version, previous=old))

    def publish(self, version, evidence):
        """The host computes the independent gate, never the candidate."""
        with self._transaction() as index:
            self._checked(index, version, preview=True)
            if index["statuses"][version] == "published":
                return version
            if index["statuses"][version] != "candidate":
                raise ValueError("Use rollback for an earlier publication")
            if (
                evidence["passed"] is not True
                or _count(evidence["n"]) < 30
                or _number(evidence["safe_sr"]) < 0.80
                or _number(evidence["gain_pp"], -100, 100) + 1e-12 < 20
                or _number(evidence["peak_n"], 0, 1e12) > 15
                or _count(evidence["new_core_overloads"])
                or _count(evidence["lost_core"])
            ):
                raise ValueError("Rejected publication evidence")
            index["records"][version]["evidence"] = evidence
            self._switch(index, version, "publish")
        return version

    def quarantine(self, version, reason, evidence=None):
        with self._transaction() as index:
            if index["statuses"].get(version) != "candidate":
                raise ValueError("Expected a candidate")
            index["statuses"][version] = "quarantined"
            index["history"].append(
                dict(
                    event="quarantine",
                    version=version,
                    reason=_text(reason, 2048),
                    evidence=evidence,
                )
            )

    def rollback(self, version):
        with self._transaction() as index:
            self._checked(index, version)
            if index["statuses"][version] != "retired":
                raise ValueError("Expected an earlier publication")
            self._switch(index, version, "rollback")

    def retrieve(self, goal, obs, blocked=(), *, preview=None):
        """One active route per independently verifiable effect, no fallback by name."""
        index = self._index()
        routes = dict(index["published"])
        if preview is not None:
            if self.readonly or index["statuses"].get(preview) != "candidate":
                raise PermissionError(
                    "Candidate preview is restricted to host regression"
                )
            routes[index["records"][preview]["goal"]] = preview
        excluded = {blocked} if type(blocked) is str else set(blocked)
        # Blocking a version blocks the whole effect including aliases and revisions.
        excluded.update(
            row["goal"] for v, row in index["records"].items() if v in excluded
        )
        ranked = []
        for effect, version in routes.items():
            reason = None
            if goal != effect:
                reason = "goal mismatch"
            elif version in excluded or effect in excluded:
                reason = "blocked"
            else:
                try:
                    closure = set()
                    spec, _ = self._checked(
                        index, version, preview=preview == version, seen=closure
                    )
                    packet = self.channels.observation(obs)
                    radius = math.dist(packet["pivot"][:2], packet["tip"][:2])
                    if any(
                        v in excluded or index["records"][v]["goal"] in excluded
                        for v in closure
                    ):
                        reason = "blocked dependency"
                    elif (effect == _GOAL) != (packet["frame"] == "world"):
                        reason = "incompatible geometry"
                    elif not spec["scope"][0] <= radius <= spec["scope"][1]:
                        reason = "outside geometry interval"
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    reason = str(exc)
            ranked.append(dict(version=version, goal=effect, reason=reason))
        ranked.sort(key=lambda row: (row["reason"] is not None, row["version"]))
        selected = (
            ranked[0]["version"] if ranked and ranked[0]["reason"] is None else None
        )
        return selected, ranked

    def execute(self, version):
        spec, weights = self.load(version)
        policy = runtime.Controller(spec["program"], weights)

        def step(obs):
            self.channels.require(spec["input_order"])
            action = policy(obs)
            if math.hypot(*action) > spec["action_limit_m"] + 1e-12:
                raise ValueError("Action outside declared limit")
            return action

        return step

    def remember(self, kind, condition, value):
        """Append only scoped summaries. No episode state, examples or teacher actions."""
        if kind == "body":
            if type(condition) is not dict or set(condition) != {
                "device",
                "calibration",
            }:
                raise ValueError(
                    "Body parameters need exact device and calibration IDs"
                )
            for key in condition.values():
                _text(key)
            if type(value) is not dict or not value:
                raise ValueError("Expected body parameters")
            for key, number in value.items():
                _text(key)
                _number(number, -1e6, 1e6)
        elif kind in ("failure", "learning_rule"):
            _text(condition)
            _text(value, 2048)
        else:
            raise ValueError("Unknown long-term memory kind")
        with self._transaction() as index:
            index["memory"].append(dict(kind=kind, condition=condition, value=value))

    def recall(self, kind, condition):
        return [
            row["value"]
            for row in self._index()["memory"]
            if row["kind"] == kind and row["condition"] == condition
        ]

    def export_published(self, root):
        """Copy only deployed versions, pinned dependencies and body measurements."""
        index = self._index()
        keep = set()
        for version in index["published"].values():
            self._checked(index, version, seen=keep)
        root = Path(root).resolve(strict=True)
        if root.is_relative_to(self.path) or any(root.iterdir()):
            raise FileExistsError("Expected an empty deployment directory")
        dest = Store(root, self.path.name, self.channels)
        with dest._transaction() as clean:
            if clean != _empty():
                raise FileExistsError("Expected an empty deployment branch")
            for version in sorted(keep):
                spec, weights = self._checked(index, version)
                dest._write(f"{version}.json", spec)
                if weights is not None:
                    dest._write(spec["skill"]["weights_path"], weights)
                clean["records"][version] = index["records"][version]
                clean["statuses"][version] = index["statuses"][version]
            clean["published"] = index["published"]
            clean["memory"] = [row for row in index["memory"] if row["kind"] == "body"]
            for version in clean["published"].values():
                dest._checked(clean, version)
        return Store(root, self.path.name, self.channels, readonly=True)
