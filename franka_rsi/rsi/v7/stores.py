"""Append-only V7 knowledge snapshots. Callers keep the trusted root separately."""

import hashlib
import json
from pathlib import Path


def _encode(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(obj) -> str:
    return _sha(_encode(obj))


def _check_keys(value):
    # JSON stringifies numeric keys, potentially changing sort order on reload.
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Knowledge object keys must be strings")
            _check_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_keys(item)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class _Store:
    fields = {}

    def __init__(self):
        self._rows = []
        self._frozen = False

    @property
    def records(self) -> list[dict]:
        """Return detached records so nested edits cannot change a stored version."""
        return [json.loads(row) for row in self._rows]

    def _validate(self, record):
        for field, kind in self.fields.items():
            value = record.get(field)
            if not isinstance(value, kind) or isinstance(value, bool):
                raise ValueError(f"Invalid or missing {field}")

    def add(self, record: dict) -> str:
        if self._frozen:
            raise TypeError("Loaded knowledge is read-only")
        if not isinstance(record, dict):
            raise ValueError("Knowledge records must be JSON objects")
        self._validate(record)
        _check_keys(record)
        row = _encode(record)
        self._rows.append(row)
        return _sha(row)


class ActionSkillStore(_Store):
    fields = {"kind": str, "preconditions": list, "program": dict}

    def _validate(self, record):
        super()._validate(record)
        if record["kind"] not in ("pure_code", "code_plus_residual"):
            raise ValueError("Unknown skill kind")
        if not all(isinstance(item, str) for item in record["preconditions"]):
            raise ValueError("Skill preconditions must be strings")

    def controller(self, index: int | str = -1):
        """Construct a controller by index or by the version returned by add()."""
        if isinstance(index, str):
            row = next((row for row in self._rows if _sha(row) == index), None)
            if row is None:
                raise KeyError(index)
        else:
            row = self._rows[index]
        from .student import Controller

        return Controller(json.loads(row)["program"])


class BodyKnowledgeStore(_Store):
    fields = {
        "robot_id": str,
        "actuator_profile": str,
        "tau": (int, float),
        "ci": list,
        "sources": list,
    }

    def lookup(self, robot_id: str, actuator_profile: str) -> dict | None:
        for row in reversed(self._rows):
            record = json.loads(row)
            if (
                record["robot_id"] == robot_id
                and record["actuator_profile"] == actuator_profile
            ):
                return record
        return None


class PhysicsLawStore(_Store):
    fields = {
        "condition": str,
        "model": dict,
        "rmse": (int, float),
        "sources": list,
        "uncertainty": (int, float),
    }

    def lookup(self, condition: str) -> list[dict]:
        return [record for record in self.records if record["condition"] == condition]


class LearningExperienceStore(_Store):
    pass


_LAYERS = {
    "l1_skills.json": ActionSkillStore,
    "l2_body.json": BodyKnowledgeStore,
    "l3_physics_laws.json": PhysicsLawStore,
    "l4_experience.jsonl": LearningExperienceStore,
}
_LINEAGE = "l5_meta_lineage.json"
_MANIFEST = "knowledge.json"


def publish(directory: Path, layers: tuple, lineage: dict) -> str:
    """Publish one snapshot, writing the manifest last. Run paths do not enter the hash."""
    if not isinstance(lineage, dict):
        raise ValueError("Lineage must be a JSON object")
    _check_keys(lineage)
    payloads = {}
    records = {}
    for (name, cls), store in zip(_LAYERS.items(), layers, strict=True):
        if not isinstance(store, cls):
            raise TypeError(f"Expected {cls.__name__} for {name}")
        rows = tuple(store._rows)
        records[name] = [_sha(row) for row in rows]
        if name.endswith(".jsonl"):
            payloads[name] = b"".join(row + b"\n" for row in rows)
        else:
            payloads[name] = b"[" + b",".join(rows) + b"]\n"
    lineage_row = _encode(lineage)
    records[_LINEAGE] = [_sha(lineage_row)]
    payloads[_LINEAGE] = lineage_row + b"\n"
    files = {name: _sha(data) for name, data in payloads.items()}
    manifest = {"schema": "rsi-v7", "files": files, "records": records}
    root = digest(manifest)
    payloads[_MANIFEST] = _encode({**manifest, "root": root}) + b"\n"

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in payloads:
        target = directory / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    for name, data in payloads.items():
        with (directory / name).open("xb") as stream:
            stream.write(data)
    return root


def load(directory: Path, expected_root: str) -> tuple:
    """Check the external pin, then verify and decode each layer from the same bytes."""
    directory = Path(directory)
    raw = (directory / _MANIFEST).read_bytes()
    manifest = json.loads(raw)
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != "rsi-v7"
        or raw != _encode(manifest) + b"\n"
    ):
        raise ValueError("Invalid knowledge manifest")
    root = manifest.pop("root", None)
    if root != expected_root or digest(manifest) != expected_root:
        raise ValueError("Knowledge manifest root mismatch")

    def verified(name):
        data = (directory / name).read_bytes()
        if _sha(data) != manifest["files"][name]:
            raise ValueError(f"File hash mismatch for {name}")
        if name.endswith(".jsonl"):
            rows = [json.loads(line) for line in data.splitlines()]
        else:
            rows = json.loads(data)
            if name == _LINEAGE:
                rows = [rows]
        if (
            not isinstance(rows, list)
            or [digest(row) for row in rows] != manifest["records"][name]
        ):
            raise ValueError(f"Record hash mismatch for {name}")
        return rows

    layers = []
    for name, cls in _LAYERS.items():
        store = cls()
        for row in verified(name):
            store.add(row)
        store._frozen = True
        layers.append(store)
    (lineage,) = verified(_LINEAGE)
    if not isinstance(lineage, dict):
        raise ValueError("Lineage must be a JSON object")
    return (*layers, lineage)
