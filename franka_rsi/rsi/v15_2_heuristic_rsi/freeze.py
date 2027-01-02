"""Pin the entire paired protocol and its only permitted meta-evidence."""

import difflib
import json
from pathlib import Path

from ..v14_1_continuous_rsi import freeze as prior
from ..v14_autonomous_acquisition.registry import ROOT, canonical, digest, write_json
from ..v15_1_closed_loop_meta_rsi import freeze as v15_1
from ..v15_1_closed_loop_meta_rsi.snapshot import K7, K7_SHA, require_k7
from ..v15_meta_rsi import freeze as v15
from .brain import MODEL_CONFIG, WORKFLOW_BACKEND
from .meta_archive import ARCHIVE, archive_digest, export_archive

ENGINE = Path(__file__).resolve().parent
U0 = ENGINE / "heuristic_u0.py"
BLIND_TASKS = [
    "W-U02",
    "W-U14",
    "F-DEV-01",
    "TRACK-CLEAR-01",
]
BLIND_BUDGET = dict(
    v15.DEFAULT_BUDGET,
    max_sim_episodes_per_task=48,
    max_total_sim_episodes=240,
)
MAX_META_CANDIDATES = 3


def _inputs(snapshot, archive):
    require_k7(snapshot)
    frozen = prior._inputs(snapshot, BLIND_TASKS, prior.DEFAULT_BUDGET)
    if frozen["model"] != MODEL_CONFIG or MODEL_CONFIG != {
        "model": "gpt-6.3-astra",
        "model_reasoning_effort": "high",
    }:
        raise ValueError("Unexpected model")
    frozen.update(
        workflow_backend=WORKFLOW_BACKEND,
        budget=BLIND_BUDGET,
        max_meta_candidates=MAX_META_CANDIDATES,
        max_novelty_retries=1,
        service_tier="standard",
        k7_sha256=K7_SHA,
        u0_sha256=digest(U0.read_bytes()),
        archive_sha256=archive_digest(archive),
    )
    for directory in (v15.ENGINE, v15_1.ENGINE, ENGINE):
        for file in directory.glob("*.py"):
            frozen["files"][file.relative_to(ROOT).as_posix()] = digest(
                file.read_bytes()
            )
    return frozen


def create_freeze_manifest(out_path, *, start_snapshot_dir=K7):
    out = Path(out_path)
    archive = out.with_name(ARCHIVE)
    if (
        out.exists()
        or out.is_symlink()
        or archive.exists()
        or archive.is_symlink()
        or archive == out
        or out.resolve().is_relative_to(Path(start_snapshot_dir).resolve())
    ):
        raise ValueError("Use a new freeze directory outside K7")
    export_archive(out.parent)
    data = _inputs(start_snapshot_dir, archive)
    data["freeze_sha256"] = digest(canonical(data))
    write_json(out, data)
    return json.loads(canonical(data))


def verify_freeze_manifest(path):
    try:
        path = Path(path)
        raw = path.read_bytes()
        saved = json.loads(raw)
        current = _inputs(saved["start_snapshot_dir"], path.with_name(ARCHIVE))
        sha = digest(canonical(current))
        current["freeze_sha256"] = sha
        diffs = sorted(
            k for k in saved.keys() | current.keys() if saved.get(k) != current.get(k)
        )
        if raw != canonical(current) + b"\n" and not diffs:
            diffs.append("serialization")
        return not diffs, diffs, sha
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OSError,
        RuntimeError,
    ) as exc:
        return False, [str(exc)], ""


def require_freeze(path, pinned=None):
    raw = Path(path).read_bytes()
    ok, errors, sha = verify_freeze_manifest(path)
    if not ok or pinned and sha != pinned or raw != Path(path).read_bytes():
        raise ValueError(f"Freeze integrity failure {errors}")
    return json.loads(raw)


def unified_diff(source):
    return "".join(
        difflib.unified_diff(
            U0.read_text().splitlines(True),
            source.decode().splitlines(True),
            fromfile=U0.name,
            tofile="heuristic_h1.py",
        )
    ).encode()


def verify_h1_manifest(path, freeze_sha256):
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != set(
        "manifest_sha256 freeze_sha256 synthetic attempt gate_passed h1_sha256 u0_sha256 diff_sha256 rationale_sha256 archive_sha256".split()
    ):
        raise ValueError("Invalid H1 fields")
    for p in (
        path,
        path.with_name("heuristic_h1.py"),
        path.with_name("meta_rationale.md"),
        path.with_name("u0_to_h1.diff"),
    ):
        if p.is_symlink() or p.stat().st_mode & 0o222:
            raise ValueError("Writable or redirected H1 artifacts")
    sha = data.pop("manifest_sha256")
    source = path.with_name("heuristic_h1.py").read_bytes()
    diff = path.with_name("u0_to_h1.diff").read_bytes()
    if (
        digest(canonical(data)) != sha
        or data["freeze_sha256"] != freeze_sha256
        or data["h1_sha256"] != digest(source)
        or data["u0_sha256"] != digest(U0.read_bytes())
        or diff != unified_diff(source)
        or digest(diff) != data["diff_sha256"]
        or digest(path.with_name("meta_rationale.md").read_bytes())
        != data["rationale_sha256"]
        or data["gate_passed"] is not True
        or type(data["attempt"]) is not int
        or not 1 <= data["attempt"] <= MAX_META_CANDIDATES
        or type(data["synthetic"]) is not bool
    ):
        raise ValueError("Invalid H1 lock")
    data["manifest_sha256"] = sha
    if canonical(data) + b"\n" != raw:
        raise ValueError("H1 serialization changed")
    return data
