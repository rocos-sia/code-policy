"""Pin the entire paired protocol and its only permitted meta-evidence."""

from pathlib import Path
import json
import difflib

from ..v14_1_continuous_rsi import freeze as prior
from ..v14_autonomous_acquisition.registry import ROOT, canonical, digest, write_json
from .brain import MODEL_CONFIG
from .meta_archive import ARCHIVE, archive_digest, export_archive
from ..v15_meta_rsi import freeze as v15
from .snapshot import K7, require_k7

ENGINE = Path(__file__).resolve().parent
U0 = ENGINE / "improver_u0.py"
META_VAL_TASKS = ["LID-PROP-01", "W-U01"]
BLIND_TASKS = [
    "WIND-SHIELD-01",
    "DRAWER-DISPATCH-01",
    "PANCAKE-FLIP-01",
    "TRACK-CLEAR-01",
]
BLIND_BUDGET = dict(
    v15.DEFAULT_BUDGET,
    max_sim_episodes_per_task=48,
    max_total_sim_episodes=240,
)
META_VAL_BUDGET = dict(
    BLIND_BUDGET,
    sealed_seeds=[],
    max_candidates_per_task=3,
    max_total_candidates=6,
    max_sim_episodes_per_task=36,
    max_total_sim_episodes=80,
    max_tokens_per_task=36_000_000,
    max_total_tokens=72_000_000,
)
MAX_META_ROUNDS = MAX_OFFLINE_TRIES = 2


def _inputs(snapshot, archive):
    require_k7(snapshot)
    frozen = prior._inputs(snapshot, BLIND_TASKS, prior.DEFAULT_BUDGET)
    if frozen["model"] != MODEL_CONFIG or MODEL_CONFIG != {
        "model": "gpt-6.3-astra",
        "model_reasoning_effort": "high",
    }:
        raise ValueError("Unexpected model")
    frozen.update(
        budget=BLIND_BUDGET,
        meta_val_budget=META_VAL_BUDGET,
        meta_val_tasks=META_VAL_TASKS,
        max_meta_rounds=MAX_META_ROUNDS,
        max_offline_tries=MAX_OFFLINE_TRIES,
        u0_sha256=digest(U0.read_bytes()),
        archive_sha256=archive_digest(archive),
    )
    for directory in (v15.ENGINE, ENGINE):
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
            tofile="improver_u1_star.py",
        )
    ).encode()


def beats_u0_on_meta_val(u1_meta, u0_meta):
    a, b = u1_meta, u0_meta
    if a["legacy_failures"] != 0:
        return False
    for field in ("promotions", "val_full"):
        if a[field] != b[field]:
            return a[field] > b[field]
    return a["val_mean"] >= b["val_mean"] + 5.0 or (
        a["promotions"] >= 1 and a["episodes"] * 100 <= b["episodes"] * 85
    )


def verify_u1_star_manifest(path, freeze_sha256):
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    sha = data.pop("manifest_sha256")
    comparison = data["meta_val_comparison"]
    rounds = comparison["rounds"]
    if (
        digest(canonical(data)) != sha
        or data["freeze_sha256"] != freeze_sha256
        or data["u0_sha256"] != digest(U0.read_bytes())
        or not 1 <= len(rounds) <= MAX_META_ROUNDS
        or path.with_name("meta_val_comparison.json").read_bytes()
        != canonical(comparison) + b"\n"
    ):
        raise ValueError("Invalid selection lock")
    winner = None
    for i, row in enumerate(rounds, 1):
        if (
            winner
            or row["round"] != i
            or not 1 <= row["offline_tries"] <= MAX_OFFLINE_TRIES
            or row["gate_passed"] is not (row["meta"] is not None)
        ):
            raise ValueError("Invalid selection order")
        if row["meta"] and beats_u0_on_meta_val(row["meta"], comparison["u0_meta"]):
            winner = i
    if (
        data["meta_promoted"] is not bool(winner)
        or data["winning_round"] != winner
        or not winner
        and len(rounds) != MAX_META_ROUNDS
    ):
        raise ValueError("Selection gate mismatch")
    if winner:
        source = path.with_name("improver_u1_star.py").read_bytes()
        diff = path.with_name("u0_to_u1_star.diff").read_bytes()
        if (
            not rounds[-1]["gate_passed"]
            or not digest(source) == data["u1_sha256"] == rounds[-1]["u1_sha256"]
            or diff != unified_diff(source)
            or digest(diff) != data["diff_sha256"]
            or digest(path.with_name("meta_rationale.md").read_bytes())
            != data["rationale_sha256"]
        ):
            raise ValueError("Invalid U1* artifacts")
    data["manifest_sha256"] = sha
    if canonical(data) + b"\n" != raw:
        raise ValueError("Selection serialization changed")
    return data
