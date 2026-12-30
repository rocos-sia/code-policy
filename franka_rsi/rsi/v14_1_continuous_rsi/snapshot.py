"""Immutable libraries. The only external module references are audited atomic seeds."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile

from ..v14_autonomous_acquisition.audit import AuditChain
from ..v14_autonomous_acquisition.registry import (
    SEEDS,
    canonical,
    digest,
    load_registry,
    module_file,
    write_json,
)

_MANIFEST = "snapshot_manifest.json"
_STAGES = {"experimental_candidate", "val_promoted", "deployable"}


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular {path.name}")
    raw = path.read_bytes()
    data = json.loads(raw)
    if raw != canonical(data) + b"\n":
        raise ValueError(f"Noncanonical {path.name}")
    return data


def _promoted_path(sid):
    if not re.fullmatch(r"V14-[0-9a-f]{16}", sid):
        raise ValueError("Unregistered skill ID")
    return f"promoted/{sid}.py"


def _inspect(root, registry_name="registry.json"):
    # load_registry checks the seed allowlist, classes, uniqueness and digest format.
    # Further constrain acquired paths before reading any module bytes.
    path = root / registry_name
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular registry")
    files = {registry_name: digest(path.read_bytes())}
    rows = load_registry(root / registry_name)["skills"]
    if files[registry_name] != digest(path.read_bytes()):
        raise ValueError("Registry changed during verification")
    seeds, isolated = {}, {}
    for entry in rows:
        sid = entry["skill_id"]
        if entry.get("quarantined") or not entry.get("enabled", True):
            raise ValueError("Inactive entry in snapshot")
        if entry["origin"] == "k0_seed":
            path = module_file(entry)
            seeds[sid] = entry["module_sha256"]
        else:
            name = _promoted_path(sid)
            if entry["module_path"] != name or (root / "promoted").is_symlink():
                raise ValueError("Expected a snapshot-local promoted module")
            path = root / name
            files[name] = isolated[sid] = entry["module_sha256"]
            if registry_name == "registry.json" and (
                entry["stage"] not in _STAGES
                or type(entry["revision"]) is not int
                or entry["revision"] < 1
                or not entry["task_id"]
                or not entry["experience_card"]
            ):
                raise ValueError("Invalid acquired skill metadata")
        if (
            path.is_symlink()
            or not path.is_file()
            or digest(path.read_bytes()) != entry["module_sha256"]
        ):
            raise ValueError(f"Module SHA-256 mismatch for {sid}")
    return rows, files, {"atomic_seeds": seeds, "isolated_modules": isolated}


def _inventory(root):
    _, files, dependencies = _inspect(root)
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError("Snapshot contains a symbolic link")
        if name in {"archive", "promoted"} and path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Non-regular snapshot file")
        if re.fullmatch(r"archive/[0-9a-f]{64}\.py", name):
            if digest(path.read_bytes()) != path.stem:
                raise ValueError("Archived module SHA-256 mismatch")
            files[name] = path.stem
        elif name not in files and name != _MANIFEST:
            raise ValueError(f"Unexpected snapshot file {name}")
    return files, dependencies


def verify_snapshot(snapshot_dir):
    """Recompute bytes and metadata without the experiment directory or any ancestor."""
    root = Path(snapshot_dir)
    try:
        if root.is_symlink():
            raise ValueError("Symlinked snapshot")
        manifest = _read(root / _MANIFEST)
        expected = manifest.pop("snapshot_sha256")
        diffs = []
        if digest(canonical(manifest)) != expected:
            diffs.append("manifest digest")
        if (
            manifest["lineage"][-1]["snapshot_sha256"]
            != manifest["parent_snapshot_sha256"]
            or not re.fullmatch("[0-9a-f]{64}", manifest["parent_snapshot_sha256"])
            or not manifest["version_label"]
            or type(manifest["synthetic"]) is not bool
            or "changeset" not in manifest
        ):
            diffs.append("snapshot metadata")
        files, dependencies = _inventory(root)
        for name in files.keys() | manifest["files"].keys():
            if files.get(name) != manifest["files"].get(name):
                diffs.append(name)
        if dependencies != manifest["dependency_summary"]:
            diffs.append("dependency_summary")
        actual = digest(
            canonical(dict(manifest, files=files, dependency_summary=dependencies))
        )
        return not diffs and expected == actual, sorted(diffs), actual
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        KeyError,
        AttributeError,
        IndexError,
    ) as exc:
        return False, [str(exc)], ""


def require_snapshot(snapshot_dir, pinned=None):
    ok, diffs, current = verify_snapshot(snapshot_dir)
    if not ok or (pinned is not None and pinned != current):
        raise ValueError(
            f"Snapshot integrity failure: {diffs or ['pinned digest changed']}"
        )
    manifest = _read(Path(snapshot_dir) / _MANIFEST)
    if (
        manifest.pop("snapshot_sha256") != current
        or digest(canonical(manifest)) != current
    ):
        raise ValueError("Snapshot changed during verification")
    return dict(manifest, snapshot_sha256=current)


def _publish(source, out_dir, rows, parent, changeset, version_label, additions=None):
    """Assemble privately and make the complete, verified tree visible in one rename."""
    target = Path(out_dir)
    if target.is_symlink() or target.exists():
        raise FileExistsError(target)
    target = target.resolve()
    if target.is_relative_to(source.resolve()) or any(
        (p / _MANIFEST).exists() for p in target.parents
    ):
        raise ValueError("Cannot publish inside the input or another snapshot")
    target.parent.mkdir(parents=True, exist_ok=True)
    additions = additions or {}
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".publish-") as tmp:
        root = Path(tmp) / "snapshot"
        write_json(root / "registry.json", {"skills": rows})
        names = {
            _promoted_path(e["skill_id"]) for e in rows if e["origin"] == "v14_acquired"
        }
        names.update(
            name for name in parent.get("files", {}) if name.startswith("archive/")
        )
        for name in names | additions.keys():
            data = (
                additions[name] if name in additions else (source / name).read_bytes()
            )
            path = root / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        files, dependencies = _inventory(root)
        ancestor = {k: parent[k] for k in ("version_label", "snapshot_sha256")}
        manifest = dict(
            version_label=version_label,
            parent_snapshot_sha256=parent["snapshot_sha256"],
            changeset=changeset,
            dependency_summary=dependencies,
            lineage=[*parent["lineage"], ancestor],
            files=files,
            synthetic=parent["synthetic"]
            or bool(isinstance(changeset, dict) and changeset.get("synthetic")),
        )
        manifest["snapshot_sha256"] = digest(canonical(manifest))
        write_json(root / _MANIFEST, manifest)
        require_snapshot(root, manifest["snapshot_sha256"])
        if parent.get("files"):
            require_snapshot(source, parent["snapshot_sha256"])
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        root.rename(target)
    return manifest


def package_v14_k1_snapshot(v14_exp_a_dir, out_dir):
    """Verify V14's report, promotion and registry against the original audit head."""
    root = Path(v14_exp_a_dir)
    report = _read(root / "report.json")
    chain = AuditChain(root)
    head = report.pop("audit_head")
    if not head or not chain.verify(head):
        raise ValueError("V14 audit chain mismatch")
    events = [json.loads(line) for line in chain.path.read_bytes().splitlines()]
    promotions = [e for e in events if e["kind"] == "promotion"]
    if (
        events[-1]["kind"] != "report"
        or events[-1]["output_sha256"] != digest(canonical(report))
        or report["mode"] != "A"
        or report["outcome"] != "promoted"
        or report["run_id"] != chain.run_id
        or type(report["synthetic"]) is not bool
        or len(promotions) != 1
    ):
        raise ValueError("Unaudited or ineligible V14 report")
    rows, files, _ = _inspect(root, "registry_k1.json")
    promotion = promotions[0]
    if (
        [r["skill_id"] for r in rows[:-1]] != list(SEEDS)
        or any(r["origin"] != "k0_seed" for r in rows[:-1])
        or rows[-1]["origin"] != "v14_acquired"
        or promotion["output_sha256"] != files["registry_k1.json"]
        or promotion["payload"]["added"] != rows[-1]
        or {p.name for p in (root / "promoted").iterdir()}
        != {Path(rows[-1]["module_path"]).name}
    ):
        raise ValueError("Expected the audited atomic library and exactly one addition")
    entry = rows[-1]
    lineage = entry["lineage"]
    gen = report["promoted_generation"]
    candidate = report["candidates"][gen - 1]
    if (
        gen < 1
        or candidate["generation"] != gen
        or not candidate["sandbox"]["passed"]
        or candidate["module_sha256"] != entry["module_sha256"]
        or lineage["run_id"] != chain.run_id
        or lineage["candidate_gen"] != gen
        or lineage["freeze_sha256"] != report["freeze_sha256"]
    ):
        raise ValueError("V14 candidate lineage mismatch")
    entry.update(stage="experimental_candidate", revision=1, task_id=report["task_id"])
    entry.setdefault(
        "experience_card",
        "Reobserve after contact and verify the motion before advancing.",
    )
    # K0 predates snapshot manifests. Its identity is the V14 freeze digest.
    parent = dict(
        version_label="K0",
        snapshot_sha256=report["freeze_sha256"],
        lineage=[],
        synthetic=report["synthetic"],
    )
    changes = dict(
        added=entry["skill_id"],
        audit_head=head,
        run_id=chain.run_id,
        promotion_event=promotion["event_id"],
        source_registry_sha256=files["registry_k1.json"],
        source_report_sha256=events[-1]["output_sha256"],
        lineage=lineage,
    )
    return _publish(root, out_dir, rows, parent, changes, "K1")


def publish_successor_snapshot(
    parent_snapshot_dir,
    out_dir,
    *,
    updated_entry,
    module_bytes,
    changeset,
    version_label,
):
    """Publish one acquisition or refinement, with content-addressed revision history."""
    root = Path(parent_snapshot_dir)
    parent = require_snapshot(root)
    rows = load_registry(root / "registry.json")["skills"]
    new = dict(updated_entry)
    if digest(module_bytes) != new["module_sha256"]:
        raise ValueError("New module SHA-256 mismatch")
    sid = new["skill_id"]
    name = _promoted_path(sid)
    selected = new.pop("replaces_skill_id", sid)
    additions = {name: module_bytes}
    new.update(
        module_path=name,
        origin="v14_acquired",
        class_name="Policy",
        stage="val_promoted",
    )
    for i, old in enumerate(rows):
        if old["skill_id"] != selected:
            continue
        if sid != selected and old["origin"] != "k0_seed":
            raise ValueError("Cannot change an acquired skill identifier")
        prior = old["module_sha256"]
        additions[f"archive/{prior}.py"] = module_file(old).read_bytes()
        patterns = list(old["prompt_patterns"])
        patterns.extend(p for p in new.get("prompt_patterns", []) if p not in patterns)
        new.update(
            parent_module_sha256=prior,
            revision=old.get("revision", 1) + 1,
            prompt_patterns=patterns,
        )
        rows[i] = {**old, **new}
        break
    else:
        if selected != sid:
            raise ValueError("Missing refinement target")
        new.update(revision=1)
        rows.append(new)
    return _publish(root, out_dir, rows, parent, changeset, version_label, additions)


def publish_deployment_snapshot(
    parent_snapshot_dir, out_dir, *, skill_ids, version_label, changeset
):
    """Record sealed adjudication without changing policy bytes or revisions."""
    root = Path(parent_snapshot_dir)
    parent = require_snapshot(root)
    rows = load_registry(root / "registry.json")["skills"]
    remaining = set(skill_ids)
    if not remaining:
        raise ValueError("No deployment decisions")
    for entry in rows:
        if entry["skill_id"] in remaining:
            if entry.get("stage") != "val_promoted":
                raise ValueError("Only validated skills can become deployable")
            entry["stage"] = "deployable"
            remaining.remove(entry["skill_id"])
    if remaining:
        raise ValueError("Unknown deployment target")
    return _publish(root, out_dir, rows, parent, changeset, version_label)
