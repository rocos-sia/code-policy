"""Repackage K4 in place in the lineage, without claiming a new generation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copytree

from ..v14_autonomous_acquisition.registry import ROOT, canonical, digest, write_json
from ..v14_1_continuous_rsi.snapshot import require_snapshot, _read

HISTORY = ROOT / "logs/rsi-v14.1/curriculum_run"
K4 = ROOT / "skill_library/v15_k4_snapshot"
SOURCE_SHA = "4f492c2d20c05e07c3591e1113913e55cebd4701c54d4117d9907ccb9286579c"
EXCLUDED = "TRACK-PACK-01"


K4_SHA = "612914702c139b2dacc50e3585766bf0406df09c897756ff01cb906af5bc5765"


def require_k4(directory):
    return require_snapshot(directory, K4_SHA)


def package_k4(source=HISTORY / "snapshots/K4", out_dir=K4):
    target = Path(out_dir)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if target.resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("Publish outside the source snapshot")
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = require_snapshot(source, SOURCE_SHA)
    with TemporaryDirectory(dir=target.parent) as tmp:
        root = copytree(source, Path(tmp) / "K4", symlinks=True)
        require_snapshot(root, SOURCE_SHA)
        registry = _read(root / "registry.json")
        for row in registry["skills"]:
            if row["origin"] == "v14_acquired":
                row["stage"] = "experimental_candidate"
        manifest.pop("snapshot_sha256")
        manifest["source_snapshot_sha256"] = SOURCE_SHA
        manifest["files"]["registry.json"] = digest(canonical(registry) + b"\n")
        manifest["snapshot_sha256"] = digest(canonical(manifest))
        write_json(root / "registry.json", registry)
        write_json(root / "snapshot_manifest.json", manifest)
        require_k4(root)
        root.rename(target)
    return manifest
