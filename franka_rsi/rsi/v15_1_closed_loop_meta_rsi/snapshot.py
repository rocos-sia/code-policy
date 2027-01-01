"""Read-only entry point for the official K7 starting library."""

from pathlib import Path

from ..v14_autonomous_acquisition.registry import ROOT, load_registry
from ..v14_1_continuous_rsi.snapshot import require_snapshot
from ..v15_meta_rsi.snapshot import EXCLUDED

K7 = ROOT / "skill_library/v15_k7_snapshot"
K7_SHA = "42c3d84af08fa96ed05005c2659b4d22998828a78b16d8887c35c91bd1b7b804"


def require_k7(directory=K7):
    root = Path(directory)
    manifest = require_snapshot(root, K7_SHA)
    if (
        manifest["version_label"] != "K7"
        or manifest["synthetic"] is not False
        or len(load_registry(root / "registry.json")["skills"]) != 12
        or any(
            EXCLUDED.encode() in p.read_bytes().upper()
            for p in root.rglob("*")
            if p.is_file()
        )
    ):
        raise ValueError("Invalid K7 snapshot")
    return manifest
