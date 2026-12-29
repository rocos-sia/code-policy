"""Local evidence pack, reproducible without a network connection."""

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from . import ROOT, BACKEND
from .recount import recount
from .negative_controls import test

SOURCE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(root):
    for name in ("recount.py", "negative_controls.py"):
        shutil.copyfile(SOURCE / name, root / name)
    overlay = root / "v10-overlay.zip"
    with zipfile.ZipFile(overlay, "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in (
            "franka_rsi/rsi/v10_ruabench/*.py",
            "scripts/ruabench_5080/*.sh",
            "scripts/ruabench_5080/*.py",
            "skill_library/v10/*.json",
            "tests/test_v10_*.py",
            "docs/RSI_V10_*.md",
            "docs/RUABENCH_5080_RUNBOOK.md",
        ):
            for path in sorted(ROOT.glob(pattern)):
                z.write(path, path.relative_to(ROOT))
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS", "portable.zip")
    )
    hashes = root / "SHA256SUMS"
    hashes.write_text("".join(f"{digest(p)}  {p.relative_to(root)}\n" for p in files))
    with zipfile.ZipFile(root / "portable.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in [*files, hashes]:
            z.write(p, p.relative_to(root))


def audit(root):
    recount(root)
    test(root)
    protocol = json.loads((root / "protocol_check.json").read_text())
    if len(protocol["configs"]) != 42 or not protocol["moved_after_plan"]:
        raise ValueError("protocol")
    manifest = json.loads((root / "manifest.json").read_text())
    for name, h in manifest["library"].items():
        if digest(ROOT / name) != h:
            raise ValueError("library drift")
    with zipfile.ZipFile(root / "portable.zip") as z:
        if z.read("SHA256SUMS") != (root / "SHA256SUMS").read_bytes():
            raise ValueError("archive index")
        for line in (root / "SHA256SUMS").read_text().splitlines():
            sha, path = line.split("  ", 1)
            if (
                digest(root / path) != sha
                or hashlib.sha256(z.read(path)).hexdigest() != sha
            ):
                raise ValueError(path)
    print(BACKEND, "portable.zip and library verified")


def finish(root):
    from .replay import chart, demo, replay

    recount(root, write=True)
    chart(root)
    demo(root)
    replay(root)
    subprocess.run(
        [sys.executable, "-m", __package__, "check-protocol", "--output", str(root)],
        check=True,
    )
    pack(root)
    audit(root)


def resimulate(root):
    """Replay controllers from seed and compare every recorded numeric tensor."""
    from .mujoco_four_mode import episode, dump
    from .recount import load
    import numpy as np

    total = 0
    for n, r in enumerate(load(root), 1):
        row, trace = episode(r["task"], r["layout"], r["method"], r["mode"])
        if dump(row) != dump(
            {k: v for k, v in r.items() if k not in ("trace", "sha256")}
        ):
            raise ValueError(r["trace"])
        with np.load(root / r["trace"], allow_pickle=False) as saved:
            for key, v in trace.items():
                if not np.array_equal(v, saved[key]):
                    raise ValueError((r["trace"], key))
        total += r["steps"]
        if n % 192 == 0:
            print(BACKEND, n, total, flush=True)
    print(BACKEND, n, total, "all episode fields and numeric trajectories reproduced")
