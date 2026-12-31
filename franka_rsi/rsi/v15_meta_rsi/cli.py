"""Freeze, evolve and compare two developers."""

import argparse
from pathlib import Path
import json

from .freeze import K4, create_freeze_manifest, require_freeze
from .meta_evolver import evolve_u1
from .paired import PairedMetaExperiment
from .snapshot import HISTORY, package_k4


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pack = sub.add_parser("package-k4")
    pack.add_argument("--source", type=Path, default=HISTORY / "snapshots/K4")
    pack.add_argument("--out-dir", type=Path, default=K4)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--snapshot-dir", type=Path, default=K4)
    freeze.add_argument("--out-manifest", type=Path, required=True)
    for name in ("verify-freeze", "evolve-u1", "run-paired", "run-sealed", "report"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--freeze-manifest", type=Path, required=True)
        if name == "evolve-u1":
            cmd.add_argument("--out-dir", type=Path, required=True)
        if name in ("run-paired", "run-sealed", "report"):
            cmd.add_argument("--u1-manifest", type=Path, required=True)
            cmd.add_argument("--work-dir", type=Path, required=True)
            cmd.add_argument(
                "--offline",
                action="store_true",
                help="Mock policy writer and local synthetic runner",
            )
    a = parser.parse_args(argv)
    try:
        if a.command == "package-k4":
            print("SNAPSHOT_SHA256", package_k4(a.source, a.out_dir)["snapshot_sha256"])
        elif a.command == "freeze":
            print(
                "FREEZE_SHA256",
                create_freeze_manifest(
                    a.out_manifest, start_snapshot_dir=a.snapshot_dir
                )["freeze_sha256"],
            )
        elif a.command == "verify-freeze":
            print("FREEZE_SHA256", require_freeze(a.freeze_manifest)["freeze_sha256"])
        elif a.command == "evolve-u1":
            print("U1_SHA256", evolve_u1(a.freeze_manifest, a.out_dir)["u1_sha256"])
        else:
            modes = dict(brain_mode="mock", runner_mode="local") if a.offline else {}
            pair = PairedMetaExperiment(
                a.freeze_manifest, a.u1_manifest, a.work_dir, **modes
            )
            data = getattr(pair, a.command.replace("-", "_"))()
            print(json.dumps(data["R"], indent=2))
            return int(data["R"] is None)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0
