"""Freeze, evolve and compare two developers."""

import argparse
import json
from pathlib import Path

from .freeze import K7, create_freeze_manifest, require_freeze
from .meta_evolver import evolve_h1
from .paired import PairedHeuristicExperiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--snapshot-dir", type=Path, default=K7)
    freeze.add_argument("--out-manifest", type=Path, required=True)
    for name in (
        "verify-freeze",
        "evolve-h1",
        "run-paired",
        "run-sealed",
        "report",
    ):
        cmd = sub.add_parser(name)
        cmd.add_argument("--freeze-manifest", type=Path, required=True)
        if name == "evolve-h1":
            cmd.add_argument("--out-dir", type=Path, required=True)
        if name in ("run-paired", "run-sealed", "report"):
            cmd.add_argument("--h1-manifest", type=Path, required=True)
            cmd.add_argument("--work-dir", type=Path, required=True)
            cmd.add_argument(
                "--offline",
                action="store_true",
                help="Mock policy writer and local synthetic runner",
            )
    a = parser.parse_args(argv)
    try:
        if a.command == "freeze":
            print(
                "FREEZE_SHA256",
                create_freeze_manifest(
                    a.out_manifest, start_snapshot_dir=a.snapshot_dir
                )["freeze_sha256"],
            )
        elif a.command == "verify-freeze":
            print("FREEZE_SHA256", require_freeze(a.freeze_manifest)["freeze_sha256"])
        elif a.command == "evolve-h1":
            record = evolve_h1(a.freeze_manifest, a.out_dir)
            print("H1_SHA256", record["h1_sha256"])
        else:
            modes = dict(brain_mode="mock", runner_mode="local") if a.offline else {}
            pair = PairedHeuristicExperiment(
                a.freeze_manifest, a.h1_manifest, a.work_dir, **modes
            )
            data = getattr(pair, a.command.replace("-", "_"))()
            print(json.dumps(data["R"], indent=2))
            return int(data["R"] is None)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0
