"""Continuous autonomous skill evolution and one-shot adjudication."""

import argparse
import json
from pathlib import Path

from .freeze import create_freeze_manifest, verify_freeze_manifest
from .scheduler import ContinuousRunner
from .snapshot import package_v14_k1_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("package-k1")
    pack.add_argument("--v14-exp-a-dir", required=True, type=Path)
    pack.add_argument("--out-dir", required=True, type=Path)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--snapshot-dir", required=True, type=Path)
    freeze.add_argument(
        "--tasks", required=True, help="Comma-separated public task whitelist"
    )
    freeze.add_argument("--out-manifest", required=True, type=Path)
    for name in ("verify", "run-curriculum", "run-sealed"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--freeze-manifest", required=True, type=Path)
        if name != "verify":
            cmd.add_argument("--work-dir", required=True, type=Path)
            cmd.add_argument(
                "--runner-mode", choices=("remote", "local"), default="remote"
            )
        if name == "run-curriculum":
            cmd.add_argument("--brain-mode", choices=("real", "mock"), default="real")
    args = parser.parse_args(argv)
    try:
        if args.command == "package-k1":
            data = package_v14_k1_snapshot(args.v14_exp_a_dir, args.out_dir)
            print("SNAPSHOT_SHA256", data["snapshot_sha256"])
        elif args.command == "freeze":
            data = create_freeze_manifest(
                args.snapshot_dir, args.tasks, args.out_manifest
            )
            print("FREEZE_SHA256", data["freeze_sha256"])
        elif args.command == "verify":
            ok, diffs, sha = verify_freeze_manifest(args.freeze_manifest)
            print("FREEZE_SHA256", sha)
            if not ok:
                parser.error(str(diffs))
        else:
            engine = ContinuousRunner(
                args.freeze_manifest,
                args.work_dir,
                brain_mode=getattr(args, "brain_mode", "real"),
                runner_mode=args.runner_mode,
            )
            result = (
                engine.run_sealed()
                if args.command == "run-sealed"
                else engine.run_curriculum()
            )
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in result.items()
                        if k.startswith("used_")
                        or k
                        in (
                            "phase",
                            "active_snapshot_sha256",
                            "synthetic",
                            "deployable",
                            "reason",
                        )
                    }
                )
            )
            if result["phase"] in ("halted_infra_failure", "sealed_incomplete"):
                return 1
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
