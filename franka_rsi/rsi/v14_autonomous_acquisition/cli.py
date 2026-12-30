"""Host commands. The policy server has its own independent entry point."""

import argparse
from pathlib import Path

from .acquirer import run_acquisition, run_experiment_b
from .evaluator import run_cold_start_eval
from .freeze import create_freeze_manifest, verify_freeze_manifest
from .registry import build_k0_registry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="Build K0 and pin the developer")
    freeze.add_argument("--k0-dir", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--freeze-manifest", type=Path, required=True)
    for command in ("experiment-b", "acquire", "cold-start"):
        p = commands.add_parser(command)
        p.add_argument("--work-dir", required=True, type=Path)
        p.add_argument("--runner-mode", choices=("local", "remote"), default="remote")
        if command != "cold-start":
            p.add_argument("--brain-mode", choices=("real", "mock"), default="real")
        else:
            p.add_argument("--k0-dir", required=True, type=Path)
            p.add_argument("--k1-dir", required=True, type=Path)
            p.add_argument("--exp-c-dir", type=Path)
            p.add_argument("--include-gen1", action="store_true")
        if command != "experiment-b":
            p.add_argument("--task-id", required=True)
            p.add_argument("--freeze-manifest", type=Path, required=True)
        if command == "acquire":
            p.add_argument("--mode", choices=("A", "C"), required=True)

    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "freeze":
        k0 = args["k0_dir"]
        if k0.exists() and any(k0.iterdir()):
            parser.error("Use an empty directory to preserve existing freezes")
        build_k0_registry(k0)
        print(create_freeze_manifest(k0, k0 / "freeze_manifest.json")["freeze_sha256"])
        return 0
    if command == "verify":
        ok, diffs, sha = verify_freeze_manifest(args["freeze_manifest"])
        print(sha, *diffs)
        return int(not ok)
    result = {
        "experiment-b": run_experiment_b,
        "acquire": run_acquisition,
        "cold-start": run_cold_start_eval,
    }[command](**args)
    print(result["outcome"], args["work_dir"] / "report.md")
    return int(result["outcome"] not in {"passed", "promoted", "existing_transfer"})


if __name__ == "__main__":
    raise SystemExit(main())
