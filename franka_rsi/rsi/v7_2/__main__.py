"""Run from the repository root. Recount and replay never reopen the benchmark."""

import argparse
import datetime
import json
import re
import subprocess
import sys
from .protocol import LOG, LIB, SEEDS, CHAINS
from ..v7_1.baseline import read, write, sha


def audit(path):
    from .study import verify

    verify(path, audit_only=True)
    evidence = json.loads(
        subprocess.check_output(
            [sys.executable, "-I", str(path / "recount.py")], text=True
        )
    )
    if (path / "independent.json").exists() and read(
        path / "independent.json"
    ) != evidence:
        raise ValueError("recount mismatch")
    return evidence


def video(path):
    if (path / "replay.json").exists():
        r = read(path / "replay.json")
        if any(
            sha(path / r[k]) != r[v]
            for k, v in [
                ("file", "sha256"),
                ("preview", "preview_sha256"),
                ("input", "input_sha256"),
            ]
        ):
            raise ValueError("media integrity")
        return r
    from .replay import render

    return render(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["run-study", "audit", "cold-check", "replay"]:
        sub = commands.add_parser(name)
        sub.add_argument("--run-id", required=name != "run-study")
        if name == "run-study":
            sub.add_argument("--workers", type=int, default=10)
            mode = sub.add_mutually_exclusive_group()
            mode.add_argument(
                "--dev-only",
                action="store_true",
                help="run through promotion, regression and cold rollback; never unseal",
            )
            mode.add_argument(
                "--from-freeze",
                action="store_true",
                help="consume one previously prepared freeze exactly once",
            )
        if name == "cold-check":
            sub.add_argument("--arm", choices=["U0"] + CHAINS, default="chain-1")
    args = parser.parse_args()
    name = args.run_id or datetime.datetime.now().strftime("v72-%Y%m%d-%H%M%S")
    if not re.fullmatch(r"v72-[A-Za-z0-9_-]+", name):
        parser.error("use v72- followed by letters, digits, underscores or dashes")
    path = LOG / name
    if args.command == "cold-check":
        from .storage import cold

        result = cold(path, args.arm)
    elif args.command == "audit":
        result = audit(path)
    elif args.command == "replay":
        result = video(path)
    else:
        from . import study

        if not args.dev_only and any(
            (root / f"opened-{SEEDS['sealed']}.json").exists() for root in (LOG, LIB)
        ):
            parser.error(
                "Sealed split consumed globally. Use audit or run-study --dev-only."
            )
        if not args.from_freeze:
            study.prepare(path, args.workers)
        if args.dev_only:
            print("Frozen", path)
            return
        study.finish(path, args.workers)
        from .chart import plot

        plot(path)
        result = audit(path)
        write(path / "independent.json", result)
        video(path)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
