"""Simulation CLI. A consumed seal is never resumed."""

import argparse
import json
import re
from .baseline import LOG, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["run-study", "audit", "cold-check", "replay"]
    )
    parser.add_argument("--run-id", default="v71-20261227-2353")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--stage", choices=["all", "dev", "evolve", "seal"], default="all"
    )
    parser.add_argument("--pin")
    parser.add_argument("--query")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id) or args.workers < 1:
        parser.error("invalid run or worker count")
    path = LOG / args.run_id
    if args.command == "cold-check":
        from .branch import cold

        if args.pin and args.query:
            if not re.fullmatch("[a-f0-9]{64}", args.pin):
                parser.error("invalid pin")
            out = cold(path, args.pin, json.loads(args.query))
        else:
            demo = read(path / "cold.json")
            out = [cold(path, r["pin"], demo["query"]) for r in demo["readers"]]
            if [v["record"] for v in out] != [v["record"] for v in demo["readers"]]:
                raise ValueError("cold mismatch")
        print(json.dumps(out))
    elif args.command == "run-study":
        from .study import run

        run(path, args.stage, args.workers)
    elif args.command == "audit":
        from .study import audit

        print(json.dumps(audit(path), indent=2))
    else:
        from .replay import render
        from .baseline import sha

        if (path / "replay.json").exists():
            record = read(path / "replay.json")
            if (
                sha(path / "replay.mp4") != record["sha256"]
                or sha(path / "replay-preview.png") != record["preview_sha256"]
            ):
                raise ValueError("video hash")
        else:
            record = render(path)
        print(path / record["file"], record["duration_s"])


if __name__ == "__main__":
    main()
