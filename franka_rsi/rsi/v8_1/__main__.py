"""Offline entry points. Only run-study can open the blind sample."""

import argparse
import json
import re
from . import study


def main():
    parser = argparse.ArgumentParser()
    cmds = parser.add_subparsers(dest="command", required=True)
    for name in ("run-study", "audit", "cold-check", "replay", "package"):
        sub = cmds.add_parser(name)
        sub.add_argument("--run-id", required=True)
        if name == "run-study":
            sub.add_argument("--workers", type=int, default=16)
            sub.add_argument("--dev-only", action="store_true")
        if name == "cold-check":
            sub.add_argument("--skill", choices=("B", "C"), default="B")
    a = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", a.run_id):
        parser.error("invalid run ID")
    root = study.LOG / a.run_id
    if a.command == "run-study":
        study.run(root, a.workers, a.dev_only)
        return
    if a.command == "cold-check":
        result = study.cold(root, a.skill)
    elif a.command == "audit":
        result = study.audit(root)
    elif a.command == "package":
        from . import pack

        pack.package(root)
        return
    else:
        from . import replay

        result = (
            replay.verify(root)
            if (root / "replay.json").exists()
            else replay.render(root)
        )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
