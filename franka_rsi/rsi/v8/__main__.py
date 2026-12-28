"""Franka RSI V8 study, independent accounting, cold read and rendering."""

import argparse
import json
import re
from . import study


def main():
    cli = argparse.ArgumentParser(prog="python -m franka_rsi.rsi.v8")
    cli.add_argument("command", choices=("run-study", "audit", "cold-check", "replay"))
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--route", default="residual_bc", choices=study.evolve.ROUTES[1:])
    cli.add_argument("--dev-only", action="store_true")
    cli.add_argument(
        "--defer-package",
        action="store_true",
        help="package later with the report and full test logs",
    )
    a = cli.parse_args()
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,64}", a.run_id)
        or not 1 <= a.workers <= 32
    ):
        cli.error("invalid study identifier or worker count")
    root = study.LOG / a.run_id
    if a.command == "run-study":
        study.run(root, a.workers, a.dev_only)
        if a.dev_only:
            return
        result = study.read(root / "audit.json")
        from . import replay

        replay.render(root)
        from .pack import package

        if not a.defer_package:
            package(root)
    elif a.command == "audit":
        result = study.audit(root)
    elif a.command == "cold-check":
        result = study.cold(root, a.route)
    else:
        from . import replay

        if (root / "replay.json").exists():
            result = study.read(root / "replay.json")
            for name, key in (
                ("replay.mp4", "sha256"),
                ("replay-preview.png", "preview_sha256"),
            ):
                if study.sha(root / name) != result[key]:
                    raise ValueError("changed media")
        else:
            result = replay.render(root)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
