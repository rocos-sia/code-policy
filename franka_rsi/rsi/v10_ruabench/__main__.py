"""RSI V10 CLI. No simulation dependencies are loaded by serve."""

import argparse
from pathlib import Path
from . import ROOT
from .http_server import BACKENDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--port", type=int, default=8780)
    p.add_argument("--brain", choices=BACKENDS, default=BACKENDS[0])
    for cmd in ("check-protocol", "run-mujoco-bench", "replay", "audit"):
        p = sub.add_parser(cmd)
        p.add_argument("--output", type=Path, default=ROOT / "logs/rsi-v10/local")
        if cmd == "audit":
            p.add_argument("--resimulate", action="store_true")
        if cmd == "check-protocol":
            p.set_defaults(output=ROOT / "logs/rsi-v10/protocol")
            p.add_argument("--require-tcp", action="store_true")
    args = parser.parse_args()
    if args.command == "serve":
        from .http_server import serve

        serve(args.port, args.brain)
    elif args.command == "check-protocol":
        from .protocol import check

        result = check(args.output, args.require_tcp)
        print(
            {
                k: result[k]
                for k in (
                    "transport",
                    "model_ms",
                    "roundtrip_ms",
                    "missed_50ms",
                    "moved_after_plan",
                )
            }
        )
        if not result["moved_after_plan"] or result["model_ms"]["p99"] >= 5:
            raise SystemExit("slow or inactive policy")
    elif args.command == "run-mujoco-bench":
        from .mujoco_four_mode import run
        from .audit import finish

        run(args.output)
        finish(args.output)
    elif args.command == "replay":
        from .replay import replay
        from .recount import recount
        from .audit import pack

        recount(args.output)
        replay(args.output)
        pack(args.output)
    else:
        from .audit import audit

        audit(args.output)
        if args.resimulate:
            from .audit import resimulate

            resimulate(args.output)


if __name__ == "__main__":
    main()
