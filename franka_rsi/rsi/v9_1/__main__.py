"""Local-only study and read-only verification entry points."""

import argparse
from . import study
from .host import LOG, encode
from .library import cold, read, run_path


def main():
    ap = argparse.ArgumentParser(prog="python -m franka_rsi.rsi.v9_1")
    commands = ap.add_subparsers(dest="command", required=True)
    for name in ("run-study", "audit", "cold-check", "replay"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--run-id", required=name == "run-study")
        if name == "run-study":
            cmd.add_argument("--workers", type=int, default=16)
            cmd.add_argument(
                "--phase",
                choices=("all", "prepare", "reference", "seal", "finish", "package"),
                default="all",
            )
        if name == "replay":
            cmd.add_argument(
                "--out-id",
                help="render from recorded poses into a fresh V9.1 directory",
            )
    a = ap.parse_args()
    root = run_path(a.run_id or read(LOG / "SEALED.lock")["run"])
    if a.command == "cold-check":
        print(encode(cold(root)))
    elif a.command == "audit":
        from .pack import audit

        print(encode(audit(root)))
    elif a.command == "replay":
        from . import replay

        if a.out_id:
            out = run_path(a.out_id)
            out.mkdir(exist_ok=False)
            info = replay.render(root, out)
        elif (root / "replay.json").exists():
            info = replay.verify(root)
        else:
            info = replay.render(root)
        print(
            encode(
                {
                    k: info[k]
                    for k in ("frames", "duration_s", "sha256", "new_physics_steps")
                }
            )
        )
    else:
        if a.workers < 1:
            ap.error("workers must be positive")
        if a.phase in ("prepare", "all"):
            study.prepare(root, a.workers)
            study.cold_process(root)
        if a.phase in ("reference", "all"):
            study.reference(root, a.workers)
        if a.phase in ("seal", "all"):
            study.open_once(root, a.workers)
        if a.phase in ("finish", "all"):
            from .pack import finish

            finish(root)
        if a.phase in ("package", "all"):
            from .pack import package

            package(root)


if __name__ == "__main__":
    main()
