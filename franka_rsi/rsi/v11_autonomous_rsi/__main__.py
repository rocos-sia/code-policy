import argparse
import re
from .study import LOG, LIB, study, cold, finalize, current
from .recount import audit, need, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["run-study", "audit", "cold-check", "replay"]
    )
    parser.add_argument("--run-id", default="local")
    parser.add_argument("--workers", type=int, default=12)
    a = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", a.run_id):
        parser.error("bad run id")
    root = LOG / a.run_id
    if a.command == "run-study":
        study(a.run_id, a.workers)
    elif a.command == "cold-check":
        cold(root)
    elif a.command == "replay":
        finalize(root)
    else:
        need(
            current() == read(root / "system_freeze.json")["SYSTEM_FREEZE_SHA256"],
            "system changed",
        )
        need(read(LIB / "sealed_lock.json") == read(root / "sealed_lock.json"), "lock")
        audit(root)


if __name__ == "__main__":
    main()
