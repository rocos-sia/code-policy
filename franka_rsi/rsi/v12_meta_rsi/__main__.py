import argparse
from . import study


def main():
    parser = argparse.ArgumentParser(description="One-shot V12 study")
    parser.add_argument("command", choices=["run-study", "develop", "seal", "audit"])
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.command == "audit":
        study.audit()
    if args.command in ("develop", "run-study"):
        study.develop(args.workers)
    if args.command in ("seal", "run-study"):
        study.seal(args.workers)


if __name__ == "__main__":
    main()
