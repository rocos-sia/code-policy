"""Offline CLI. No network, actuators or production registry writes."""

import argparse
import datetime
import json
import re
from . import stores, study
from .protocol import LOG, LIB, simulate
from .meta_evolve import MetaImprover


def cold(path):
    spec = json.loads((path / "manifest.json").read_text())
    l1, l2, l3, l4, lineage = stores.load(LIB / path.name, spec["root"])
    if [MetaImprover(**p).sha for p in lineage["programs"]] != lineage["hashes"]:
        raise ValueError("lineage mismatch")

    def rows():
        with (path / "episodes.jsonl").open() as f:
            for line in f:
                yield json.loads(line)

    # First matching archive item in each lane, including unsuccessful runs.
    from .experiments import knowledge

    snapshots = list(rows())
    probes = []
    for arm, kind in (("published", "slide"), ("frozen", "drawer"), ("frozen", "cup")):
        r = next(
            r
            for r in snapshots
            if r["arm"] == arm and r["kind"] == kind and r["role"] == "eval"
        )
        if arm == "published":
            p = l1.controller(0).p
        else:
            # Resolve the public hardware identity, without reading the delay.
            cases = next(
                json.loads(line)["data"]
                for line in (path / "decisions.jsonl").read_text().splitlines()
                if json.loads(line)["category"] == "heldout"
            )
            robot = next(c["robot"] for c in cases if c["case"] == r["case"])
            skill, law = knowledge({"robot": robot}, (l1, l2, l3))
            p = dict(skill, model=law)
        student = dict(p, speed=r["speed"])
        result, _, _ = simulate(kind, r["layout"], student)
        keys = ("safe_success", "reason", "steps", "peak_n", "error_m", "tilt_deg")
        if student != r["program"] or any(result[k] != r[k] for k in keys):
            raise ValueError("cold rollout diverged")
        probes.append(dict(id=r["id"], kind=kind, **{k: result[k] for k in keys}))
    if l2.lookup("other-unit", "marker-loop-v1") is not None:
        raise ValueError("scope bleed")
    return dict(
        knowledge=spec["root"],
        counts=[len(x.records) for x in (l1, l2, l3, l4)],
        hashes=lineage["hashes"],
        probes=probes,
        extra_steps=sum(t["steps"] for t in probes),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["run-study", "audit", "cold-check", "replay"]
    )
    parser.add_argument("--run", "--run-id", dest="run")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.run and args.command == "run-study":
        args.run = datetime.datetime.now().strftime("v7-%Y%m%d-%H%M%S")
    if (
        not args.run
        or not re.fullmatch("[a-zA-Z0-9_-]{1,80}", args.run)
        or not 1 <= args.workers <= 24
    ):
        parser.error("use --run NAME and 1 to 24 workers")
    path = LOG / args.run
    if path.is_symlink() or (LIB / args.run).is_symlink():
        parser.error("use a local run directory")
    if args.command == "run-study":
        result = study.run(args.run, args.workers)
    elif args.command == "cold-check":
        result = cold(path)
    elif args.command == "audit":
        from .recount import audit

        result = audit(path)
        spec = json.loads((path / "manifest.json").read_text())
        stores.load(LIB / args.run, spec["root"])
        if spec["code"] != study.code() or stores.digest(study.protect()) != spec["t0"]:
            raise ValueError("host changed")
    else:
        from .replay import render

        result = render(path)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
