"""Perturb copies in memory. No simulator access or ledger writes."""

from copy import deepcopy

import numpy as np

if __package__:
    from . import recount as r
else:
    import recount as r

p = r.p


def main(root):
    record = next(d for d in p.rows(root / "F3.jsonl") if d["strict"] and d["choices"])
    r.verify_decision(record)
    r.verify_trace(root, record)
    frozen = record["freeze"]
    lock, draw = p.read(root / "sealed_lock.json"), p.read(root / "draw.json")
    r.verify_lock(root, lock, frozen, draw)
    with np.load(root / record["trace"], allow_pickle=False) as t:
        e = record["episodes"][-1]
        force = t["totals"][-e["steps"] :]
        checks = t["checks"][-e["steps"] :]
        public = t["public"][-e["samples"] :]
    r.verify_episode(e, force, checks, public)
    fake = deepcopy(record)
    fake["episodes"][-1]["rep"] = 1
    changed = deepcopy(record)
    changed["episodes"][-1]["policy"]["warn"] += 0.1
    unstable = checks.copy()
    unstable[-1, 1] = 0.1
    high = force.copy()
    high[0] = 16
    bad_checks = checks.copy()
    bad_checks[:, 2] = high
    cases = [
        lambda: r.verify_decision(dict(record, charge=0)),
        lambda: r.verify_decision(dict(record, teacher_steps=1801)),
        lambda: r.verify_decision(dict(record, budget=1)),
        lambda: r.verify_decision(dict(record, strict=0)),
        lambda: r.verify_decision(dict(record, first="none")),
        lambda: r.verify_decision(dict(record, unsafe=1)),
        lambda: r.verify_decision(fake),
        lambda: r.verify_decision(changed),
        lambda: r.verify_trace(root, dict(record, sha256="")),
        lambda: r.verify_episode(e, force, unstable, public),
        lambda: r.verify_episode(dict(e, peak_n=16), high, bad_checks, public),
        lambda: r.verify_lock(root, dict(lock, prior={}), frozen, draw),
        lambda: r.verify_lock(root, lock, frozen, dict(draw, time_ns=0)),
        lambda: p.check_freeze(root, "tampered", root / "frozen"),
        lambda: r.stats.metrics([record, record]),
    ]
    for i, fn in enumerate(cases):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError(f"tamper accepted: {i}")
    print(len(cases), "negative controls rejected")


if __name__ == "__main__":
    main(p.default_root())
