"""Tamper in memory only."""

from pathlib import Path
import numpy as np
from recount import rows, verify_episode, verify_decision, need, digest, sources, read


def main():
    root = Path(__file__).resolve().parent
    d = next(rows(root / "decisions.jsonl"))
    ep = [r for r in rows(root / "episodes.jsonl") if r["key"] == d["key"]]
    e = ep[0]
    with np.load(root / e["file"], allow_pickle=False) as z:
        t = dict(z)
    verify_episode(e, t)
    verify_decision(d, ep)
    cases = [
        lambda: verify_episode(dict(e, teacher_steps=1), t),
        lambda: verify_episode(dict(e, steps=1), t),
        lambda: verify_decision(dict(d, budget=1), ep),
        lambda: verify_decision(dict(d, strict=1 - d["strict"]), ep),
        lambda: verify_episode(e, dict(t, totals=t["totals"] + 15)),
        lambda: need(
            digest(dict(sources(root / "frozen"), extra="x"))
            == read(root / "system_freeze.json")["SYSTEM_FREEZE_SHA256"],
            "source",
        ),
    ]
    for test in cases:
        try:
            test()
        except ValueError:
            continue
        raise AssertionError("tamper accepted")
    print(len(cases), "negative controls rejected")


if __name__ == "__main__":
    main()
