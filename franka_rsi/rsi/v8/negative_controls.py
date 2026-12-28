"""In-memory negative controls for an archived V8 recount.

Run python -I negative_controls.py [archive]. Only the sibling recount module
is loaded. No lock or study evidence is created, edited, removed or reopened.
"""

import csv
from runpy import run_path
from types import SimpleNamespace
import json
from pathlib import Path
import sys


def run(root):
    audit = SimpleNamespace(**run_path(str(Path(__file__).with_name("recount.py"))))
    rejected = {}

    def reject(label, message, check, *args):
        try:
            check(*args)
        except ValueError as e:
            if message not in str(e):
                raise
            rejected[label] = str(e)
        else:
            raise AssertionError(f"Undetected mutation {label}")

    root = Path(root).resolve()
    manifest, freeze, lock = [
        audit.obj(root / f"{name}.json")
        for name in ("manifest", "freeze", "sealed_lock")
    ]
    digest = audit.sha((root / "freeze.json").read_bytes())
    audit.verify_lock(manifest, freeze, lock, digest)
    reject(
        "lock_before_registration",
        "opening order",
        audit.verify_lock,
        manifest,
        freeze,
        dict(lock, opened_at="1970-01-01T00:00:00+00:00"),
        digest,
    )
    reject(
        "changed_freeze",
        "freeze digest",
        audit.verify_lock,
        manifest,
        freeze,
        lock,
        audit.sha(b"changed freeze"),
    )
    sample = next(iter(freeze["hashes"]))
    audit.verify_hashes(root, {sample: freeze["hashes"][sample]})
    reject(
        "frozen_file",
        "artifact digest",
        audit.verify_hashes,
        root,
        {sample: audit.sha(b"changed artifact")},
    )

    rows = [r for r in audit.stream(root / "decisions.jsonl") if r["split"] == "Sealed"]
    expected = audit.statistics(rows)["effects.csv"]
    reject("missing_arm", "incomplete pairing", audit.paired, rows[1:])
    reject("duplicate_arm", "duplicate configuration", audit.paired, [*rows, rows[0]])
    with (root / "effects.csv").open(newline="", encoding="utf-8") as file:
        saved = list(csv.DictReader(file))
    audit.verify_table(saved, expected, "effects.csv")
    saved[0]["low"] = str(float(saved[0]["low"]) + 0.25)
    reject(
        "changed_interval",
        "changed effects.csv low",
        audit.verify_table,
        saved,
        expected,
        "effects.csv",
    )

    decision = next(r for r in rows if r["teacher_steps"] > 0)
    episodes = [
        r
        for r in audit.stream(root / "episodes.jsonl")
        if audit.key(r) == audit.key(decision)
    ]
    audit.check_decision(decision, episodes)
    for field in ("steps", "teacher_steps"):
        reject(
            f"underreported_{field}",
            f"recounted {field}",
            audit.check_decision,
            {**decision, field: decision[field] - 1},
            episodes,
        )
    reject("dropped_final", "evaluation protocol", audit.score, episodes[:-1])
    reject(
        "teacher_at_evaluation",
        "teacher billing",
        audit.check_episode,
        dict(episodes[-1], teacher_steps=episodes[-1]["steps"]),
    )
    reject(
        "hidden_force_failure",
        "force verdict",
        audit.check_episode,
        dict(episodes[-1], peak_n=15.01, reason="success"),
    )
    return dict(verified=True, count=len(rejected), rejected=rejected)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(json.dumps(run(path), allow_nan=False, indent=2))
