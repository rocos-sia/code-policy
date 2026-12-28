"""Post-processing only. No Sealed physics calls or access to mutable deployments."""

from collections import Counter, defaultdict
import csv
import json
from hashlib import sha256
import shutil
import zipfile

import numpy as np

from . import host, negative_controls, recount, regression, replay, study
from .host import LOG, LIB, BASE, sha
from .library import save, read
from .recount import need


def lines(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def check_receipt(root):
    freeze = study.frozen(root)
    receipt = read(root / "receipt.json")
    for p, h in receipt["ledger"].items():
        need(sha(root / p) == h, "receipt")
    lock = read(root / "sealed_lock.json")
    need(lock == read(LOG / "SEALED.lock") == read(LIB / "SEALED.lock"), "seal")
    need(
        lock["state"] == "spent"
        and lock["freeze_sha256"] == sha(root / "freeze.json")
        and lock["control"] == sha(root / "reference.json"),
        "seal target",
    )
    need(
        read(root / "manifest.json")["created"]
        < freeze["at"]
        < read(root / "reference.json")["at"]
        < lock["at"]
        < receipt["at"],
        "order of events",
    )
    configs = read(root / "sealed_configurations.json")
    need(
        len(configs) == len(list((root / "claims").iterdir())) == 80
        and all(read(root / "claims" / f"{c['config']}.json") == c for c in configs),
        "configuration claims",
    )
    return freeze


def ledger(root):
    freeze = check_receipt(root)
    cells = defaultdict(list)
    for ep in lines(root / "episodes.jsonl"):
        cells[recount.identity(ep)].append(ep)
    seeds = {r["config"]: r for r in read(root / "sealed_configurations.json")}
    stages = defaultdict(Counter)
    configs = defaultdict(set)
    methods = {
        name: (policy, k)
        for name, _, _, policy, k in study.defaults(
            freeze["knowledge"], freeze["naive"]
        )
    }
    n = 0
    for row in lines(root / "decisions.jsonl"):
        episodes = cells.pop(recount.identity(row))
        recount.check_decision(row, episodes)
        stage = row["stage"]
        if stage == "sealed":
            n += 1
            need(
                all(row[k] == v for k, v in seeds[row["config"]].items()),
                "config mismatch",
            )
            policy, knowledge = methods.get(
                row["method"],
                (
                    freeze["winners"].get("chain-" + str(row["chain"])),
                    freeze["knowledge"],
                ),
            )
            need(host.digest(policy) == row["policy_sha256"], "policy mismatch")
            if row["task"] != "stream":
                need(
                    host.digest(knowledge) == row["knowledge_sha256"],
                    "knowledge mismatch",
                )
                with np.load(root / row["trace"], allow_pickle=False) as data:
                    score = host.score_order(row["scene"], data, row["events"])
                    need(all(row[k] == v for k, v in score.items()), "order accounting")
        else:
            need(
                row["config"] not in seeds
                and (row["task"] != "T6" or stage == "reference"),
                "split leakage",
            )
            if stage == "reference":
                recount.verify_trace(root, row, episodes[0])
        configs[stage].add(row["config"])
        stages[stage].update(
            dict(
                deployments=1,
                episodes=len(episodes),
                **{k: row[k] for k in recount.COMMON if k != "episode_count"},
            )
        )
    need(not cells and n == 1200, "incomplete ledger")
    for stage, v in stages.items():
        v.update(configurations=len(configs[stage]))
        need(v["teacher_steps"] == 0, "teacher steps")
    return stages


def old(root):
    with (root / "old_skill_regression.csv").open() as f:
        rows = list(csv.DictReader(f))
    need(
        len(rows) == 54
        and all(r["retained"] == "True" and not int(r["teacher_steps"]) for r in rows),
        "legacy",
    )
    for ep in lines(root / "old_episodes.jsonl"):
        trace = root / ep["trace"]
        need(sha(trace) == ep["trace_sha256"], "legacy trace")
        with np.load(trace, allow_pickle=False) as data:
            need(
                len(data["forces"]) == ep["steps"]
                and np.isclose(data["forces"].max(), ep["peak_n"]),
                "legacy force",
            )
    return dict(
        deployments=len(rows),
        steps=sum(int(r["steps"]) for r in rows),
        episodes=sum(1 for _ in lines(root / "old_episodes.jsonl")),
        teacher_steps=0,
        strict=sum(float(r["strict"]) for r in rows),
    )


def finish(root):
    from . import chart

    check_receipt(root)
    for name in ("recount.py", "negative_controls.py", "chart.py"):
        if not (root / name).exists():
            shutil.copyfile(study.SOURCE / name, root / name)
    if not (root / "cold.json").exists():
        study.cold_process(root)
    if not (root / "old_skill_regression.csv").exists():
        regression.run(root)
    if not (root / "budget.json").exists():
        save(
            root / "budget.json",
            dict(
                stages=ledger(root),
                legacy=old(root),
                units="200 Hz steps. Full cost per deployment including memoized stream trials.",
                cold_check_steps=sum(
                    r["steps"] for r in read(root / "cold.json")["checks"]
                ),
            ),
        )
    recount.produce(root)
    chart.draw(root)
    if not (root / "negative.json").exists():
        save(root / "negative.json", negative_controls.run(root))
    if not (root / "replay.json").exists():
        replay.render(root)


def files(root):
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.name not in {"SHA256SUMS", "portable.zip"}
    )


def hashes(root):
    return "".join(f"{sha(p)}  {p.relative_to(root)}\n" for p in files(root))


def package(root):
    check_receipt(root)
    for source, folder in ((study.SOURCE, "source"), (LIB / root.name, "library")):
        dest = root / folder
        dest.mkdir(exist_ok=True)
        for p in source.iterdir():
            if p.suffix in (".py", ".json"):
                shutil.copyfile(p, dest / p.name)
    for path in (BASE / "tests").glob("test_v9_*.py"):
        shutil.copyfile(path, root / "source" / path.name)
    report = BASE / "docs/RSI_V9_REPORT.md"
    if report.exists():
        (root / report.name).write_text(
            report.read_text()
            .replace("../logs/rsi-v9/" + root.name + "/", "./")
            .replace("../franka_rsi/rsi/v9/", "source/")
            .replace("../skill_library/v9/" + root.name + "/", "library/")
        )
    (root / "SHA256SUMS").write_text(hashes(root))
    with zipfile.ZipFile(
        root / "portable.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
    ) as z:
        for p in [*files(root), root / "SHA256SUMS"]:
            z.write(
                p,
                str(p.relative_to(root)),
                compress_type=zipfile.ZIP_STORED
                if p.suffix in (".npz", ".mp4", ".png")
                else zipfile.ZIP_DEFLATED,
            )
    print("portable.zip", sha(root / "portable.zip"))


def audit(root):
    study.check_head()
    budget = read(root / "budget.json")
    need(budget["stages"] == ledger(root) and budget["legacy"] == old(root), "budget")
    need(
        negative_controls.run(root) == read(root / "negative.json"), "negative controls"
    )
    need(read(root / "cold.json")["rollback"], "rollback")
    with zipfile.ZipFile(root / "portable.zip") as z:
        need(
            z.testzip() is None
            and z.read("SHA256SUMS") == (root / "SHA256SUMS").read_bytes(),
            "portable package",
        )
        need(
            set(z.namelist())
            == {str(p.relative_to(root)) for p in files(root)} | {"SHA256SUMS"},
            "archive inventory",
        )
        for line in z.read("SHA256SUMS").decode().splitlines():
            expected, filename = line.split("  ", 1)
            need(sha256(z.read(filename)).hexdigest() == expected, "archive content")
    need(hashes(root) == (root / "SHA256SUMS").read_text(), "checksum")
    video = replay.verify(root)
    return dict(
        verified=True,
        sha256=sha(root / "portable.zip"),
        frames=video["frames"],
        sealed=budget["stages"]["sealed"],
    )
