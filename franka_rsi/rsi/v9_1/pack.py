"""Post-processing only. No Sealed physics calls or access to mutable deployments."""

from collections import Counter, defaultdict
import csv
import json
from hashlib import sha256
import shutil
import zipfile

import numpy as np

from . import (
    host,
    negative_controls,
    recount,
    regression,
    replay,
    study,
    recontact_audit,
    postmortem,
)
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
        < read(root / "reference_start.json")["at"]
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
    need(receipt["configs"] == 80 and receipt["methods"] == 20, "receipt size")
    old = read(BASE / "logs/rsi-v9/v9-20261228-1818/sealed_configurations.json")
    need(
        not {x["config"] for x in old}.intersection(x["config"] for x in configs),
        "V9 overlap",
    )
    need(
        read(root / "manifest.json")["development"] == study.schedule(),
        "changed schedule",
    )
    return freeze


def verify_selection(root, development, freeze):
    """Derive all candidate vectors and promotion decisions from Dev and Promo."""
    lineage = read(root / "stage2_5chain_lineage.json")
    diffs = read(root / "stage2_parent_child_diffs.json")
    need(len(lineage) == len(diffs) == 5, "missing chain")
    for chain, (item, contrast) in enumerate(zip(lineage, diffs), 1):
        dev = [r for r in development if r["stage"] == "dev" and r["chain"] == chain]
        promo = [
            r for r in development if r["stage"] == "promo" and r["chain"] == chain
        ]
        candidates, feedback = study.evolve.mutate(dev, 9390100 + chain)
        policies = dict(U0=study.evolve.PARENT, **candidates)
        need(item["proposals"] == policies and item["feedback"] == feedback, "mutation")
        need(
            len(dev) == 40
            and len(promo) == 96
            and all(
                host.digest(policies[r["method"]]) == r["policy_sha256"] for r in promo
            ),
            "promo policies",
        )
        scores = study.compare(promo, policies)
        candidates = [m for m, s in scores.items() if s["eligible"]]
        winner = max(
            candidates, key=lambda m: study.evolve.priority(scores[m]), default="U0"
        )
        need(
            item["chain"] == chain
            and scores == item["promo"]
            and item["chosen"] == winner
            and policies[winner] == freeze["winners"][f"chain-{chain}"],
            "selection",
        )
        need(
            contrast == dict(chain=chain, chosen=winner, paired=study.contrasts(promo)),
            "parent-child evidence",
        )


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
    schedule = study.schedule()
    expected = {
        x["config"]: x
        for x in [
            *schedule["anchor"],
            *schedule["gate"],
            *schedule["diagnostic"],
            *schedule["reference"],
            *(c for group in schedule["dev"] + schedule["promo"] for c in group),
        ]
    }
    development = []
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
                and all(row[k] == v for k, v in expected[row["config"]].items())
                and (
                    row["task"] not in ("T6", "T7")
                    or stage == "reference"
                    or (stage == "diagnostic" and row["task"] == "T6")
                ),
                "split leakage",
            )
            development.append(row)
            if stage == "reference":
                need(row["method"] == "reference", "reference role")
                recount.verify_trace(root, row, episodes[0])
        configs[stage].add(row["config"])
        stages[stage].update(
            dict(
                deployments=1,
                episodes=len(episodes),
                **{k: row[k] for k in recount.COMMON if k != "episode_count"},
            )
        )
    need(not cells and n == 1600, "incomplete ledger")
    need(set(expected) == {d["config"] for d in development}, "incomplete development")
    verify_selection(root, development, freeze)
    for task in ("T5", "T6", "T7"):
        passed = sum(
            r["strict"]
            for r in development
            if r["stage"] == "reference" and r["task"] == task
        )
        need(
            passed / 20 == read(root / "reference.json")["rates"][task] >= 0.95,
            "reference feasibility",
        )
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


def finish(root, render=True):
    from . import chart

    check_receipt(root)
    for name in (
        "recount.py",
        "negative_controls.py",
        "chart.py",
        "recontact_audit.py",
    ):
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
    audit_events = recontact_audit.produce(root)
    if not (root / "recontact_summary.json").exists():
        save(root / "recontact_summary.json", audit_events)
    postmortem.produce(root)
    postmortem.impact_figure(root)
    chart.make(root)
    if not (root / "negative.json").exists():
        save(root / "negative.json", negative_controls.run(root))
    if render and not (root / "replay.json").exists():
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
    shutil.copyfile(study.SOURCE / "postmortem.py", root / "postmortem.py")
    for source, folder in ((study.SOURCE, "source"), (LIB / root.name, "library")):
        dest = root / folder
        dest.mkdir(exist_ok=True)
        for p in source.iterdir():
            if p.suffix in (".py", ".json"):
                shutil.copyfile(p, dest / p.name)
    for path in (BASE / "tests").glob("test_v9_1_*.py"):
        shutil.copyfile(path, root / "source" / path.name)
    report = BASE / "docs/RSI_V9_1_REPORT.md"
    if report.exists():
        (root / report.name).write_text(
            report.read_text()
            .replace("../logs/rsi-v9-1/" + root.name + "/", "./")
            .replace(" · [离线包](./portable.zip)", "")
            .replace("../franka_rsi/rsi/v9_1/", "source/")
            .replace("../skill_library/v9_1/" + root.name + "/", "library/")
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
    need(
        recontact_audit.produce(root, verify=True)
        == read(root / "recontact_summary.json"),
        "recontact audit",
    )
    for filename in (
        "recount.py",
        "negative_controls.py",
        "recontact_audit.py",
        "chart.py",
    ):
        need(sha(root / filename) == sha(study.SOURCE / filename), "portable scripts")
    postmortem.produce(root, verify=True)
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
