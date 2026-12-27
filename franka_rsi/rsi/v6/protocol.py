"""Trusted experiment identity, append-only accounting and phase transitions."""

import contextlib
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import mujoco
import numpy as np

from ..boundary import BoundaryEnforcer, compute_t0_manifest_hashes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOG = ROOT / "logs/rsi-v6"
ARCHIVE = Path(
    "/home/rocos/Documents/Codex/2026-12-26/ran-run-codex-fast-ultra-survey/outputs/skill_audit_dbb43b5/probe-d2r1q9cf"
)
LIMITS = dict(
    run_wall_seconds=7200,
    run_physics_steps=5000000,
    acquire_steps_per_task=120000,
    teacher_steps_per_task=30000,
    tool_calls_per_task=12,
    max_waves=2,
    candidates_per_wave=3,
    external_model_requests=0,
    external_model_tokens=0,
)
PUBLICATION = dict(
    configs=10,
    layouts_per_config=3,
    min_safe_sr=0.8,
    min_gain_pp=20,
    max_final_overloads=0,
    max_lost_core_layouts=0,
)
PILOT = dict(
    profile="pilot",
    backend="local",
    simulator="mujoco",
    physics_hz=200,
    policy_hz=20,
    episode_seconds=8,
    force_limit_n_new_tasks=15,
    budget=LIMITS,
    publication=PUBLICATION,
)
# Preserve enough to score six cold arms and the development seal fixture.
RESERVE = 200_000


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(encode(data) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def append(path, data):
    with path.open("a") as f:
        f.write(encode(data) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def name(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", value):
        raise ValueError("unsafe run or library name")
    return value


def baseline(root=ROOT, archive=ARCHIVE):
    """Host-only historical facts. No historical row crosses the learner boundary."""
    result = {}
    for branch, arm in [("live-codex-u5", "U3"), ("mock-u5", "U5")]:
        path = root / "logs/l5-open-ended" / branch
        if not path.is_dir():
            result[branch] = "missing"
            continue
        freeze = read(path / "freeze.json")
        hashes = {k: sha(path / f"{k}.py") for k in ("U3", "U4", "U5")}
        if any(h != freeze["policy_sha256"][k] for k, h in hashes.items()):
            raise ValueError("historical code hash mismatch")
        trials = [
            t for v in read(path / "blind_arms.json")[arm].values() for t in v["trials"]
        ]
        result[branch] = dict(
            hashes=hashes,
            arm=arm,
            safe=sum(t["safe_success"] for t in trials),
            n=len(trials),
            t0=freeze["manifest_sha256"],
            evidence=sha(path / "blind_arms.json"),
        )
    result["audit_path"] = str(archive)
    result["development_only"] = "missing"
    if (archive / "all_trials.csv").exists():
        counts = {}
        with (archive / "all_trials.csv").open(encoding="utf-8-sig") as f:
            for t in csv.DictReader(f):
                pair = counts.setdefault(t["dataset"] + "/" + t["policy"], [0, 0])
                pair[0] += int(t["safe_success"])
                pair[1] += 1
        result["development_only"] = counts
        result["archive_sha256"] = {
            p.name: sha(p) for p in archive.iterdir() if p.is_file()
        }
    return result


def trusted():
    files = {
        p.relative_to(ROOT).as_posix(): sha(p)
        for p in HERE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    return dict(
        files=files,
        pilot=PILOT,
        python=sys.version,
        numpy=np.__version__,
        mujoco=mujoco.__version__,
        executable=sys.executable,
        git=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    )


def check_splits(splits):
    physical, seeds, layouts = set(), set(), set()
    for group in splits.values():
        configs = set()
        for case in group:
            if "config_seed" in case:
                key = case["config_seed"]
                if key in physical or key in seeds:
                    raise ValueError("overlapping physical configuration")
                configs.add(key)
                layout = case["layout_seed"]
                signature = digest(
                    {k: v for k, v in case["layout"].items() if "seed" not in k}
                )
                if signature in layouts:
                    raise ValueError("duplicate geometry")
                layouts.add(signature)
            else:
                layout = case["seed"]
            if layout in seeds | physical | configs:
                raise ValueError("overlapping layout seed")
            seeds.add(layout)
        physical.update(configs)


def splits(run):
    from .lever_env import make_layout
    from .retention import core_cases

    # Commitment fixed before any pilot action. Final research data are never generated.
    rng = np.random.default_rng(int(digest(["v6.1", run])[:16], 16))
    groups = {"regression": core_cases()}
    for split, n, k in [
        ("train", 4, 2),
        ("dev", 4, 2),
        ("publish", 10, 3),
        ("cold", 5, 2),
        ("fixture", 1, 2),
    ]:
        values = []
        for i in range(n):
            seed = int(rng.integers(1_000_000, 2_000_000_000))
            for j in range(k):
                layout = int(rng.integers(1_000_000, 2_000_000_000))
                values.append(
                    dict(
                        id=f"{split}-{i}-{j}",
                        config_seed=seed,
                        layout_seed=layout,
                        layout=make_layout(seed, layout),
                    )
                )
        groups[split] = values
    check_splits(groups)
    groups["final"] = []  # Phase 2 reserved, not opened by this protocol
    return groups


def initialize(directory, library):
    from .retention import seed_inventory
    from .store import Store
    from .channels import Channels

    from .design import PREREG

    run = name(directory.name)
    if (ROOT / "skill_library/branches" / name(library)).exists():
        raise FileExistsError("library already bound, cannot reset budget")
    directory.mkdir(parents=True, exist_ok=False)
    t0 = compute_t0_manifest_hashes(ROOT)
    with BoundaryEnforcer(ROOT).guarded_run(t0):
        host = trusted()
        facts = baseline()
        reference = facts["live-codex-u5"]
        if isinstance(reference, dict) and digest(t0) != reference["t0"]:
            raise ValueError("T0 differs from historical freeze")
        data = splits(run)
        (directory / "splits").mkdir()
        (directory / "traces").mkdir()
        for split, values in data.items():
            save(directory / "splits" / f"{split}.json", values)
        for file in ["decisions", "episodes", "rejections", "ledger"]:
            (directory / f"{file}.jsonl").touch(exist_ok=False)
        for file in ("recount.py", "paired.py", "coupled_audit.py", "crosscheck.py"):
            (directory / file).write_bytes((HERE / file).read_bytes())
        store = Store(ROOT, library, Channels.standard())
        snap = store.snapshot()
        manifest = dict(
            arms=["old", "generic", "pursuit", "gentle"],
            decisions="bounded P0, max 2 waves of 3, local grammar or BC/residual, support SafeSR then overloads then residual then cost",
            engineering="short-arc control covered, first pilot version 6.1 targets 90-120 degrees, same gates",
            schema="v6.2",
            phase2=PREREG,
            seed_commitment=digest([run, PREREG]),
            run=run,
            library=library,
            baseline=facts,
            t0=t0,
            t0_sha256=digest(t0),
            host=host,
            host_sha256=digest(host),
            seed_inventory=seed_inventory(),
            k0=snap,
            created=time.time(),
            splits={k: digest(v) for k, v in data.items()},
            primary="paired SafeSR by configuration vs max(seed push, generic servo, pursuit, gentle), no exclusions",
            judge="15 N, 8 s, contact then detached within 5 deg and 5 deg/s for 60 physics steps",
            distribution="make_layout in sealed lever_env.py; internal holdout; no formal test",
            gate=PUBLICATION,
            counters=LIMITS,
            core="paired all six, no losses or new overloads",
        )
        save(directory / "manifest.json", manifest)
        save(
            directory / "improver_lineage.json",
            dict(
                name="P0",
                source="engineered",
                host_sha256=manifest["host_sha256"],
                promotions=[],
            ),
        )
        save(directory / "skill_lineage.json", {"K0": snap})
        save(
            directory / "stage.json",
            dict(
                stage="ready",
                snapshot=snap["sha256"],
                manifest=digest(manifest),
                improver=digest(read(directory / "improver_lineage.json")),
            ),
        )
        Ledger(directory, create=True)
        if trusted() != host:
            raise RuntimeError("host changed during doctor")
        return dict(run=run, t0=len(t0), host_sha256=digest(host), stage="ready")


@contextlib.contextmanager
def guarded(directory, library):
    with (directory / "manifest.json").open() as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        m = json.load(f)
        stage = read(directory / "stage.json")
        if (
            m["library"] != library
            or m["run"] != directory.name
            or digest(m) != stage["manifest"]
            or trusted() != m["host"]
            or digest(m["host"]) != m["host_sha256"]
        ):
            raise PermissionError("host, manifest or library changed")
        if sha(directory / "recount.py") != sha(HERE / "recount.py"):
            raise PermissionError("audit script mismatch")
        for split, h in m["splits"].items():
            if digest(read(directory / "splits" / f"{split}.json")) != h:
                raise PermissionError("split changed")
        with BoundaryEnforcer(ROOT).guarded_run(m["t0"]):
            try:
                yield m
            finally:
                if trusted() != m["host"]:
                    raise RuntimeError("host changed during run")


class Ledger:
    """Debit worst case durably before execution. No implicit refund on interruption."""

    def __init__(self, directory, create=False):
        self.directory = directory
        self.path = directory / "budget.json"
        self.log = directory / "ledger.jsonl"
        if create:
            if self.path.exists() or self.log.stat().st_size:
                raise PermissionError("budget reset")
            self.state = dict(
                limits=LIMITS,
                run=0,
                support=0,
                teacher=0,
                calls=0,
                elapsed=0.0,
                pending=None,
                previous=digest(read(directory / "manifest.json")),
            )
            self.commit("open")
        else:
            self.state = read(self.path)
            events = rows(self.log)
            prev = digest(read(directory / "manifest.json"))
            for event in events:
                if event["state"]["previous"] != prev:
                    raise PermissionError("ledger discontinuity")
                prev = digest(event)
            if (
                not events
                or events[-1]["state"] != self.state
                or self.state["limits"] != LIMITS
            ):
                raise PermissionError("budget reset or incomplete settlement")
        self.previous = digest(rows(self.log)[-1])
        self.last = time.monotonic()

    def commit(self, action):
        event = dict(action=action, state=self.state, utc=time.time())
        append(self.log, event)
        save(self.path, self.state)
        self.previous = digest(event)

    @property
    def left(self):
        s = self.state
        return dict(
            steps=LIMITS["acquire_steps_per_task"] - s["support"],
            teacher=LIMITS["teacher_steps_per_task"] - s["teacher"],
            calls=LIMITS["tool_calls_per_task"] - s["calls"],
            run=LIMITS["run_physics_steps"] - s["run"],
            seconds=LIMITS["run_wall_seconds"]
            - s["elapsed"]
            - (time.monotonic() - self.last),
        )

    def tick(self):
        now = time.monotonic()
        self.state["elapsed"] += now - self.last
        self.last = now

    def reserve(self, label, cap, *, support=False, teacher=False, final=False):
        s = self.state
        if digest(rows(self.log)[-1]) != self.previous or read(self.path) != s:
            raise PermissionError("stale budget")
        if (
            s["pending"]
            or type(cap) != int
            or cap <= 0
            or teacher
            and not support
            or self.left["seconds"] <= 0
            or cap + (0 if final else RESERVE) > self.left["run"]
            or support
            and (self.left["calls"] < 1 or cap > self.left["steps"])
            or teacher
            and cap > self.left["teacher"]
        ):
            raise PermissionError("pending reservation or budget exhausted")
        self.tick()
        s.update(
            previous=digest(rows(self.log)[-1]),
            pending=dict(label=label, cap=cap, support=support, teacher=teacher),
        )
        s["run"] += cap
        s["support"] += cap * support
        s["teacher"] += cap * teacher
        s["calls"] += int(support)
        self.commit("reserve")

    def settle(self, actual):
        s = self.state
        p = s["pending"]
        if not p or type(actual) != int or not 0 <= actual <= p["cap"]:
            raise ValueError("unreserved work")
        self.tick()
        refund = p["cap"] - actual
        s["run"] -= refund
        s["support"] -= refund * p["support"]
        s["teacher"] -= refund * p["teacher"]
        s.update(previous=self.previous, pending=None)
        self.commit("settle")
