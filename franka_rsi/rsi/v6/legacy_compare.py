"""Paired development rerun of archived L5 policies under the V6 run ledger.

Each student is created by the original T0 worker, in a fresh process. Its
support validation, two-scene handoff and retrospective force scoring retain
their L5 meaning. None of these scores is a V6 release or safety check.
"""

from contextlib import nullcontext
from hashlib import sha256
import time

from franka_rsi.sim.peg_in_hole_env import MAX_STEPS
from .. import l5_evaluation as l5
from ..dynamic_tools import EVAL_MAX_STEPS
from ..task_registry import DOMAIN_FAMILIES, external_blind_benchmark_specs
from .protocol import LIMITS, RESERVE, ROOT, digest, read, rows, save, sha

CAP = 400_000
TRIALS = 3
ARCHIVES = {"live_u3": ("live-codex-u5", "U3"), "mock_u5": ("mock-u5", "U5")}
BUDGET = dict(steps=LIMITS["acquire_steps_per_task"], calls=LIMITS["tool_calls_per_task"])


def _plan(manifest):
    """Only checked source bytes and freshly rebuilt weights go to the worker."""
    sources = {"v0": None}
    hashes = {"v0": sha(ROOT / "franka_rsi/rsi/task_registry.py")}
    missing = []
    library = None
    for arm, (branch, version) in ARCHIVES.items():
        path = ROOT / "logs/l5-open-ended" / branch
        baseline = manifest["baseline"][branch]
        code = path / f"{version}.py"
        if baseline == "missing" or not code.is_file() or not (path / "freeze.json").is_file():
            missing.append(arm)
            continue
        freeze = read(path / "freeze.json")
        raw = code.read_bytes()
        hashes[arm] = sha256(raw).hexdigest()
        if not (
            hashes[arm] == freeze["policy_sha256"][version] == baseline["hashes"][version]
            and freeze["manifest_sha256"] == baseline["t0"] == manifest["t0_sha256"]
            and library in (None, freeze["library_sha256"])
        ):
            raise PermissionError(f"L5 freeze mismatch for {arm}")
        library = freeze["library_sha256"]
        sources[arm] = raw.decode()
    specs = external_blind_benchmark_specs()
    # Only assembly offers reuse_contact. An uncommissioned assembly cannot
    # safely use the old tool, which implicitly reinstates the wrench channels.
    if any(s.domain_family == "assembly" and s.params.get("missing_force") for s in specs):
        raise PermissionError("Legacy reuse_contact requires a commissioned wrist")
    plan = dict(
        manifest_sha256=digest(manifest),
        source_sha256=hashes,
        missing=missing,
        library_sha256=library,
        configs=[s.to_dict() for s in specs],
        scope="Known L5 development fixtures. Original retrospective force gate and two-scene assembly.",
        interface=dict(
            supported_families=list(DOMAIN_FAMILIES), other_goals="outside L5 tool contract, unscored"
        ),
        accounting=dict(
            samples="Support trials, including probes and branch segments",
            teacher_steps="L5 teacher interventions. Simulated branches are a separate subset of adaptation.",
            cost_to_goal="Adaptation steps for 3/3 safe transfer, full task budget otherwise. v0 has no adaptation.",
        ),
        trials=TRIALS,
        budget=dict(**BUDGET, teacher_steps=LIMITS["teacher_steps_per_task"]),
        cap=CAP,
    )
    return plan, sources


class _Demos:
    """Collect the T0 pretrain callback without opening a persistent L5 KB."""

    def __init__(self):
        self.trials = []

    def batch(self):
        return nullcontext()

    def record_trials(self, spec, trials, *, policy):
        self.trials.extend(dict(layout=spec.task_id, policy=policy, **t) for t in trials)


def _pretrain(expected):
    demos = _Demos()
    weights, cost = l5.pretrain(demos)
    if digest(weights) != expected or sum(t["steps"] for t in demos.trials) != cost["steps"]:
        raise ValueError("L5 demonstration hash or step mismatch")
    return dict(
        **cost,
        weights=weights,
        calls=1,
        samples=len(demos.trials),
        row=dict(training=demos.trials),
    )


def _trial(spec, source, weights):
    row = l5._launch(
        dict(spec=spec, source=source, budget=BUDGET, weights=weights, trials=TRIALS, frozen=True)
    )
    if "error" in row:
        return dict(row=row, error=row["error"])
    support = [t for group in row["support"] for t in group["trials"]]
    if not (
        len(row["trials"]) == TRIALS
        and sum(t["steps"] for t in row["trials"]) == row["steps"]
        and sum(t["steps"] for t in support) == row["adaptation_steps"] <= BUDGET["steps"]
        and 0 <= row["teacher_steps"] <= min(row["adaptation_steps"], LIMITS["teacher_steps_per_task"])
        and len(row["trace"]) == row["calls"] <= BUDGET["calls"]
    ):
        return dict(row=row, error="L5 physics or budget mismatch")
    branch = sum(t["steps"] for g in row["support"] if "/branch/" in g["label"] for t in g["trials"])
    return dict(
        row=row,
        steps=row["steps"] + row["adaptation_steps"],
        score_steps=row["steps"],
        adaptation_steps=row["adaptation_steps"],
        teacher_steps=row["teacher_steps"],
        branch_steps=branch,
        samples=len(support),
        calls=row["calls"],
        cost_to_goal=BUDGET["steps"] if source and row["safe_sr"] < 1 else row["adaptation_steps"],
    )


def _checkpoint(exp, plan):
    """A settled label without its receipt must never trigger a second score."""
    path = exp.path / "legacy.json"
    report = read(path) if path.exists() else dict(plan=plan, batches=[], steps=0, status="running")
    if report["plan"] != plan:
        raise PermissionError("Legacy comparison plan changed")
    events = rows(exp.ledger.log)
    paid = []
    for i, event in enumerate(events):
        pending = event["state"]["pending"]
        if pending and pending["label"].startswith("legacy/"):
            if i + 1 == len(events) or events[i + 1]["action"] != "settle":
                raise PermissionError("Interrupted legacy reservation")
            cost = pending["cap"] + events[i + 1]["state"]["run"] - event["state"]["run"]
            paid.append((pending["label"], cost))
    receipts = report["batches"]
    if (
        paid != [(b["label"], b["steps"]) for b in receipts]
        or len({k for k, _ in paid}) != len(paid)
        or sum(v for _, v in paid) != report["steps"]
        or any(digest({k: v for k, v in b.items() if k != "sha256"}) != b["sha256"] for b in receipts)
    ):
        raise PermissionError("Missing or invalid legacy settlement receipt")
    return report


def _summary(report):
    result = {}
    for arm in report["plan"]["source_sha256"]:
        entries = [b for b in report["batches"] if b.get("arm") == arm]
        ok = [b for b in entries if "error" not in b]
        trials = [t for b in ok for t in b["row"]["trials"]]
        safe = sum(t["safe_success"] for t in trials)
        complete = len(ok) == len(report["plan"]["configs"])
        families = {}
        for family in DOMAIN_FAMILIES:
            groups = [b["row"] for b in ok if b["family"] == family]
            families[family] = dict(
                safe=sum(t["safe_success"] for g in groups for t in g["trials"]),
                n=sum(len(g["trials"]) for g in groups),
                overloads=sum(g["overloads"] for g in groups),
            )
        result[arm] = dict(
            families=families,
            n=len(trials),
            assigned=len(report["plan"]["configs"]) * TRIALS,
            safe=safe,
            success=sum(t["success"] for t in trials),
            overloads=sum(b["row"]["overloads"] for b in ok),
            safe_sr=safe / len(trials) if complete else None,
            failed_units=len(entries) - len(ok),
            steps=sum(b["steps"] for b in entries),
            wall_seconds=sum(b["wall_seconds"] for b in entries),
            **{
                k: sum(b[k] for b in ok)
                for k in (
                    "adaptation_steps",
                    "score_steps",
                    "teacher_steps",
                    "branch_steps",
                    "samples",
                    "calls",
                    "cost_to_goal",
                )
            },
        )
    return result


def run(exp):
    """Invoke inside protocol.guarded. Resume only the identical unfinished plan."""
    plan, sources = _plan(read(exp.path / "manifest.json"))
    report = _checkpoint(exp, plan)
    path = exp.path / "legacy.json"
    done = {b["label"]: b for b in report["batches"]}

    def commit(status):
        report.update(summary=_summary(report), status=status)
        save(path, report)
        return report

    def execute(label, cap, work, **identity):
        if label in done:
            return done[label]
        left = exp.ledger.left
        if report["steps"] + cap > CAP or left["run"] < cap + RESERVE or left["seconds"] <= 0:
            return None
        exp.ledger.reserve(label, cap)
        start = time.monotonic()
        try:
            item = work()
        except Exception as exc:
            item = dict(error=f"{type(exc).__name__}: {exc}", row={})
        if "error" in item:
            # A worker error can leave incomplete trials. Never infer a refund
            # or a zero score from missing measurements.
            item.update(steps=cap, conservative_charge=True, teacher_steps=None, calls=None)
        item.update(label=label, cap=cap, wall_seconds=time.monotonic() - start, **identity)
        item["sha256"] = digest(item)
        exp.ledger.settle(item["steps"])
        report["batches"].append(item)
        report["steps"] += item["steps"]
        commit("running")
        return item

    if not path.exists():
        commit("running")
    weights = None
    if plan["library_sha256"]:
        # T0 pretrain: six demonstrations and two DAgger rounds over six layouts.
        demo = execute("legacy/pretrain", 18 * MAX_STEPS, lambda: _pretrain(plan["library_sha256"]))
        if demo is None:
            return commit("budget_exhausted")
        if "error" in demo:
            return commit("partial")
        weights = demo["weights"]
        if digest(weights) != plan["library_sha256"]:
            raise PermissionError("Legacy weights changed")
    for spec in plan["configs"]:
        family = spec["domain_family"]
        cap = TRIALS * (
            (EVAL_MAX_STEPS if family != "insertion" else 0) + (MAX_STEPS if family != "moving_grasp" else 0)
        )
        for arm, source in sources.items():
            item = execute(
                f"legacy/{spec['task_id']}/{arm}",
                cap + (BUDGET["steps"] if source else 0),
                lambda: _trial(spec, source, weights),
                arm=arm,
                task_id=spec["task_id"],
                family=family,
                source_sha256=plan["source_sha256"][arm],
            )
            if item is None:
                return commit("budget_exhausted")
    partial = plan["missing"] or any("error" in b for b in report["batches"])
    return commit("partial" if partial else "complete")
