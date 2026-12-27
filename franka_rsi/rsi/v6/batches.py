"""Durable Phase 2 batches and separate acquisition accounts."""

from contextlib import nullcontext
import time
from .cold import Cold
from .evaluate import metrics
from .protocol import LIMITS, append, digest, read, rows, save, sha
from .runtime import Controller


def pin(path, value):
    if path.exists():
        if digest(read(path)) != digest(value):
            raise PermissionError(f"changed checkpoint {path.name}")
    else:
        save(path, value)


class Batches:
    def __init__(self, exp):
        self.exp = exp
        self.root = exp.path
        if exp.ledger.state["pending"]:
            raise PermissionError(
                "interrupted reservation retained; no replay of potentially spent work"
            )
        self.by_batch = {}
        for row in rows(self.root / "episodes.jsonl"):
            if row.get("p2"):
                self.by_batch.setdefault(row["batch"], []).append(row)
        self.used = {
            e["state"]["pending"]["label"]
            for e in rows(self.root / "ledger.jsonl")
            if e["action"] == "reserve"
        }
        self.costs = {}

    def left(self, unit):
        c = self.costs.get(unit, {})
        return {
            k: LIMITS[key] - c.get(k, 0)
            for k, key in [
                ("calls", "tool_calls_per_task"),
                ("steps", "acquire_steps_per_task"),
                ("teacher", "teacher_steps_per_task"),
            ]
        }

    def batch(
        self,
        split,
        arm,
        cases,
        runner,
        *,
        unit=None,
        teacher=False,
        student=None,
        final=False,
    ):
        label = split + "-" + arm
        cap = sum(c.get("max_steps", 1600) for c in cases)
        if not cases or (teacher and (not unit or not split.endswith("train"))):
            raise PermissionError("training labels restricted to support")
        contract = digest([cases, student, unit, teacher])
        if label in self.used:
            result = self.by_batch.get(label, [])
            if [r["case"] for r in result] != [c["id"] for c in cases] or any(
                r["contract"] != contract for r in result
            ):
                raise PermissionError("missing or different committed batch")
        else:
            if unit:
                left = self.left(unit)
                if (
                    left["calls"] < 1
                    or cap > left["steps"]
                    or (teacher and cap > left["teacher"])
                ):
                    raise PermissionError("task cap")
            clock = time.monotonic()
            self.exp.ledger.reserve(label, cap, final=final)
            self.exp.log(
                "host",
                reserved=label,
                cap=cap,
                contract=contract,
                unit=unit,
                teacher=teacher,
            )
            result = []
            for case in cases:
                if self.exp.ledger.left["seconds"] <= 0:
                    raise TimeoutError("wall cap")
                row = runner(case)
                if "trace" in row:
                    trace = row.pop("trace")
                    file = self.root / "traces" / f"{label}-{case['id']}.json"
                    if file.exists():
                        raise FileExistsError(file)
                    save(file, trace)
                    row.update(
                        trace=str(file.relative_to(self.root)),
                        trace_sha256=sha(file),
                        first_action=trace[0].get("action"),
                    )
                row.update(
                    split=split,
                    arm=arm,
                    case=case["id"],
                    batch=label,
                    p2=True,
                    support=False,
                    unit=unit,
                    contract=contract,
                    case_spec=case,
                    overload=(row["peak_n"] or 0) > case.get("limit_n", 15),
                )
                result.append(row)
            result[0]["wall_seconds"] = time.monotonic() - clock
            for row in result:
                append(self.root / "episodes.jsonl", row)
            self.exp.ledger.settle(sum(r["steps"] for r in result))
            self.used.add(label)
            self.by_batch[label] = result
            print(label, metrics(result), flush=True)
        if unit:
            c = self.costs.setdefault(
                unit, dict(calls=0, steps=0, teacher=0, wall_seconds=0.0, samples=0)
            )
            c["calls"] += 1
            c["steps"] += sum(r["steps"] for r in result)
            c["teacher"] += sum(r["teacher_steps"] for r in result)
            c["wall_seconds"] += result[0]["wall_seconds"]
            c["samples"] += sum((r["steps"] + 9) // 10 for r in result)
        return result

    def physical(
        self,
        split,
        arm,
        cases,
        run,
        make,
        *,
        unit=None,
        labels=False,
        student=None,
        final=False,
    ):
        def simulate(c):
            actor = make() if make else None
            with actor if isinstance(actor, Cold) else nullcontext(actor):
                r = run(
                    c["layout"],
                    actor,
                    teacher=actor is None,
                    dagger=labels and actor is not None,
                )
                if isinstance(actor, Cold):
                    r["retrieval"] = actor.first
                elif hasattr(actor, "retrieval"):
                    r["retrieval"] = actor.retrieval
                return r

        if not make and not labels:
            raise PermissionError("undeclared teacher")
        return self.batch(
            split,
            arm,
            cases,
            simulate,
            unit=unit,
            teacher=labels,
            student=student,
            final=final,
        )


class Trial:
    def __init__(self, batches, unit, train, validation, run, wrap=lambda f: f):
        self.b = batches
        self.unit = unit
        self.train = train
        self.validation = validation
        self.run = run
        self.wrap = wrap

    def left(self):
        return self.b.left(self.unit)

    def log(self, event):
        self.b.exp.log(self.unit, **event)

    def __call__(self, tag, student, n, *, labels=False, validate=False):
        cases = (
            self.validation if validate else self.train[4:] if labels else self.train
        )[:n]
        if len(cases) != n:
            raise ValueError("insufficient samples")
        make = self.wrap(lambda: Controller(**student)) if student else None
        split = self.unit + ("-valid" if validate else "-train")
        result = self.b.physical(
            split,
            tag,
            cases,
            self.run,
            make,
            unit=self.unit,
            labels=labels,
            student=student,
        )
        keys = ["obs", "action"] + (["label"] if labels else [])
        traces = []
        for row in result:
            path = self.b.root / row["trace"]
            if sha(path) != row["trace_sha256"]:
                raise PermissionError("support trace changed")
            traces.append([{k: r[k] for k in keys} for r in read(path)])
        return metrics(result), traces
