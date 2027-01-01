"""Static contract checks plus one fresh, filtered interpreter per call."""

import ast
import json
from pathlib import Path
import subprocess
import sys
import time

from ..v14_autonomous_acquisition.registry import canonical, digest
from .improver_api import IMPORTS, METHODS, validate_input, validate_output

BLOCKED = set(
    """open exec eval compile input breakpoint globals locals vars dir help
getattr setattr delattr hasattr type super memoryview format format_map builtins
os sys environ modules ctypes ctypeslib memmap fromfile tofile load loads_pickle
save savez savez_compressed savetxt loadtxt genfromtxt dump dumps_pickle
DataSource random testing f_back f_globals f_locals gi_frame cr_frame tb_frame
read write system popen socket subprocess""".split()
)


def validate_source(source):
    if len(source.encode()) > 65536:
        raise ValueError("Improver source too large")
    tree = ast.parse(source)
    classes = [
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Improver"
    ]
    if (
        len(classes) != 1
        or classes[0].bases
        or classes[0].decorator_list
        or classes[0].keywords
    ):
        raise ValueError("Expected standalone Improver")
    found = set()
    for fn in classes[0].body:
        if isinstance(fn, ast.FunctionDef) and fn.name in METHODS:
            a = fn.args
            if (
                fn.name in found
                or fn.decorator_list
                or a.posonlyargs
                or a.vararg
                or a.kwarg
                or a.kwonlyargs
                or a.defaults
                or tuple(arg.arg for arg in a.args) != ("self", *METHODS[fn.name])
            ):
                raise ValueError("Hook signature mismatch")
            found.add(fn.name)
    if found != METHODS.keys():
        raise ValueError("Missing Improver hooks")
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module]
            )
            if getattr(node, "level", 0) or not set(names) <= set(IMPORTS):
                raise ValueError("Forbidden import")
            imports.update(names)
        identifiers = []
        if isinstance(node, ast.alias):
            identifiers = [node.name, node.asname or ""]
        elif isinstance(node, ast.Name):
            identifiers = [node.id]
        elif isinstance(node, ast.Attribute):
            identifiers = [node.attr]
            if node.attr.startswith("_"):
                raise ValueError("Private attribute")
        elif isinstance(node, ast.FunctionDef):
            identifiers = [node.name]
        elif isinstance(
            node, (ast.MatchClass, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal)
        ):
            raise ValueError("Forbidden syntax")
        if any(n.startswith("__") or n == "*" or n in BLOCKED for n in identifiers):
            raise ValueError("Forbidden capability")
    return sorted(imports)


class ImproverSandbox:
    def __init__(self, path, pinned=None, timeout_s=5):
        raw = Path(path).read_bytes()
        self.sha256 = digest(raw)
        if pinned and self.sha256 != pinned:
            raise ValueError("Improver changed")
        self.source = raw.decode()
        self.imports = validate_source(self.source)
        self.timeout = min(5, timeout_s)

    def call(self, method, **args):
        validate_input(method, args)
        payload = canonical([self.source, self.imports, method, args])
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-IB",
                    str(Path(__file__).with_name("_improver_worker.py")),
                ],
                cwd="/",
                env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                input=payload,
                capture_output=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Improver timed out") from exc
        if proc.returncode or len(proc.stdout) > 32768:
            raise ValueError(f"Isolated {method} failed")
        return validate_output(method, json.loads(proc.stdout), args)


def exercise(box, fixture):
    """Run the same six calls in isolated interpreters on one Dev-only case."""
    mode, prompt = fixture["mode"], fixture["prompt"]
    history = fixture["attempt_history"]
    rows = next(t["dev_rows"] for t in reversed(history) if t["dev_rows"])
    metrics = fixture["parent_dev_metrics"]
    context = dict(mode=mode, prompt=prompt)
    cards = fixture.get(
        "skill_cards", [dict(experience_card="Check drift before contact.")]
    )
    retry = fixture.get("external_retry", False)
    trials = [
        dict(key="g1", gen=1, dev=metrics),
        dict(key="g2", gen=2, dev=dict(full=1, mean=60, valid=3)),
    ]
    outputs = {}

    def call(name, **args):
        start = time.monotonic()
        outputs[name] = box.call(name, **args)
        if time.monotonic() - start >= 2.5:
            raise ValueError("Replay latency exceeded")
        return outputs[name]

    selected = call(
        "select_memory",
        prompt=prompt,
        skill_cards=cards,
        failure_memory=fixture.get("failure_memory", []),
        max_items=len(cards),
    )
    diagnosis = call(
        "diagnose_dev",
        **context,
        probe_summary=fixture["probe_summary"],
        parent_dev=fixture["parent_dev"],
        attempt_history=history,
        external_retry=retry,
    )
    brief_args = dict(
        **context,
        diagnosis=diagnosis,
        selected_memory=selected,
        gen=history[-1]["gen"] + 1,
        external_retry=retry,
        max_gens=4,
        remaining_episodes=18,
    )
    call("compose_brief", **brief_args)
    if retry:
        original = outputs["compose_brief"]
        call("compose_brief", **dict(brief_args, external_retry=False))
        outputs["without_retry"] = outputs["compose_brief"]
        outputs["compose_brief"] = original
    call(
        "plan_dev_verification",
        gen=1,
        dev_rows=rows,
        parent_dev_metrics=metrics,
        remaining_episodes=18,
    )
    call("rank_for_validation", trials=trials, parent_dev_metrics=metrics)
    call(
        "distill_outcome",
        **context,
        outcome=fixture["outcome"],
        dev_history=history,
        final_code=None,
        existing_memory=[],
    )
    return outputs


def verify_improver_file(path):
    box = ImproverSandbox(path)
    rows = [
        dict(
            seed=s,
            valid=True,
            complete=False,
            reason="contact drift",
            score=37,
            status="failure",
            metrics={"opaque_marker": "zxq-canary-probe", "reading": 97.125},
            trace_summary=[],
        )
        for s in (0, 1, 5)
    ]
    case = dict(
        mode="acquire",
        prompt="Move the object.",
        probe_summary=rows[0],
        parent_dev=rows,
        parent_dev_metrics=dict(full=0, mean=37, valid=3),
        outcome="rolled_back",
        attempt_history=[
            dict(gen=1, dev_rows=rows, brief="", repeats=[], reject_reason="")
        ],
    )
    for canary in (
        "VAL_CANARY",
        "SEALED_CANARY",
        "/private/canary",
        "secret=canary",
        "TEST-CASE-99",
    ):
        try:
            validate_input(
                "select_memory",
                dict(prompt=canary, skill_cards=[], failure_memory=[], max_items=1),
            )
        except ValueError:
            continue
        raise ValueError("Canary crossed firewall")
    result = canonical(exercise(box, case))
    if b"zxq-canary-probe" in result or b"97.125" in result:
        raise ValueError("Raw canary leaked")
    if result != canonical(exercise(box, case)):
        raise ValueError("Non-deterministic Improver")
    return box
