"""Static contract checks plus one fresh, filtered interpreter per call."""

import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from ..v14_autonomous_acquisition.registry import canonical, digest
from .heuristic_api import IMPORTS, METHODS, validate_input, validate_output

SOURCE_FORBIDDEN = re.compile(
    r"ruabench|isaaclab|omni|pxr|sk-[\w-]{6,}|AKIA[A-Z0-9]{16}|BEGIN [A-Z ]+ KEY"
    r"|/(?:etc|home|tmp|var|usr|opt|root)/|[a-zA-Z]:\\"
    r"|(?<![a-z0-9])(?:[a-z][a-z0-9]*[-_])+(?:[a-z]?\d{2,})(?![a-z0-9])",
    re.I,
)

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
        raise ValueError("HeuristicPolicy source too large")
    try:
        tree = ast.parse(source)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid heuristic syntax") from exc
    classes = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "HeuristicPolicy"
    ]
    if (
        len(classes) != 1
        or classes[0].bases
        or classes[0].decorator_list
        or classes[0].keywords
    ):
        raise ValueError("Expected standalone HeuristicPolicy")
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
        raise ValueError("Missing HeuristicPolicy hooks")
    imports = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and SOURCE_FORBIDDEN.search(node.value)
        ):
            raise ValueError("Forbidden literal")
        if (
            isinstance(node, ast.FunctionDef)
            and not (node.name in METHODS or node.name.startswith("_"))
            and node in classes[0].body
        ):
            raise ValueError("Unexpected public hook")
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
            if node.attr.startswith("__") or (
                node.attr.startswith("_")
                and not (isinstance(node.value, ast.Name) and node.value.id == "self")
            ):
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


class HeuristicSandbox:
    def __init__(self, path, pinned=None, timeout_s=5):
        raw = Path(path).read_bytes()
        self.sha256 = digest(raw)
        if pinned and self.sha256 != pinned:
            raise ValueError("HeuristicPolicy changed")
        self.linear = raw == Path(__file__).with_name("heuristic_u0.py").read_bytes()
        self.source = raw.decode()
        self.imports = validate_source(self.source)
        self.timeout = min(5, timeout_s)

    def call(self, method, **args):
        validate_input(method, args, linear=self.linear)
        start = time.monotonic()
        payload = canonical([self.source, self.imports, method, args])
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-IB",
                    str(Path(__file__).with_name("_heuristic_worker.py")),
                ],
                cwd="/",
                env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                input=payload,
                capture_output=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("HeuristicPolicy timed out") from exc
        if time.monotonic() - start > 2.5:
            raise ValueError("Replay latency exceeded")
        if proc.returncode or len(proc.stdout) > 32768:
            raise ValueError(f"Isolated {method} failed")
        return validate_output(
            method, json.loads(proc.stdout), args, linear=self.linear
        )


def exercise(box, case):
    """Run each decision in a new interpreter, including on an empty archive."""
    rows = case["archive"]
    context = dict(
        mode="acquire",
        archive=rows,
        external_retry=case["external_retry"],
        gen=len(rows) + 1,
        max_gens=4,
    )
    prompt = "Move the object. zxq-canary-probe"
    memory = [{"lesson": "Recheck drift before contact."}]
    results = {}

    def call(name, **args):
        results[name] = box.call(name, **args)
        return results[name]

    cards = case["skill_cards"]
    call(
        "select_memory",
        prompt=prompt,
        skill_cards=cards,
        failure_memory=memory,
        max_items=len(cards),
    )
    selected = call("select_parents", **context)
    call("compose_micro_signal", **context, parent_selection=selected)
    call(
        "check_novelty",
        candidate_stats=case["candidate_stats"],
        archive=rows,
        external_retry=case["external_retry"],
    )
    trials = [
        dict(
            key="g" + str(r["gen"]),
            gen=r["gen"],
            dev={k: r["dev_" + k] for k in ("mean", "full", "valid")},
        )
        for r in rows
        if r["sandbox_passed"]
    ]
    call(
        "rank_for_validation",
        trials=trials or [dict(key="g1", gen=1, dev=dict(full=1, mean=50, valid=3))],
        parent_dev_metrics=dict(full=0, mean=17.125, valid=3),
    )
    call(
        "distill_memory",
        outcome="rolled_back",
        prompt=prompt,
        archive=rows,
        existing_memory=memory,
    )
    if any(marker in canonical(results) for marker in (b"zxq-canary-probe", b"17.125")):
        raise ValueError("Raw canary leaked")
    return results


def deterministic_replay(box, case):
    result = exercise(box, case)
    if canonical(result) != canonical(exercise(box, case)):
        raise ValueError("Non-deterministic heuristic")
    return result


def verify_heuristic_file(path):
    box = HeuristicSandbox(path)
    for marker in (
        "VAL_CANARY",
        "SEALED_CANARY",
        "holdout",
        "/private/canary",
        "secret=canary",
        "TEST-CASE-99",
        "ruabench",
        "isaaclab",
        "omni",
        "pxr",
    ):
        try:
            validate_input(
                "select_memory",
                dict(prompt=marker, skill_cards=[], failure_memory=[], max_items=1),
            )
        except ValueError:
            continue
        raise ValueError("Canary crossed firewall")
    result = deterministic_replay(
        box,
        dict(
            archive=[],
            skill_cards=[dict(experience_card="Watch contact.")],
            external_retry=False,
            candidate_stats=dict(
                external_retry=False,
                exact_ast_duplicate=False,
                max_similarity=0.0,
                nearest_gen=None,
                min_diff_lines=100,
                code_lines=100,
            ),
        ),
    )
    if {"experience_card": "Watch contact."} not in result["select_memory"]:
        raise ValueError("Skill-card retention failed")
    return box
