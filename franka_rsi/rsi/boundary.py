"""Preflight checks for trusted RSI writers. These checks never execute a proposal.

The host must keep the checkout stable between validation and the actual write.
Source checks complement process isolation and the host's data-access policy.
"""

from __future__ import annotations

import ast
import hashlib
import math
import operator
import os
import re
import stat
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from franka_rsi.cerebellum import sandbox

from .contracts import EvolutionTier


T0_IMMUTABLE_PATHS = (
    "franka_rsi/__init__.py",
    "franka_rsi/main.py",
    "franka_rsi/core/__init__.py",
    "franka_rsi/core/frames.py",
    "franka_rsi/core/robot_env.py",
    "franka_rsi/core/types.py",
    "franka_rsi/adapters/__init__.py",
    "franka_rsi/adapters/ultra_lavira_env.py",
    "franka_rsi/adapters/pin_ik_solver.py",
    "franka_rsi/sim/__init__.py",
    "franka_rsi/sim/mujoco_env.py",
    "franka_rsi/sim/pick_parcel_env.py",
    "franka_rsi/sim/peg_in_hole_env.py",
    "franka_rsi/sim/evaluator.py",
    "franka_rsi/cerebellum/__init__.py",
    "franka_rsi/cerebellum/protocol.py",
    "franka_rsi/cerebellum/clock.py",
    "franka_rsi/cerebellum/sandbox.py",
    "franka_rsi/cerebellum/cross_timing_rsi.py",
    "franka_rsi/agent/__init__.py",
    "franka_rsi/agent/sandbox.py",
    "franka_rsi/agent/evolution_loop.py",
    "franka_rsi/agent/llm_client.py",
    "franka_rsi/evolution/__init__.py",
    "franka_rsi/evolution/discrepancy_gate.py",
    "franka_rsi/evolution/regression_gate.py",
    "franka_rsi/evolution/episode_manager.py",
    "franka_rsi/evolution/version_manager.py",
    "franka_rsi/rsi/__init__.py",
    "franka_rsi/rsi/contracts.py",
    "franka_rsi/rsi/toolbox.py",
    "franka_rsi/rsi/peg_in_hole_tools.py",
    "franka_rsi/rsi/boundary.py",
    "franka_rsi/rsi/exp1_codex.py",
    "franka_rsi/rsi/exp1_discovery.py",
    "franka_rsi/rsi/exp1_policy.py",
    "franka_rsi/rsi/exp1_report.py",
    "franka_rsi/rsi/hidden_fault_suite.py",
    "franka_rsi/rsi/dynamic_tools.py",
    "franka_rsi/rsi/contact_tools.py",
    "franka_rsi/rsi/tool_executor.py",
    "franka_rsi/rsi/improver_sandbox.py",
    "franka_rsi/rsi/meta_rsi.py",
    "franka_rsi/rsi/body_memory.py",
    "franka_rsi/rsi/compositional_assembly.py",
    "franka_rsi/rsi/vision_tasks.py",
    "franka_rsi/rsi/vision_rsi_loop.py",
    "franka_rsi/rsi/vision_report.py",
    "franka_rsi/rsi/task_registry.py",
    "franka_rsi/rsi/ruabench_bridge.py",
    "franka_rsi/rsi/ruabench_snapshot.json",
    "franka_rsi/rsi/l5_policies.json",
    "franka_rsi/rsi/scene_generator.py",
    "franka_rsi/rsi/solvability.py",
    "franka_rsi/rsi/capability_kb.py",
    "franka_rsi/rsi/curriculum.py",
    "franka_rsi/rsi/l5_evolution.py",
    "franka_rsi/rsi/l5_tools.py",
    "franka_rsi/rsi/l5_evaluation.py",
    "franka_rsi/rsi/l5_contact.py",
    "franka_rsi/rsi/l5_report.py",
    "config/",
    "third_party/",
    "skill_library/primitives/",
    "skill_library/skill_registry.db",
)
LEVEL1_MUTABLE_PREFIXES = (
    "franka_rsi/rsi/candidates/",
    "franka_rsi/rsi/models/",
    "franka_rsi/rsi/residuals/",
    "skill_library/branches/",
)
LEVEL2_MUTABLE_PREFIXES = ("franka_rsi/rsi/improvers/", "franka_rsi/rsi/lineage/")
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _check_path(root: Path, relative: Path, *, directory: bool = False) -> bool:
    """Check ancestors before descending. Return False for an absent path."""
    target = root / relative
    path = root
    for part in relative.parts:
        path /= part
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        if directory or path != target:
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"Expected a directory without symlinks: {path}")
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Expected a regular file without links: {path}")
    return True


def assert_write_allowed(
    tier: EvolutionTier | str,
    rel_path: str | Path,
    blind_test_frozen: bool = False,
    *,
    repo_root: str | Path = _REPO_ROOT,
) -> None:
    """Authorize a single repository-relative file at its target tier."""
    if blind_test_frozen is not False:
        raise PermissionError("Writes are frozen during blind testing")
    try:
        prefixes = {
            EvolutionTier.LEVEL1: LEVEL1_MUTABLE_PREFIXES,
            EvolutionTier.LEVEL2: LEVEL2_MUTABLE_PREFIXES,
        }.get(EvolutionTier(tier), ())
        raw = os.fspath(rel_path)
        if (
            type(raw) is not str
            or not raw.startswith(prefixes)
            or any(raw == name or raw.startswith(name.rstrip("/") + "/") for name in T0_IMMUTABLE_PATHS)
            or any(char in raw for char in ("\\", ":", "\x00"))
            or any(part in ("", ".", "..") for part in raw.split("/"))
        ):
            raise ValueError("Path outside the target tier or ambiguous spelling")
        root = Path(repo_root).resolve(strict=True)
        _check_path(root, Path(raw))
    except (TypeError, ValueError, OSError, RuntimeError) as exc:
        raise PermissionError(f"Write denied for {tier!r} at {rel_path!r}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class BoundaryEnforcer:
    """Bind a checkout and a host-owned freeze flag for the entire evaluation."""

    repo_root: Path = _REPO_ROOT
    blind_test_frozen: bool = False

    def __post_init__(self):
        if type(self.blind_test_frozen) is not bool:
            raise ValueError("Expected a boolean freeze flag")
        object.__setattr__(self, "repo_root", Path(self.repo_root).resolve(strict=True))

    def assert_write_allowed(
        self, tier: EvolutionTier | str, rel_path: str | Path, blind_test_frozen: bool = False
    ) -> None:
        assert_write_allowed(
            tier, rel_path, self.blind_test_frozen or blind_test_frozen, repo_root=self.repo_root
        )

    @contextmanager
    def guarded_run(self, expected_hashes: Mapping[str, str]) -> Iterator[None]:
        """Verify a trusted, previously sealed manifest even on exceptional exit."""
        expected = dict(expected_hashes)
        verify_t0_integrity(self.repo_root, expected)
        try:
            yield
        finally:
            verify_t0_integrity(self.repo_root, expected)


def compute_t0_manifest_hashes(repo_root: str | Path) -> dict[str, str]:
    """Hash the installed T0 files, including optional assets present at freeze."""
    hashes = {}
    try:
        root = Path(repo_root).resolve(strict=True)
        pending = [(Path(name), name.endswith("/")) for name in T0_IMMUTABLE_PATHS]
        while pending:
            relative, directory = pending.pop()
            if not _check_path(root, relative, directory=directory):
                continue
            path = root / relative
            if directory:
                for child in path.iterdir():
                    pending.append((relative / child.name, stat.S_ISDIR(child.lstat().st_mode)))
                continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes[relative.as_posix()] = digest.hexdigest()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Cannot read T0 manifest: {exc}") from exc
    if not hashes:
        raise ValueError("Empty T0 manifest")
    return dict(sorted(hashes.items()))


def verify_t0_integrity(repo_root: str | Path, expected_hashes: Mapping[str, str]) -> bool:
    """Reject additions and removals as well as content changes since freeze."""
    if not isinstance(expected_hashes, Mapping) or not expected_hashes:
        raise ValueError("Expected a nonempty T0 manifest")
    actual = compute_t0_manifest_hashes(repo_root)
    for path in actual.keys() | expected_hashes.keys():
        if path not in actual or actual[path] != expected_hashes.get(path):
            raise ValueError(f"T0 integrity mismatch: {path}")
    return True


_IMPROVERS = {
    "experiment_designer": "ExperimentDesigner",
    "credit_assigner": "CreditAssigner",
    "patch_synthesizer": "PatchSynthesizer",
    "memory_consolidator": "MemoryConsolidator",
    "self_improver_policy": "SelfImproverPolicy",
}
_PRIVILEGED = re.compile(r"mujoco|mj[\W_]*data|ground[\W_]*truth|blind[\W_]*test|held[\W_]*out", re.I)
_HELD_OUT_ID = re.compile(r"1g[\W_]*0*(?:3[3-9]|4[0-2])(?!\d)", re.I)
_TASK_ID = re.compile(r"external[\W_]*[0-9]+|auto-[0-9a-f]{20}|(?<![a-z0-9])t(?:ask)?[ _-]*0*[1-7]|case[ _-]*[0-9a-f]{16}", re.I)
_PRIVATE_POLICY_FIELDS = re.compile(
    r"taskid|taskname|caseid|scenarioid|expectedtool|expectedaction|answerkey|oracle|privileged|"
    r"hiddenfault|faulttype|faultname|fixedbias|gripperdelay|missingforce|camerabiasxym|"
    r"beltaccelms2|poserrorxym|clearancem|friction|tiltrad"
)
_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: math.pow,
}


def _numeric_constant(node: ast.AST, constants: dict[ast.AST, float]) -> float | None:
    """Fold literal arithmetic using bounded floats, without executing the proposal."""
    if isinstance(node, ast.Constant):
        if type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node.value, str):
            try:
                return float(node.value)
            except ValueError:
                return None
        if node.value is not None and type(node.value) is not bool:
            raise ValueError("Invalid literal")
    elif isinstance(node, ast.UnaryOp) and node.operand in constants:
        if isinstance(node.op, (ast.UAdd, ast.USub)):
            value = constants[node.operand]
            return -value if isinstance(node.op, ast.USub) else value
    elif isinstance(node, ast.BinOp):
        if type(node.op) not in _ARITHMETIC or any(
            isinstance(v, ast.Constant) and isinstance(v.value, str) for v in (node.left, node.right)
        ):
            raise ValueError("Forbidden operator or string construction")
        if node.left in constants and node.right in constants:
            return _ARITHMETIC[type(node.op)](constants[node.left], constants[node.right])
    return None


def _check_policy_structure(tree: ast.Module, numbers: set[int | float]) -> None:
    """A single stateless method, no executable annotations or other entry points."""
    imports = {n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))}
    classes = [n for n in tree.body if n not in imports]
    if len(classes) != 1 or not isinstance(classes[0], ast.ClassDef):
        raise ValueError("Expected only math imports and one SelfImproverPolicy")
    policy = classes[0]
    if len(policy.body) != 1 or not isinstance(policy.body[0], ast.FunctionDef):
        raise ValueError("Expected only SelfImproverPolicy.next_action")
    method = policy.body[0]
    args = method.args
    if (
        method.name != "next_action"
        or [a.arg for a in args.args] != ["self", "state"]
        or args.posonlyargs
        or args.kwonlyargs
        or args.vararg
        or args.kwarg
        or args.defaults
        or args.args[0].annotation
        or any(
            a is not None and not (isinstance(a, ast.Name) and a.id == "dict")
            for a in (args.args[1].annotation, method.returns)
        )
    ):
        raise ValueError("Expected next_action(self, state: dict) -> dict")

    # Imports themselves and every method name are checked by the shared AST whitelist.
    calls = set(sandbox._safe_builtins())
    modules = set()
    for stmt in imports:
        names = {alias.asname or alias.name for alias in stmt.names}
        if names & {"SelfImproverPolicy", "self", "state", "dict"}:
            raise ValueError("Reserved policy name used as an import alias")
        (modules if isinstance(stmt, ast.Import) else calls).update(names)
    nodes = list(ast.walk(tree))
    local_names = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    if local_names & (calls | modules | {"self", "SelfImproverPolicy"}):
        raise ValueError("Policy cannot rebind imports, builtins or its instance")
    known_names = local_names | calls | modules | {"state"}
    constants: dict[ast.AST, float] = {}
    for node in reversed(nodes):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Import, ast.ImportFrom)):
            if node not in imports and node is not policy and node is not method:
                raise ValueError("Nested definitions and imports are forbidden")
        if isinstance(node, ast.Name) and node.id not in known_names:
            raise ValueError("Only state, local names, basic builtins and math are available")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in calls:
            raise ValueError("Only basic builtins and math calls are allowed")
        if isinstance(node, ast.Attribute):
            math_member = (
                isinstance(node.value, ast.Name) and node.value.id in modules and node.attr in sandbox._MATH
            )
            if not math_member and node.attr not in sandbox._METHODS:
                raise ValueError("Only public math and collection methods are allowed")

        try:
            value = _numeric_constant(node, constants)
        except ArithmeticError as exc:
            raise ValueError("Invalid numeric expression") from exc
        if value is not None:
            if not math.isfinite(value) or any(
                math.isclose(abs(value), abs(x), rel_tol=1e-12) for x in numbers
            ):
                raise ValueError("Forbidden numeric literal")
            constants[node] = value


def validate_self_improver_source(
    module_name: str, source_code: str, forbidden_literals: Iterable[str | int | float] = ()
) -> None:
    """Validate a proposed improver statically. Supply task-specific IDs from the split manifest."""
    if not isinstance(module_name, str):
        raise ValueError("Expected a self-improver name")
    expected = _IMPROVERS.get(module_name, module_name)
    if expected not in _IMPROVERS.values():
        raise ValueError(f"Unknown self-improver: {module_name!r}")
    if type(source_code) is not str or len(source_code.encode("utf-8")) > sandbox.MAX_MESSAGE_BYTES:
        raise ValueError("Invalid or oversized self-improver source")
    try:
        tree = ast.parse(source_code)
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        raise ValueError(f"Invalid self-improver syntax: {exc}") from exc

    literals = (forbidden_literals,) if isinstance(forbidden_literals, str) else tuple(forbidden_literals)
    is_policy = expected == "SelfImproverPolicy"
    if is_policy:
        literals += (0.018, 0.014, 0.18)
    # Policy numbers are compared by value, not substring (e.g. 0.18 vs 0.185).
    words = tuple(str(item).casefold() for item in literals if not is_policy or isinstance(item, str))
    numbers = {item for item in literals if type(item) in (int, float)}

    def check_text(text: str) -> None:
        folded = text.casefold()
        if is_policy and (
            _TASK_ID.search(text) or _PRIVATE_POLICY_FIELDS.search(re.sub("[^a-z0-9]", "", folded))
        ):
            raise ValueError("Private policy field or task identifier")
        if _PRIVILEGED.search(text) or _HELD_OUT_ID.search(text) or any(word in folded for word in words):
            raise ValueError("Privileged reference or forbidden task literal")

    if is_policy:
        check_text(source_code)
        _check_policy_structure(tree, numbers)

    if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body):
        raise ValueError("Expected an improver function or class")
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef)):
            if not sandbox._literal_statement(node):
                raise ValueError("Executable module statement")

    # Visit children first to inspect constant string additions even inside keys.
    strings: dict[ast.AST, str] = {}
    for node in reversed(list(ast.walk(tree))):
        if not isinstance(node, sandbox._NODES):
            raise ValueError(f"Forbidden syntax: {type(node).__name__}")
        if isinstance(node, ast.Import) and any(a.name != "math" for a in node.names):
            raise ValueError("Only import math is allowed")
        if isinstance(node, ast.ImportFrom) and (
            node.level or node.module != "math" or any(a.name not in sandbox._MATH for a in node.names)
        ):
            raise ValueError("Only public math symbols may be imported")
        if isinstance(node, ast.ClassDef) and (
            node.name != expected
            or node.bases
            or node.keywords
            or node.decorator_list
            or any(
                not isinstance(n, ast.FunctionDef) and not sandbox._literal_statement(n) for n in node.body
            )
        ):
            raise ValueError("Forbidden improver class")
        if isinstance(node, ast.FunctionDef):
            defaults = node.args.defaults + node.args.kw_defaults
            if node.decorator_list or any(
                d is not None and not isinstance(d, ast.Constant) for d in defaults
            ):
                raise ValueError("Forbidden function definition")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise ValueError("Forbidden indirect call")
            if isinstance(node.func, ast.Attribute):
                own = isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
                if not own and node.func.attr not in sandbox._METHODS | sandbox._MATH:
                    raise ValueError(f"Forbidden method: {node.func.attr}")

        name = None
        if isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, ast.Attribute):
            name = node.attr
            own = isinstance(node.value, ast.Name) and node.value.id == "self"
            if (
                name.startswith("_")
                or name in sandbox.FORBIDDEN_ATTR_PREFIXES
                or (isinstance(node.ctx, ast.Store) and not own)
            ):
                raise ValueError(f"Forbidden attribute: {name}")
        elif isinstance(node, (ast.arg, ast.keyword)):
            name = node.arg
        elif isinstance(node, ast.alias):
            name = node.asname or node.name
        elif isinstance(node, ast.FunctionDef) and node.name != "__init__":
            name = node.name
        if name:
            check_text(name)
            rebinds_self = name == "self" and (
                isinstance(node, (ast.alias, ast.FunctionDef))
                or isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Store)
            )
            if name.startswith("__") or name in sandbox._FORBIDDEN or rebinds_self:
                raise ValueError(f"Forbidden name: {name}")

        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                strings[node] = node.value
            elif isinstance(node.value, bytes):
                raise ValueError("Byte literals are forbidden")
            elif type(node.value) in (int, float) and node.value in numbers:
                raise ValueError("Forbidden numeric literal")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            if node.left in strings and node.right in strings:
                strings[node] = strings.pop(node.left) + strings.pop(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float):
                if -node.operand.value in numbers:
                    raise ValueError("Forbidden numeric literal")
        if node in strings:
            check_text(strings[node])
