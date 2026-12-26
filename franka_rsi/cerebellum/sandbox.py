"""Persistent, process-isolated execution of generated CerebellumPolicy code."""

from __future__ import annotations

import ast
import math
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
import subprocess
import sys
import threading
import time
import weakref

from franka_rsi.agent.sandbox import (
    FORBIDDEN_ATTR_PREFIXES,
    FORBIDDEN_CALLS,
    MAX_MESSAGE_BYTES,
    _recv_json,
    _restrict_worker,
    _safe_builtins,
    _send_json,
)

from .protocol import BrainDirective, CerebellumObs, CerebellumStep


_FORBIDDEN = FORBIDDEN_CALLS | {
    "os",
    "sys",
    "subprocess",
    "socket",
    "format",
    "format_map",
    "CerebellumPolicy",
}
_MATH = {name for name in dir(math) if not name.startswith("_")}
_METHODS = {
    "get",
    "items",
    "keys",
    "values",
    "copy",
    "update",
    "setdefault",
    "append",
    "extend",
    "clear",
    "pop",
    "count",
    "index",
    "sort",
    "reverse",
}
_NODES = (
    ast.Module,
    ast.Import,
    ast.ImportFrom,
    ast.alias,
    ast.ClassDef,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.Raise,
    ast.Assign,
    ast.AnnAssign,
    ast.AugAssign,
    ast.If,
    ast.For,
    ast.While,
    ast.Expr,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.keyword,
    ast.Name,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Load,
    ast.Store,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)


def _literal_statement(node: ast.stmt) -> bool:
    if isinstance(node, ast.Expr):
        return isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
    return (
        isinstance(node, ast.Assign)
        and all(isinstance(target, ast.Name) for target in node.targets)
        and isinstance(node.value, ast.Constant)
    )


def validate_policy_code(code: str) -> list[str]:
    """Check the policy interface and the small Python subset available to a policy."""
    if not isinstance(code, str) or len(code) > MAX_MESSAGE_BYTES:
        return ["Invalid or oversized policy source"]
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        return [f"syntax_error: {exc}"]

    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    if len(classes) != 1 or classes[0].name != "CerebellumPolicy":
        return ["Expected one CerebellumPolicy class"]
    policy = classes[0]
    errors = []
    # Keep method objects bound to the policy. Only that receiver can access
    # arbitrary public attributes, and it must never be rebound to another object.
    for node in tree.body:
        if (
            node is not policy
            and not isinstance(node, (ast.Import, ast.ImportFrom))
            and not _literal_statement(node)
        ):
            errors.append("Only math imports, constants and the policy class are allowed at module scope")
    functions = {node for node in policy.body if isinstance(node, ast.FunctionDef)}
    if any(node not in functions and not _literal_statement(node) for node in policy.body):
        errors.append("Only methods and constants are allowed in the policy class")
    methods = {node.name: node for node in functions}
    if len(methods) != len(functions):
        errors.append("Duplicate policy method")
    for name, arity in (("reset", 2), ("tick", 2), ("__init__", 1)):
        if name == "__init__" and name not in methods:
            continue
        if name not in methods or len(methods[name].args.args) != arity:
            errors.append(f"Invalid or missing CerebellumPolicy.{name}")

    for node in ast.walk(tree):
        if not isinstance(node, _NODES):
            errors.append(f"Forbidden syntax: {type(node).__name__}")
        elif isinstance(node, ast.ClassDef):
            if node is not policy or node.bases or node.keywords or node.decorator_list:
                errors.append("Forbidden policy class definition")
        elif isinstance(node, ast.FunctionDef):
            args = node.args
            if (
                node not in functions
                or node.decorator_list
                or node.name in _FORBIDDEN
                or (node.name.startswith("_") and node.name != "__init__")
                or not args.args
                or args.args[0].arg != "self"
                or args.posonlyargs
                or args.vararg
                or args.kwarg
                or args.kwonlyargs
                or any(not isinstance(default, ast.Constant) for default in args.defaults)
            ):
                errors.append(f"Forbidden function: {node.name}")
        elif isinstance(node, ast.Import):
            if any(alias.name != "math" for alias in node.names):
                errors.append("Only import math is allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module != "math" or any(a.name not in _MATH for a in node.names):
                errors.append("Only public math symbols may be imported")
        elif isinstance(node, (ast.Name, ast.arg, ast.alias)):
            if isinstance(node, ast.Name):
                name = node.id
            elif isinstance(node, ast.arg):
                name = node.arg
            else:
                name = node.asname or node.name
            rebinds_self = name == "self" and (
                isinstance(node, ast.alias) or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            )
            if name.startswith("__") or name in _FORBIDDEN or rebinds_self:
                errors.append(f"Forbidden name: {name}")
        elif isinstance(node, ast.Attribute):
            own = isinstance(node.value, ast.Name) and node.value.id == "self"
            if (
                node.attr.startswith("_")
                or node.attr in FORBIDDEN_ATTR_PREFIXES
                or node.attr in _FORBIDDEN
                or not (own or node.attr in _METHODS or node.attr in _MATH)
                or (not own and isinstance(node.ctx, ast.Store))
            ):
                errors.append(f"Forbidden attribute: {node.attr}")
        elif isinstance(node, ast.Call) and not isinstance(node.func, (ast.Name, ast.Attribute)):
            errors.append("Forbidden indirect call")
    return errors


def _math_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name != "math":
        raise ImportError("Only math is available")
    return math


def _worker(fd: int) -> None:
    with Connection(fd) as conn:
        try:
            builtins = _safe_builtins()
            builtins["__import__"] = _math_import
            ns = {"__builtins__": builtins, "__name__": "sandbox_policy"}
            _restrict_worker()
            _send_json(conn, {"result": None})
            code = _recv_json(conn)["code"]
            exec(compile(code, "<cerebellum>", "exec"), ns, ns)  # noqa: S102
            policy = ns["CerebellumPolicy"]()
            _send_json(conn, {"result": None})
            while True:
                request = _recv_json(conn)
                if set(request) == {"reset"}:
                    result = policy.reset(request["reset"])
                elif set(request) == {"tick"}:
                    result = policy.tick(request["tick"])
                else:
                    raise ValueError("Invalid policy request")
                _send_json(conn, {"result": result})
        except EOFError:
            return
        except Exception as exc:
            _send_json(conn, {"error": f"{type(exc).__name__}: {str(exc)[:512]}"})


def _reap(proc: subprocess.Popen, conn: Connection) -> None:
    try:
        conn.close()
    finally:
        proc.kill()
        proc.wait()


class CerebellumSandbox:
    """Own one policy instance until close or the first failed exchange."""

    def __init__(self, code: str, *, timeout_s: float = 0.25):
        if type(timeout_s) not in (int, float) or not 0 < timeout_s <= threading.TIMEOUT_MAX:
            raise ValueError("Invalid policy timeout")
        errors = validate_policy_code(code)
        if errors:
            raise ValueError("; ".join(errors))
        self._timeout = float(timeout_s)
        self._conn, child = Pipe(duplex=True)
        # A fresh interpreter inherits only the pipe and stdio redirected to /dev/null.
        # Pass the project root explicitly because isolated mode ignores PYTHONPATH.
        bootstrap = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from franka_rsi.cerebellum.sandbox import _worker; _worker(int(sys.argv[2]))"
        )
        try:
            with child:
                self._proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        "-c",
                        bootstrap,
                        str(Path(__file__).resolve().parents[2]),
                        str(child.fileno()),
                    ],
                    pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                )
        except BaseException:
            self._conn.close()
            raise
        self._cleanup = weakref.finalize(self, _reap, self._proc, self._conn)
        # Allow trusted library imports to finish before timing any generated code.
        self._exchange("ready")
        self._exchange("code", code)

    @property
    def pid(self) -> int:
        return self._proc.pid

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    def close(self) -> None:
        self._cleanup()

    def __enter__(self) -> CerebellumSandbox:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _exchange(self, op: str, value=None) -> CerebellumStep | None:
        timeout = 10.0 if op == "ready" else self._timeout
        deadline = time.monotonic() + timeout
        # poll() only guarantees a readable header. Kill the peer to interrupt even
        # a blocked send or a partial length-prefixed response.
        watchdog = threading.Timer(timeout, self._proc.kill)
        watchdog.daemon = True
        try:
            watchdog.start()
            try:
                if op != "ready":
                    _send_json(self._conn, {op: value})
                reply = _recv_json(self._conn)
            finally:
                watchdog.cancel()
                watchdog.join()
            if time.monotonic() >= deadline:
                raise TimeoutError
            if set(reply) == {"error"}:
                raise ValueError(reply["error"])
            if set(reply) != {"result"}:
                raise ValueError("Invalid policy reply")
            if op == "tick":
                if not isinstance(reply["result"], dict):
                    raise ValueError("Policy tick must return a JSON object")
                return CerebellumStep.from_dict(reply["result"])
            if reply["result"] is not None:
                raise ValueError(f"Unexpected result for {op}")
            return None
        except BaseException as exc:
            expired = time.monotonic() >= deadline
            self.close()
            if not isinstance(exc, Exception):
                raise
            if expired:
                raise TimeoutError(f"Policy {op} timed out after {timeout:g}s") from exc
            raise ValueError(f"Policy {op} failed: {exc}") from exc

    def reset(self, directive: BrainDirective) -> None:
        if type(directive) is not BrainDirective:
            self.close()
            raise ValueError("Expected a BrainDirective")
        self._exchange("reset", directive.to_dict())

    def tick(self, obs: CerebellumObs) -> CerebellumStep:
        if type(obs) is not CerebellumObs:
            self.close()
            raise ValueError("Expected a CerebellumObs")
        step = self._exchange("tick", obs.to_dict())
        assert step is not None
        return step
