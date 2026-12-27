"""One isolated, stateless tool proposal from a SelfImproverPolicy."""

from __future__ import annotations

from collections.abc import Iterable
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
import subprocess
import sys
import threading
import time

from franka_rsi.cerebellum import sandbox

from .boundary import validate_self_improver_source
from .contracts import _text


def _proposal(value: dict) -> dict[str, str]:
    if type(value) is not dict or value.keys() != {"tool", "rationale"}:
        raise ValueError("Expected a tool and rationale only")
    return {"tool": _text(value["tool"]), "rationale": _text(value["rationale"], 2048)}


def _worker(fd: int) -> None:
    with Connection(fd) as conn:
        builtins = sandbox._safe_builtins()
        builtins["__import__"] = sandbox._math_import
        namespace = {"__builtins__": builtins, "__name__": "sandbox_improver"}
        # The trusted host preflights the source. Apply seccomp and resource limits
        # before receiving any policy code or data, and fail closed on setup errors.
        sandbox._restrict_worker()
        try:
            request = sandbox._recv_json(conn)
            code = compile(request["source"], "<improver>", "exec", dont_inherit=True)
            exec(code, namespace, namespace)  # noqa: S102
            policy = namespace["SelfImproverPolicy"]()
            result = _proposal(policy.next_action(request["state"]))
        except Exception as exc:
            # No state, arbitrary exception text or tracebacks on the return channel.
            sandbox._send_json(conn, {"error": type(exc).__name__})
        else:
            sandbox._send_json(conn, result)


def run_policy(
    source: str,
    state: dict,
    *,
    forbidden_literals: Iterable[str | int | float] = (),
    timeout_s: float = 1.0,
) -> dict[str, str]:
    """Propose one action. The host owns public observations and tool authorization."""
    if type(state) is not dict:
        raise ValueError("Expected a JSON state object")
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= threading.TIMEOUT_MAX:
        raise ValueError("Invalid policy timeout")
    validate_self_improver_source("SelfImproverPolicy", source, forbidden_literals=forbidden_literals)
    # Even an otherwise valid policy could enumerate values instead of naming the ID.
    public = {key: value for key, value in state.items() if key != "task_id"}
    bootstrap = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from franka_rsi.rsi.improver_sandbox import _worker; _worker(int(sys.argv[2]))"
    )
    parent, child = Pipe(duplex=True)
    with parent, child:
        proc = subprocess.Popen(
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
        # Cover startup, blocked writes, and partial frames as well as policy execution.
        deadline = time.monotonic() + timeout_s
        watchdog = threading.Timer(timeout_s, proc.kill)
        watchdog.daemon = True
        try:
            child.close()
            watchdog.start()
            sandbox._send_json(parent, {"source": source, "state": public})
            reply = sandbox._recv_json(parent)
            if time.monotonic() >= deadline:
                raise TimeoutError
        except (EOFError, OSError, TypeError, ValueError, OverflowError, RecursionError) as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Policy timed out after {timeout_s:g}s") from exc
            raise ValueError("Invalid policy state or failed worker") from exc
        finally:
            watchdog.cancel()
            sandbox._reap(proc, parent)
            if watchdog.ident is not None:
                watchdog.join()
    if reply.keys() == {"error"}:
        raise ValueError(f"Policy failed ({reply['error']})")
    return _proposal(reply)
