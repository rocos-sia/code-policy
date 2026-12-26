"""Single-turn Codex proposals with a fresh workspace and an auditable JSONL stream."""

from __future__ import annotations

import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Proposal:
    text: str
    usage: dict[str, int]
    latency_s: float
    leakage_detected: bool = False
    error: str | None = None
    events: list[dict] = field(default_factory=list)


_REPO = str(Path(__file__).resolve().parents[2])
_DISABLED = (
    "shell_tool",
    "shell_snapshot",
    "shell_snapshot_v2",
    "unified_exec",
    "apps",
    "plugins",
    "hooks",
    "memories",
    "multi_agent",
    "view_image",
    "image_generation",
    "browser_use",
    "computer_use",
)
_SAFE_EVENTS = {
    "thread.started",
    "turn.started",
    "turn.completed",
    "turn.failed",
    "error",
    "warning",
    "usage",
    "item.started",
    "item.updated",
    "item.completed",
}
_SAFE_ITEMS = {"agent_message", "reasoning"}
_SAFE_TYPES = _SAFE_EVENTS | _SAFE_ITEMS | {""}
_KEYS = ("CODEX_API_KEY", "OPENAI_API_KEY")
_SECRET = re.compile(r"(?i)\b(?:sk-[\w-]{8,}|bearer\s+[\w.~-]+)")


def _environment(root: Path) -> dict[str, str]:
    # Use an allowlist. In particular, never pass PWD, PYTHONPATH, inherited
    # session IDs, Git configuration, other Codex settings or search paths.
    home = root / "home"
    codex_home = home / ".codex"
    codex_home.mkdir(parents=True)
    tmp = root / "tmp"
    tmp.mkdir()
    env = {
        "PATH": os.defpath,
        "HOME": str(home),
        "CODEX_HOME": str(codex_home),
        "TMPDIR": str(tmp),
        "LANG": "C.UTF-8",
    }
    for key in (*_KEYS, "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    if "CODEX_API_KEY" not in env:
        # Reuse only local CLI login. Do not copy credentials into the workspace.
        auth = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "auth.json"
        if auth.is_file():
            (codex_home / "auth.json").symlink_to(auth.absolute())
    return env


def _redact(value):
    if isinstance(value, dict):
        return {
            k: "[redacted]"
            if k.lower()
            in {
                "authorization",
                "access_token",
                "refresh_token",
                "id_token",
                "api_key",
                "openai_api_key",
                "codex_api_key",
            }
            else _redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact(v) for v in value]
    if isinstance(value, str):
        for key in _KEYS:
            if os.environ.get(key):
                value = value.replace(os.environ[key], "[redacted]")
        value = re.sub(r"(?<=://)[^/@\s]+@", "[redacted]@", value)
        return _SECRET.sub("[redacted]", value)
    return value


def _counts(raw: dict) -> dict[str, int]:
    # Cached input and reasoning are already included in input and output.
    usage = {k: raw[k] for k in ("input_tokens", "output_tokens")}
    usage["cached_input_tokens"] = raw.get(
        "cached_input_tokens", (raw.get("input_tokens_details") or {}).get("cached_tokens", 0)
    )
    reasoning = raw.get("reasoning_tokens", raw.get("reasoning_output_tokens"))
    if reasoning is None:
        reasoning = (raw.get("output_tokens_details") or {}).get("reasoning_tokens")
    if reasoning is not None:
        usage["reasoning_tokens"] = reasoning
    usage["total_tokens"] = raw.get("total_tokens", usage["input_tokens"] + usage["output_tokens"])
    if any(type(n) is not int or n < 0 for n in usage.values()):
        raise ValueError("invalid token count")
    return usage


def _has_tool(value) -> bool:
    """Reject tool invocations even when nested or missing an absolute path."""
    if isinstance(value, list):
        return any(_has_tool(v) for v in value)
    if isinstance(value, dict):
        return (
            str(value.get("type", "")) not in _SAFE_TYPES
            or bool(value.keys() & {"command", "tool", "tool_call", "tool_calls", "path", "file_path"})
            or any(_has_tool(v) for v in value.values())
        )
    return isinstance(value, str) and _REPO in value


class _Audit:
    def __init__(self):
        self.result = Proposal("", {}, 0.0)
        self.completed = False
        self.terminal_usage = False

    def fail(self, reason: str):
        if not self.result.error:
            self.result.error = reason

    def record(self, line: bytes, *, stderr: bool = False):
        if not line.strip():
            return
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError
            # Non-finite values and lone surrogates cannot be written to an audit report.
            json.dumps(event, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, UnicodeError):
            # Plain diagnostic messages on stderr are not JSONL events.
            if stderr and not line.lstrip().startswith(b"{"):
                return
            event = {"type": "invalid_jsonl", "raw": line.decode(errors="replace")}
            self.result.events.append(_redact(event))
            self.fail("invalid Codex JSONL")
            return

        event = _redact(event)
        self.result.events.append(event)
        kind = str(event.get("type", ""))
        item = event.get("item", {})
        if not isinstance(item, dict):
            self.fail("invalid Codex item")
            item = {}
        item_type = str(item.get("type", ""))
        if _has_tool(event) or (kind.startswith("item.") and item_type not in _SAFE_ITEMS):
            self.result.leakage_detected = True
            self.fail("disallowed Codex tool or repository access")
        if kind not in _SAFE_EVENTS:
            self.fail("unknown Codex event")
        elif kind in {"turn.failed", "error"}:
            self.fail(f"Codex {kind}")
        elif kind == "item.completed" and item_type == "agent_message":
            if isinstance(item.get("text"), str):
                self.result.text = item["text"]
            else:
                self.fail("invalid Codex message")

        # One exec corresponds to one turn. A terminal usage snapshot replaces
        # intermediate snapshots and is never added to them.
        raw = event.get("usage", event if kind == "usage" else None)
        if raw is not None and not self.terminal_usage:
            try:
                self.result.usage = _counts(raw)
                self.terminal_usage = kind == "turn.completed"
            except (KeyError, TypeError, ValueError, AttributeError):
                self.fail("invalid Codex token usage")
        if kind == "turn.completed":
            self.completed = True

    def finish(self) -> Proposal:
        if not self.completed:
            self.fail("missing turn.completed")
        if not self.result.usage:
            self.fail("missing Codex token usage")
        if not self.result.text.strip():
            self.fail("missing Codex response")
        return self.result


def _stop(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


@dataclass
class IsolatedCodexProposer:
    model: str = "gpt-6.3-astra"
    reasoning_effort: str = "high"
    fast: bool = False
    timeout_s: float = 600
    codex_bin: str = "codex"
    name = "codex"

    def _command(self, work: Path) -> list[str]:
        binary = shutil.which(self.codex_bin)
        if binary is None:
            raise FileNotFoundError(self.codex_bin)
        cmd = [
            os.path.abspath(binary),
            "exec",
            "-C",
            str(work),
            "--ignore-user-config",
            "--ignore-rules",
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-c",
            'approval_policy="never"',
            "-m",
            self.model,
            "-c",
            f"model_reasoning_effort={json.dumps(self.reasoning_effort)}",
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            'web_search="disabled"',
            "-c",
            'shell_environment_policy.inherit="none"',
            "-c",
            "suppress_unstable_features_warning=true",
            "-c",
            "features.respect_system_proxy=true",
            "--enable",
            "skip_host_skill_discovery",
        ]
        for feature in _DISABLED:
            cmd.extend(["--disable", feature])
        if self.fast:
            cmd.extend(["-c", 'service_tier="fast"'])
        return [*cmd, "--json", "-"]

    def propose(self, system_prompt: str, user_prompt: str) -> Proposal:
        start = time.monotonic()
        audit = _Audit()
        try:
            # Ignore an inherited TMPDIR that might point into the repository.
            with tempfile.TemporaryDirectory(dir="/tmp", prefix="exp1-") as temp:
                root = Path(temp)
                work = root / "work"
                work.mkdir()
                env = _environment(root)
                prompt = f"{system_prompt}\n\n{user_prompt}".encode()
                # Anonymous stdin avoids a blocked write if the CLI fails before
                # it reads a long prompt. Both output streams are audited live.
                with tempfile.TemporaryFile(dir=temp) as stdin:
                    stdin.write(prompt)
                    stdin.seek(0)
                    with subprocess.Popen(
                        self._command(work),
                        cwd=work,
                        env=env,
                        start_new_session=True,
                        stdin=stdin,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    ) as process:
                        self._monitor(process, audit)
                    if process.returncode:
                        audit.fail(f"Codex exited with status {process.returncode}")
        except Exception as exc:
            audit.fail(f"Codex failed ({type(exc).__name__})")
        audit.result.latency_s = time.monotonic() - start
        return audit.finish()

    def _monitor(self, process, audit: _Audit):
        deadline = time.monotonic() + self.timeout_s
        with selectors.DefaultSelector() as streams:
            for pipe in (process.stdout, process.stderr):
                streams.register(pipe, selectors.EVENT_READ, bytearray())
            try:
                while streams.get_map():
                    remaining = deadline - time.monotonic()
                    ready = streams.select(remaining) if remaining > 0 else []
                    if not ready:
                        raise subprocess.TimeoutExpired(process.args, self.timeout_s)
                    for key, _ in ready:
                        chunk = os.read(key.fd, 65536)
                        lines = (key.data + chunk).split(b"\n")
                        if chunk:
                            key.data[:] = lines.pop()  # possibly partial UTF-8 or JSON
                        else:
                            streams.unregister(key.fd)
                        for line in lines:
                            audit.record(bytes(line), stderr=key.fileobj is process.stderr)
                            if audit.result.leakage_detected:
                                _stop(process)
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                audit.fail(f"Codex timed out after {self.timeout_s}s")
                _stop(process)
                for key in streams.get_map().values():
                    audit.record(bytes(key.data), stderr=key.fileobj is process.stderr)
            finally:
                if process.poll() is None:
                    _stop(process)
