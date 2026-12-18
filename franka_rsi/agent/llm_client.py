"""Dual LLM backend abstraction supporting BOTH:
  1. `OpenAIAPIBackend`: direct OpenAI-compatible API (`openai` SDK, reading `OPENAI_API_KEY`,
     `OPENAI_BASE_URL`, `OPENAI_MODEL`).
  2. `CodexCLIBackend`: local `codex exec` CLI invocation (read-only sandbox, ephemeral session,
     deterministic last-message capture).
  3. `MockLLMBackend`: deterministic scriptable backend for offline CI and unit tests.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable


@dataclass
class LLMResponse:
    text: str
    backend: str
    model: str
    latency_s: float
    usage: dict[str, int] = field(default_factory=dict)
    raw: Any = None


class LLMBackend(ABC):
    """Unified interface for all reasoning/code-generation backends."""

    name: str = "base"

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Generate a completion given system and user prompts."""


def _load_dotenv_into_env() -> None:
    """Load key=value pairs from repo-root `.env` if present (without overriding existing env vars)."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


class OpenAIAPIBackend(LLMBackend):
    """Direct OpenAI-compatible API client (works with OpenAI, DeepSeek, Qwen, vLLM, etc.)."""

    name = "openai_api"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 90.0,
    ):
        _load_dotenv_into_env()
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-6.3-astra")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL") or None
        self.timeout_s = float(timeout_s)
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            if not self.api_key:
                raise RuntimeError("OPENAI_API_KEY is not set (export OPENAI_API_KEY or put it in .env)")
            kw: dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout_s}
            if self.base_url:
                kw["base_url"] = self.base_url
            self._client = OpenAI(**kw)
        return self._client

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        client = self._get_client()
        t0 = time.perf_counter()
        m_low = self.model.lower()
        is_new_token_param = m_low.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
        req: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if is_new_token_param:
            req["max_completion_tokens"] = int(max_tokens)
        else:
            req["max_tokens"] = int(max_tokens)
            req["temperature"] = float(temperature)
        if json_mode:
            req["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**req)
        dt = time.perf_counter() - t0
        text = resp.choices[0].message.content or ""
        usage = {}
        if getattr(resp, "usage", None) is not None:
            usage = {
                "prompt_tokens": int(getattr(resp.usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(resp.usage, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(resp.usage, "total_tokens", 0) or 0),
            }
        return LLMResponse(text=text, backend=self.name, model=self.model, latency_s=dt, usage=usage, raw=resp)


class CodexCLIBackend(LLMBackend):
    """Local `codex exec` CLI backend for heavy coding / offline skill synthesis & refactoring."""

    name = "codex_cli"

    def __init__(
        self,
        *,
        codex_bin: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        fast_mode: bool = False,
        workdir: str | Path | None = None,
        sandbox: str = "read-only",
        timeout_s: float = 180.0,
        ephemeral: bool = True,
    ):
        self.codex_bin = codex_bin or shutil.which("codex") or "codex"
        self.model = model or os.environ.get("CODEX_MODEL") or "gpt-6.3-astra"
        self.reasoning_effort = reasoning_effort.strip().lower() if reasoning_effort else None
        self.fast_mode = bool(fast_mode)
        self.workdir = Path(workdir) if workdir is not None else Path.cwd()
        self.sandbox = str(sandbox)
        self.timeout_s = float(timeout_s)
        self.ephemeral = bool(ephemeral)

    def build_command(self, out_file: Path, prompt: str) -> list[str]:
        cmd = [
            self.codex_bin,
            "exec",
            "--skip-git-repo-check",
            "-C",
            str(self.workdir),
            "-s",
            self.sandbox,
            "-o",
            str(out_file),
        ]
        if self.ephemeral:
            cmd.append("--ephemeral")
        if self.model and self.model != "codex-default":
            cmd.extend(["-m", self.model])
        if self.reasoning_effort:
            cmd.extend(["-c", f'model_reasoning_effort="{self.reasoning_effort}"'])
        tier = "fast" if self.fast_mode else "default"
        cmd.extend(["-c", f'service_tier="{tier}"'])
        cmd.append(prompt)
        return cmd

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        del temperature, max_tokens
        full_prompt = (
            f"[SYSTEM INSTRUCTIONS]\n{system_prompt}\n\n"
            f"[TASK]\n{user_prompt}\n"
            + ("\nReturn ONLY valid JSON without markdown commentary." if json_mode else "")
        )
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="franka_codex_") as td:
            out_file = Path(td) / "last_msg.txt"
            cmd = self.build_command(out_file, full_prompt)
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            dt = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    f"codex exec failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}"
                )
            text = out_file.read_text(encoding="utf-8") if out_file.is_file() else proc.stdout
        return LLMResponse(
            text=text.strip(),
            backend=self.name,
            model=self.model,
            latency_s=dt,
            usage={},
            raw={"returncode": proc.returncode},
        )


class MockLLMBackend(LLMBackend):
    """Deterministic scriptable LLM backend for offline testing and CI verification."""

    name = "mock"

    def __init__(self, handler: Callable[[str, str], str]):
        self._handler = handler
        self.calls: list[dict[str, str]] = []

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        del temperature, max_tokens, json_mode
        t0 = time.perf_counter()
        self.calls.append({"system": system_prompt, "user": user_prompt})
        text = self._handler(system_prompt, user_prompt)
        return LLMResponse(text=text, backend=self.name, model="mock-v1", latency_s=time.perf_counter() - t0)


def extract_python_code(text: str) -> str:
    """Extract the first fenced Python block (or raw code if unfenced)."""
    m = re.search(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip() + "\n"
    m2 = re.search(r"```\s*\n(.*?)```", text, flags=re.S)
    if m2:
        return m2.group(1).strip() + "\n"
    return text.strip() + "\n"


def extract_json_payload(text: str) -> dict[str, Any]:
    """Extract JSON object from raw text or ```json fenced block."""
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.S | re.I)
    raw = m.group(1).strip() if m else text.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    return json.loads(raw)


def create_llm_backend(kind: str = "openai", **kwargs) -> LLMBackend:
    """Factory creating `OpenAIAPIBackend`, `CodexCLIBackend`, or `MockLLMBackend`."""
    k = str(kind).strip().lower()
    if k in ("openai", "openai_api", "api"):
        return OpenAIAPIBackend(**kwargs)
    if k in ("codex", "codex_cli", "cli"):
        return CodexCLIBackend(**kwargs)
    if k == "mock":
        return MockLLMBackend(**kwargs)
    raise ValueError(f"Unsupported LLM backend kind: {kind!r} (expected 'openai' | 'codex' | 'mock')")
