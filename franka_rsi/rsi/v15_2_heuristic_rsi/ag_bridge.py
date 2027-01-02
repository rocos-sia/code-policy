"""Isolated file-IPC bridge and transcript path firewall for Antigravity workflow agents."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
import uuid

from ..v14_autonomous_acquisition.registry import canonical

IPC_ENV = "RSI_V15_2_AG_IPC_DIR"
ALLOWED_TOOLS = {
    "read_file",
    "write_file",
    "edit_file",
    "run_command",
    "update_focus",
    "finish",
}
FORBIDDEN_CMD = re.compile(
    r"(^|[\s'\"=/])(home|skill_library|franka_rsi|logs|ruabench|isaac|ssh|scp|curl|wget|git)\b"
    r"|192\.168\.|\.\.",
    re.I,
)


def audit_agent_transcript(transcript_path: Path, ws: Path) -> dict:
    """Verify every tool call stayed strictly inside `ws` with no repo/network/sim escape."""
    ws_root = Path(ws).resolve()
    tpath = Path(transcript_path)
    if not tpath.is_file():
        raise ValueError("Missing agent transcript for isolation audit")
    in_tok = out_tok = cache_tok = 0
    models = set()
    calls = 0
    for raw in tpath.read_bytes().splitlines():
        if not raw.strip():
            continue
        step = json.loads(raw)
        if step.get("model"):
            models.add(str(step["model"]))
        in_tok += int(step.get("input_tokens") or 0)
        cache_tok += int(step.get("cache_read_tokens") or 0)
        out_tok += int(step.get("output_tokens") or 0)
        for call in step.get("tool_calls") or []:
            calls += 1
            name = call.get("name")
            args = call.get("args") or {}
            if name not in ALLOWED_TOOLS:
                raise ValueError(f"Transcript firewall: forbidden tool {name!r}")
            if name in {"read_file", "write_file", "edit_file"}:
                raw_p = args.get("Path") or ""
                p = Path(raw_p)
                resolved = (p if p.is_absolute() else (ws_root / p)).resolve()
                if not resolved.is_relative_to(ws_root):
                    raise ValueError(
                        f"Transcript firewall: unauthorized path {raw_p!r}"
                    )
            elif name == "run_command":
                cmd = str(args.get("CommandLine") or "")
                if FORBIDDEN_CMD.search(cmd) or str(ws_root) not in cmd:
                    raise ValueError(
                        f"Transcript firewall: unauthorized command {cmd[:120]!r}"
                    )
    total = in_tok + cache_tok + out_tok
    return dict(
        ok=True,
        tool_calls=calls,
        models=sorted(models),
        input_tokens=in_tok,
        cache_read_tokens=cache_tok,
        output_tokens=out_tok,
        total_tokens=total,
    )


def invoke_via_ipc(
    *,
    ipc_dir: Path,
    kind: str,
    ws: Path,
    request: str,
    outputs: tuple[str, ...],
    timeout_s: float,
) -> tuple[bytes, bytes, str | None]:
    """Submit an isolated workspace request to the active run_workflow daemon and wait."""
    ipc_root = Path(ipc_dir).resolve()
    req_dir = ipc_root / "requests"
    resp_dir = ipc_root / "responses"
    req_dir.mkdir(parents=True, exist_ok=True)
    resp_dir.mkdir(parents=True, exist_ok=True)
    req_id = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:12]}"
    req_path = req_dir / f"{req_id}.json"
    tmp_path = req_dir / f".{req_id}.tmp"
    payload = dict(
        id=req_id,
        kind=kind,
        ws=str(Path(ws).resolve()),
        prompt=request,
        outputs=list(outputs),
        timeout_s=float(timeout_s),
    )
    tmp_path.write_bytes(canonical(payload) + b"\n")
    os.replace(tmp_path, req_path)

    resp_path = resp_dir / f"{req_id}.json"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if resp_path.is_file():
            data = json.loads(resp_path.read_bytes())
            in_plus_cache = int(data.get("input_tokens", 0)) + int(
                data.get("cache_read_tokens", 0)
            )
            out_tok = int(data.get("output_tokens", 0))
            if in_plus_cache == 0 and out_tok == 0 and data.get("total_tokens"):
                in_plus_cache = int(data["total_tokens"])
            event = dict(
                type="turn.completed",
                conversation_id=data.get("conversation_id"),
                audit=data.get("audit"),
                usage=dict(input_tokens=in_plus_cache, output_tokens=out_tok),
            )
            stdout = canonical(event) + b"\n"
            stderr = str(data.get("stderr") or "").encode("utf-8", errors="replace")
            return stdout, stderr, data.get("error")
        time.sleep(0.25)
    try:
        req_path.unlink(missing_ok=True)
    except OSError:
        pass
    return b"", b"IPC workflow timeout", "model timeout"
