"""V14.1 model launcher and workspace with optional Dev-only attachments."""

import re
import stat
import subprocess
import tempfile
import time
from pathlib import Path

from ..v14_1_continuous_rsi import brain as previous
from ..v14_autonomous_acquisition.registry import canonical, digest, write_json
from ..v15_meta_rsi.snapshot import EXCLUDED
from .ag_bridge import IPC_ENV, invoke_via_ipc
from .heuristic_api import unsafe, validate_archive, validate_output

MODEL_CONFIG = {"model": "gpt-6.3-astra", "model_reasoning_effort": "high"}
WORKFLOW_BACKEND = {
    "backend": "antigravity_workflow",
    "model": "antigravity-inherit",
    "isolation": "transcript_audited_ephemeral_ws",
}
BrainError = previous.BrainError
BrainResult = previous.BrainResult
v14 = previous.v14


def _prepare(
    ws,
    mode,
    prompt,
    cards,
    probe_dir,
    parent_source,
    parent_dev,
    feedback,
    complement_info=None,
    contrast_diff=None,
    micro_signal="",
    novelty_feedback="",
):
    if (
        EXCLUDED.encode()
        in canonical(
            [
                prompt,
                cards,
                probe_dir if isinstance(probe_dir, dict) else None,
                parent_source,
                parent_dev,
                feedback,
                complement_info,
                contrast_diff,
            ]
        ).upper()
    ):
        raise ValueError("Excluded content")
    request, identity = previous._prepare(
        ws, mode, prompt, cards, probe_dir, parent_source, parent_dev, feedback
    )
    if not any((complement_info, contrast_diff, micro_signal, novelty_feedback)):
        return request, identity
    obs = ws / "observations"
    if complement_info:
        summary = complement_info["summary"]
        if type(summary) is not dict or type(summary.get("gen")) is not int:
            raise ValueError("Invalid complement generation")
        validate_archive([summary], first=summary["gen"])
        if not summary["sandbox_passed"]:
            raise ValueError("Invalid complement")
        folder = obs / "archive_complement"
        write_json(folder / "summary.json", summary).chmod(0o400)
        code = folder / "candidate_skill.py"
        code.write_text(complement_info["source"])
        code.chmod(0o400)
        request += (
            "\nCompare observations/archive_complement/ for complementary behavior.\n"
        )
    if contrast_diff:
        if (
            set(contrast_diff) != {"primary_gen", "contrast_gen", "dev_delta", "diff"}
            or set(contrast_diff["dev_delta"]) != {"0", "1", "5"}
            or any(
                type(v) not in (float, int) or abs(v) > 100
                for v in contrast_diff["dev_delta"].values()
            )
            or any(
                type(contrast_diff[k]) is not int or not 1 <= contrast_diff[k] <= 4
                for k in ("primary_gen", "contrast_gen")
            )
            or contrast_diff["primary_gen"] == contrast_diff["contrast_gen"]
            or type(contrast_diff["diff"]) is not str
            or len(contrast_diff["diff"].splitlines()) > 60
            or unsafe(contrast_diff["diff"])
            or len(canonical(contrast_diff)) + 1 > 4096
        ):
            raise ValueError("Invalid contrast")
        write_json(obs / "contrast_diff.json", contrast_diff).chmod(0o400)
        request += "\nRead observations/contrast_diff.json (contrast minus primary).\n"
    if micro_signal:
        request += (
            "\n" + validate_output("compose_micro_signal", micro_signal, {}) + "\n"
        )
    if novelty_feedback:
        validate_output(
            "check_novelty", dict(accept=False, reason=novelty_feedback), {}
        )
        reason = re.split(
            r"(?<=[.!?。！？])\s+", " ".join(novelty_feedback.split()), maxsplit=1
        )[0]
        request += "\nNovelty retry: " + reason + "\n"
    files = {
        str(p.relative_to(ws)): digest(p.read_bytes())
        for p in ws.rglob("*")
        if p.is_file()
    }
    return request, digest(canonical([MODEL_CONFIG, request, files]))


class CodexBrain(previous.CodexBrain):
    """Dispatch via Antigravity isolated workflow IPC when active, else bwrap Codex."""

    def _invoke(self, ws, request, generation, timeout_s):
        import os

        ipc_dir = os.environ.get(IPC_ENV)
        if ipc_dir:
            return invoke_via_ipc(
                ipc_dir=Path(ipc_dir),
                kind="policy",
                ws=ws,
                request=request,
                outputs=("candidate_skill.py",),
                timeout_s=timeout_s,
            )
        return super()._invoke(ws, request, generation, timeout_s)

    def generate(
        self,
        *,
        run_id,
        generation,
        mode,
        prompt,
        cards,
        output_dir,
        probe_dir=None,
        parent_source=None,
        parent_dev=None,
        feedback=None,
        timeout_s=None,
        complement_info=None,
        contrast_diff=None,
        micro_signal="",
        novelty_feedback="",
    ) -> BrainResult:
        from .freeze import BLIND_BUDGET

        if (
            not re.fullmatch(r"[\w-]{1,128}", run_id)
            or type(generation) is not int
            or generation < 1
        ):
            raise ValueError("Invalid workspace identifier")
        limit = BLIND_BUDGET["max_candidate_wall_s"]
        timeout_s = limit if timeout_s is None else min(timeout_s, limit)
        if timeout_s <= 0:
            raise ValueError("Exhausted generation deadline")
        ws = Path(tempfile.mkdtemp(prefix=f"v15_2_{run_id}_{generation}_", dir="/tmp"))
        output = Path(output_dir)
        output.mkdir(mode=0o700, parents=True, exist_ok=True)
        request, input_digest = _prepare(
            ws,
            mode,
            prompt,
            cards,
            probe_dir,
            parent_source,
            parent_dev,
            feedback,
            complement_info,
            contrast_diff,
            micro_signal,
            novelty_feedback,
        )
        (output / "prompt.txt").write_text(request, encoding="utf-8")
        started = time.monotonic()
        try:
            stdout, stderr, error = self._invoke(ws, request, generation, timeout_s)
        except (OSError, subprocess.SubprocessError) as exc:
            stdout, stderr, error = (
                b"",
                str(exc).encode(),
                "could not launch isolated model",
            )
        (output / "stdout.jsonl").write_bytes(stdout)
        (output / "stderr.log").write_bytes(stderr)
        target = ws / "candidate_skill.py"
        result = BrainResult(
            output / target.name,
            v14._tokens(stdout),
            self._elapsed(generation, started),
            input_digest,
            ws,
            request,
        )
        if not result.tokens and not isinstance(self, MockBrain):
            error = error or "missing token accounting"
        if (
            target.exists()
            and stat.S_ISREG(target.lstat().st_mode)
            and 0 < target.stat().st_size <= 2**20
        ):
            with result.code_path.open("xb") as destination:
                destination.write(target.read_bytes())
        else:
            error = error or "missing or invalid candidate file"
        if result.code_path.exists():
            try:
                source = result.code_path.read_bytes().decode()
                if EXCLUDED in source.upper():
                    error = "missing or invalid candidate file"
            except UnicodeDecodeError:
                error = "missing or invalid candidate file"
        write_json(
            output / "brain.json",
            dict(
                input_digest=input_digest,
                tokens=result.tokens,
                wall_s=result.wall_s,
                error=error,
            ),
        )
        if error:
            raise BrainError(error, result)
        return result


class MockBrain(previous.MockBrain, CodexBrain):
    """Use the real V15.2 workspace with scripted outputs."""
