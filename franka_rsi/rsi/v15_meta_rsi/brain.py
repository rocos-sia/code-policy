"""V14.1 model launcher and workspace with optional Dev-only attachments."""

from pathlib import Path
import re
import stat
import subprocess
import tempfile
import time

from ..v14_autonomous_acquisition.registry import canonical, digest, write_json
from ..v14_1_continuous_rsi import brain as previous
from .improver_api import validate_output
from .snapshot import EXCLUDED

MODEL_CONFIG = {"model": "gpt-6.3-astra", "model_reasoning_effort": "high"}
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
    diagnosis=None,
    improver_brief="",
):
    if EXCLUDED in canonical([prompt, cards, parent_source, feedback]).decode().upper():
        raise ValueError("Excluded content")
    request, identity = previous._prepare(
        ws, mode, prompt, cards, probe_dir, parent_source, parent_dev, feedback
    )
    if not diagnosis and not improver_brief:
        return request, identity
    if diagnosis:
        validate_output("diagnose_dev", diagnosis, {})
        write_json(ws / "observations/diagnosis.json", diagnosis)
        request += "\nRead observations/diagnosis.json for Dev diagnostics.\n"
    if improver_brief:
        validate_output("compose_brief", improver_brief, {})
        request += "\nAdditional Dev strategy\n" + improver_brief + "\n"
    files = {
        str(p.relative_to(ws)): digest(p.read_bytes())
        for p in ws.rglob("*")
        if p.is_file()
    }
    return request, digest(canonical([MODEL_CONFIG, request, files]))


class CodexBrain(previous.CodexBrain):
    """Inherit the frozen standard-tier bwrap launcher."""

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
        diagnosis=None,
        improver_brief="",
    ) -> BrainResult:
        from .freeze import DEFAULT_BUDGET

        if getattr(self, "directives", None):
            cards, diagnosis, improver_brief = self.directives

        if (
            not re.fullmatch(r"[\w-]{1,128}", run_id)
            or type(generation) is not int
            or generation < 1
        ):
            raise ValueError("Invalid workspace identifier")
        limit = DEFAULT_BUDGET["max_candidate_wall_s"]
        timeout_s = limit if timeout_s is None else min(timeout_s, limit)
        if timeout_s <= 0:
            raise ValueError("Exhausted generation deadline")
        ws = Path(tempfile.mkdtemp(prefix=f"v15_{run_id}_{generation}_", dir="/tmp"))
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
            diagnosis,
            improver_brief,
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
        if (
            result.code_path.exists()
            and EXCLUDED.encode() in result.code_path.read_bytes().upper()
        ):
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
    """Use the real V15 workspace with scripted outputs."""
