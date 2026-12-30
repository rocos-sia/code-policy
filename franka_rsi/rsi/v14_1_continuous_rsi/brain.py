"""Prepare a fresh, development-only workspace for each acquisition or revision."""

from __future__ import annotations

import json
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import time

from ..v14_autonomous_acquisition import brain as v14
from ..v14_autonomous_acquisition.registry import (
    canonical,
    digest,
    load_registry,
    retrieve_experience_cards,
    write_json,
)

MODEL_CONFIG = {
    "model": "gpt-6.3-astra",
    "model_reasoning_effort": "high",
}
BrainResult = v14.BrainResult
BrainError = v14.BrainError
MOCK_CANDIDATE = v14.MOCK_CANDIDATE

_LESSON = (
    "Include one short '# Lesson: ...' comment explaining the physical control "
    "principle that a future policy could reuse. Omit scores, identifiers and paths.\n"
)
PROMPT_TEMPLATE_ACQUIRE = v14.PROMPT_TEMPLATE.replace(
    "{inputs}",
    "Use the time-sampled probe and any previous development feedback.\n"
    + _LESSON
    + "{inputs}",
)
PROMPT_TEMPLATE_REFINE = v14.PROMPT_TEMPLATE.replace(
    "{inputs}",
    "Read the current policy in observations/parent_skill.py and the development "
    "traces, paired frames and scores under observations/parent/. Identify the "
    "failure modes, preserve successful behavior, and write the improved standalone "
    "policy to candidate_skill.py. Do not import or modify the parent.\n"
    + _LESSON
    + "{inputs}",
)

_FIELDS = ("skill_id", "keywords", "description", "experience_card")


def experience_cards(prompt, registry_path):
    """Keep seed retrieval and include lessons from the current acquired revisions."""
    from .freeze import DEFAULT_BUDGET

    registry = load_registry(registry_path)
    cards = retrieve_experience_cards(prompt, registry, DEFAULT_BUDGET["top_k"])
    for row in registry["skills"]:
        if (
            row["origin"] == "v14_acquired"
            and row.get("enabled", True)
            and not row.get("quarantined")
        ):
            cards.append({k: row[k] for k in _FIELDS if k in row})
    return cards


def lesson_from_source(source: str) -> str:
    match = re.search(r"(?im)^[ \t]*#[ \t]*lesson:[ \t]*(.+)$", source)
    if match:
        text = " ".join(match[1].split())[:240]
        if text and not re.search(r"[/\\]|secret|token|password|api_key", text, re.I):
            return text
    return "Reobserve object motion after each contact before committing the next arm movement."


def _check_dev(row, seed):
    actual = row.get("seed", seed)
    if type(actual) is not int or actual != seed or row.get("split", "dev") != "dev":
        raise ValueError("Only matching Dev records may enter a model request")


def _traces(folder, seed, episode):
    """Check the provenance of the files before using V14's safe image/trace projection."""
    if folder.is_symlink():
        raise ValueError("Invalid Dev observation directory")
    summary = folder / "summary.json"
    if summary.exists():
        if summary.is_symlink():
            raise ValueError("Invalid Dev summary")
        _check_dev(json.loads(summary.read_bytes()), seed)
    trace = folder / "trace.jsonl"
    if trace.is_symlink() or not trace.is_file():
        raise ValueError("Missing Dev trace")
    data = trace.read_bytes()
    if "trace_sha256" in episode and digest(data) != episode["trace_sha256"]:
        raise ValueError("Dev trace digest changed")
    if "frames_sha256" in episode:
        files = {}
        for frame in folder.glob("*.png"):
            if frame.is_symlink() or not frame.is_file():
                raise ValueError("Invalid Dev frame")
            files[frame.name] = digest(frame.read_bytes())
        if digest(canonical(files)) != episode["frames_sha256"]:
            raise ValueError("Dev frames digest changed")
    traces = []
    for line in data.splitlines():
        row = json.loads(line)
        _check_dev(row, seed)
        traces.append(dict(row, seed=seed))
    return traces


def _dev_feedback(episodes, target, seeds):
    if not episodes:
        raise ValueError("Expected Dev episodes")
    seen = set()
    files = []
    for item in episodes:
        seed = item["seed"]
        _check_dev(item, seed)
        if seed not in seeds or seed in seen:
            raise ValueError("Invalid or duplicate Dev seed")
        seen.add(seed)
        folder = Path(item["frames_dir"])
        traces = _traces(folder, seed, item)
        dest = target / f"dev_{seed}"
        dest.mkdir(parents=True)
        v14._feedback(
            dict(
                trace_summary=traces,
                frames_dir=folder,
                score=item["score"],
                status=item["status"],
                reason=item.get("reason", ""),
                metrics=item.get("metrics", {}),
            ),
            dest,
        )
        files.append(f"observations/{target.name}/{dest.name}/feedback.json")
    return files


def _prepare(ws, mode, prompt, cards, probe_dir, parent_source, parent_dev, feedback):
    from .freeze import DEFAULT_BUDGET

    seeds = DEFAULT_BUDGET["dev_seeds"]
    observations = ws / "observations"
    observations.mkdir()
    inputs = {"instruction": prompt}
    if mode == "acquire":
        if (
            parent_source is not None
            or parent_dev is not None
            or probe_dir is None
            or 0 not in seeds
        ):
            raise ValueError("Acquisition requires a Dev probe only")
        template = PROMPT_TEMPLATE_ACQUIRE
        probe = probe_dir if isinstance(probe_dir, dict) else {"frames_dir": probe_dir}
        _check_dev(probe, 0)
        folder = Path(probe["frames_dir"])
        _traces(folder, 0, probe)
        inputs["frames"] = v14._frames(folder, observations / "probe")
    elif mode == "refine":
        if not parent_source or probe_dir is not None:
            raise ValueError("Refinement requires the parent policy and Dev baseline")
        template = PROMPT_TEMPLATE_REFINE
        # The V14 launcher mounts all of observations/ read-only inside bwrap.
        parent = observations / "parent_skill.py"
        parent.write_text(parent_source, encoding="utf-8")
        parent.chmod(0o400)
        (ws / "parent_skill.py").symlink_to("observations/parent_skill.py")
        inputs["parent_dev"] = _dev_feedback(parent_dev, observations / "parent", seeds)
    else:
        raise ValueError("Unknown generation mode")
    if feedback:
        previous = observations / "previous"
        previous.mkdir()
        if isinstance(feedback, dict):
            if feedback.keys() - {"previous_code", "status", "reason"}:
                raise ValueError("Invalid candidate error feedback")
            v14._feedback(feedback, previous)
            inputs["error_feedback"] = "observations/previous/feedback.json"
        else:
            inputs["previous_dev"] = _dev_feedback(feedback, previous, seeds)
            code = next(
                (r["previous_code"] for r in feedback if r.get("previous_code")), None
            )
            if code:
                (previous / "candidate_skill.py").write_text(code, encoding="utf-8")
                inputs["previous_code"] = "observations/previous/candidate_skill.py"
    (ws / "API_REFERENCE.md").write_text(v14.API_REFERENCE, encoding="utf-8")
    write_json(
        ws / "EXPERIENCE_CARDS.json",
        [{k: c[k] for k in _FIELDS if k in c} for c in cards],
    )
    (ws / "candidate_skill.py").touch()
    request = template.format(inputs=v14._json(inputs))
    files = {
        str(p.relative_to(ws)): digest(p.read_bytes())
        for p in ws.rglob("*")
        if p.is_file()
    }
    return request, digest(canonical([MODEL_CONFIG, request, files]))


class CodexBrain(v14.CodexBrain):
    """Inherit V14 filesystem isolation with V14.1's high-effort standard-tier config."""

    def _elapsed(self, generation, started):
        return time.monotonic() - started

    def _invoke(self, ws, request, generation, timeout_s):
        import os
        import shutil
        import signal

        executable = shutil.which("codex")
        if not executable:
            raise FileNotFoundError("codex")
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="v14_1_cli_") as temp:
            home = Path(temp) / "codex"
            home.mkdir(mode=0o700)
            auth = home / "auth.json"
            shutil.copyfile(Path.home() / ".codex/auth.json", auth)
            auth.chmod(0o600)
            config = "".join(f"{k} = {v14._json(val)}\n" for k, val in MODEL_CONFIG.items())
            config += (
                'approval_policy = "never"\nweb_search = "disabled"\n'
                "[features]\nrespect_system_proxy = true\n"
                "[sandbox_workspace_write]\nnetwork_access = false\n"
                "exclude_slash_tmp = true\nexclude_tmpdir_env_var = true\n"
            )
            (home / "config.toml").write_text(config, encoding="utf-8")
            requirements = Path(temp) / "requirements.toml"
            requirements.write_text(
                f'[mcp_servers]\n[plugins]\n[permissions.filesystem]\ndeny_read = ["{auth}"]\n',
                encoding="utf-8",
            )
            command, env = v14._isolate(ws, home, requirements, executable)
            command += [
                "codex",
                "exec",
                "--json",
                "--ephemeral",
                "--skip-git-repo-check",
                "-C",
                str(ws),
                "-m",
                MODEL_CONFIG["model"],
                "-c",
                f"model_reasoning_effort={v14._json(MODEL_CONFIG['model_reasoning_effort'])}",
                "-s",
                "workspace-write",
                "-",
            ]
            with subprocess.Popen(
                command,
                cwd=ws,
                env=env,
                start_new_session=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as process:
                try:
                    out, err = process.communicate(request.encode(), timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    out, err = process.communicate()
                    return out, err, "model timeout"
                return (
                    out,
                    err,
                    f"model exit {process.returncode}" if process.returncode else None,
                )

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
    ) -> BrainResult:
        from .freeze import DEFAULT_BUDGET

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
        ws = Path(tempfile.mkdtemp(prefix=f"v14_1_{run_id}_{generation}_", dir="/tmp"))
        output = Path(output_dir)
        output.mkdir(mode=0o700, parents=True, exist_ok=True)
        request, input_digest = _prepare(
            ws, mode, prompt, cards, probe_dir, parent_source, parent_dev, feedback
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


def _at(value, generation):
    if isinstance(value, (list, tuple)):
        return value[min(generation, len(value)) - 1]
    return value


class MockBrain(CodexBrain):
    """Use the production workspace boundary with scripted code and resource usage."""

    def __init__(self, candidates=None, *, tokens=0, wall_s=None):
        self.candidates = candidates or [MOCK_CANDIDATE]
        self.tokens = tokens
        self.wall_s = wall_s
        self.calls = []

    def generate(self, **kwargs):
        try:
            result = super().generate(**kwargs)
        except BrainError as exc:
            self.calls.append(exc.result)
            raise
        self.calls.append(result)
        return result

    def _elapsed(self, generation, started):
        if self.wall_s is None:
            return super()._elapsed(generation, started)
        return _at(self.wall_s, generation)

    def _invoke(self, ws, request, generation, timeout_s):
        (ws / "candidate_skill.py").write_text(
            _at(self.candidates, generation), encoding="utf-8"
        )
        event = dict(
            type="turn.completed", usage={"input_tokens": _at(self.tokens, generation)}
        )
        return canonical(event) + b"\n", b"", None
