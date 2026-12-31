"""Apply the startup classification before V14 authenticates and audits the row."""

from pathlib import Path
import re

from ..v14_autonomous_acquisition import evaluator


def startup_failure(row, trace):
    if row.get("valid") is not False or trace.strip():
        return False
    reason = str(row.get("reason") or "").lower()
    generic = {
        "policy or simulator process failed",
        "missing native results or policy trace",
    }
    return (
        not any(
            row.get(k)
            for k in (
                "policy_error",
                "policy_exception",
                "rejected_replies",
                "out_of_limit_count",
                "policy_steps",
                "ticks",
                "first_http_ms",
            )
        )
        and row.get("status") not in {"success", "failure"}
        and (
            reason in generic
            or not re.search("policy|invalid action|rejected|limit violation", reason)
        )
    )


class ClassifiedRunner:
    def __init__(self, runner):
        self.runner = runner

    def run(self, **kwargs):
        result = self.runner.run(**kwargs)
        if (
            isinstance(self.runner, evaluator.RemoteIsaacRunner)
            and result["difficulty"] != "realtime"
        ):
            raise ValueError("Expected Real-Time 1×")
        trace = (Path(kwargs["output_dir"]) / "trace.jsonl").read_bytes()
        if startup_failure(result, trace):
            result["infrastructure_error"] = True
        elif result.get("infrastructure_error"):
            result["infrastructure_error"] = False
        return result


def runner_for(mode):
    runner = evaluator.runner_for(mode)
    if mode == "local":
        from .freeze import TASKS

        runner.prompts.update(
            dict(
                zip(
                    TASKS,
                    (
                        "tilt jade polyhedron",
                        "shift cerulean prism",
                        "raise coral cube",
                        "lower amber cylinder",
                    ),
                )
            )
        )
    return ClassifiedRunner(runner)


def checked_episode(runner, *args, **kwargs):
    if not isinstance(runner, ClassifiedRunner):
        runner = ClassifiedRunner(runner)
    return evaluator.checked_episode(runner, *args, **kwargs)
