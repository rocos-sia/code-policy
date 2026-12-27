"""Keep the simulator, judgement and all non-public data in the host."""

import json
from pathlib import Path
import select
import subprocess
import sys
import tempfile


class MissingSkill(LookupError):
    def __init__(self, details):
        self.details = details
        super().__init__("no eligible skill")


class Cold:
    def __init__(self, deployment, goal):
        self.goal = goal
        self.deployment = deployment
        self.first = None

    def __enter__(self):
        self.work = tempfile.TemporaryDirectory()
        self.child = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-B",
                str(Path(__file__).with_name("worker.py")),
                str(self.deployment.boundary.repo_root),
            ],
            cwd=self.work.name,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=dict(
                PYTHONNOUSERSITE="1",
                PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
            ),
            close_fds=True,
        )
        return self

    def __call__(self, obs):
        self.child.stdin.write(
            json.dumps(dict(goal=self.goal, obs=obs), allow_nan=False) + "\n"
        )
        self.child.stdin.flush()
        if not select.select([self.child.stdout], [], [], 10)[0]:
            raise TimeoutError("cold inference")
        reply = json.loads(self.child.stdout.readline())
        if self.first is None:
            self.first = reply
            if (
                reply["snapshot"] != self.deployment.snapshot()["sha256"]
                or reply["pid"] != self.child.pid
            ):
                raise PermissionError("unexpected inference process or library")
        if reply.get("selected", True) is None:
            raise MissingSkill(reply)
        return reply["action"]

    def __exit__(self, kind, value, tb):
        try:
            self.child.stdin.close()
            if self.child.wait(timeout=5) and not kind:
                raise RuntimeError("cold worker failure")
        finally:
            self.child.kill()
            self.child.wait()
            self.child.stdout.close()
            self.work.cleanup()
