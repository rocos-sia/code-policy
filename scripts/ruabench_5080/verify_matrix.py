"""Zero-GPU CLI wiring test. Temporary metadata only. No official releases or scoring."""

import contextlib
import hashlib
import io
import itertools
import json
from pathlib import Path
import tempfile

from franka_rsi.rsi.v10_ruabench.official import load
from franka_rsi.rsi.v10_ruabench.leaderboard_report import PILOT, TIERS, suite_check
from franka_rsi.rsi.v10_ruabench.protocol import catalogue


def main():
    root = load()
    from ruabench.runner.evaluation.launcher import main as launch
    from ruabench.runner.recording.eval_layout import SCHEMA, LAYOUT_TABLE_SCHEMA

    cfg = catalogue(root)
    prefix = ["--spec", "franka_rsi.rsi.v10_ruabench.spec"]
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        d = base / "embodiments/panda_gripper"
        d.mkdir(parents=True)
        (base / "version.json").write_text("{}")
        cases = []
        for task, scene, index in itertools.product(
            cfg, ["warehouse", "home", "laboratory"], range(5)
        ):
            k = len(cases)
            ident = f"synthetic-{k}"
            raw = json.dumps(
                dict(
                    schema=SCHEMA,
                    task_id=task,
                    layout_id=ident,
                    source_seed=k,
                    scene=scene,
                    embodiment="panda_gripper",
                    protocol=dict(physics_hz=200, camera_hz=20, control_hz=20),
                )
            ).encode()
            path = d / f"{ident}.json"
            path.write_bytes(raw)
            cases.append(
                dict(
                    task=task,
                    scene=scene,
                    layout_index=index,
                    seed=k,
                    layout_id=ident,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    path=path.name,
                )
            )
        (d / "manifest.json").write_text(
            json.dumps(
                dict(
                    schema=LAYOUT_TABLE_SCHEMA, embodiment="panda_gripper", trials=cases
                )
            )
        )
        suite_check(base)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            code = launch(
                prefix
                + [
                    "--suite",
                    str(base),
                    "--embodiment",
                    "panda_gripper",
                    "--gpu",
                    "0",
                    "--asset-root",
                    str(base),
                    "--checkpoint",
                    "synthetic-dry-run",
                    "--speeds",
                    ",".join(TIERS),
                    "--output",
                    str(base / "out"),
                    "--dry-run",
                ]
            )
        if code:
            raise RuntimeError(code)
        decoder = json.JSONDecoder()
        output = buf.getvalue().strip()
        targets = set()
        for tier in TIERS:
            arr, n = decoder.raw_decode(output)
            output = output[n:].strip()
            if len(arr) != 630:
                raise ValueError(tier)
            for cmd in arr:
                if (
                    cmd[cmd.index("--difficulty") + 1] != tier
                    or cmd[cmd.index("--policy-factory") + 1] != prefix[1] + ":build"
                ):
                    raise ValueError(cmd)
                targets.add(cmd[cmd.index("--output") + 1])
        if output or len(targets) != 2520:
            raise ValueError("missing or duplicate output")
        for tier, k in itertools.product(TIERS, PILOT):
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                code = launch(
                    prefix
                    + [
                        "--task",
                        k,
                        "--seed",
                        "42",
                        "--checkpoint",
                        "rsi-v10-deterministic",
                        "--difficulty",
                        tier,
                        "--output",
                        str(base / "pilot"),
                        "--dry-run",
                    ]
                )
            cmd = json.loads(buf.getvalue())
            if (
                code
                or cmd[cmd.index("--difficulty") + 1] != tier
                or "--camera" not in cmd
            ):
                raise ValueError(cmd)
        print(
            "Synthetic metadata only. Upstream dry-run produced 2520 unique suite commands and 28 pilot commands. No assets or Isaac scores."
        )


if __name__ == "__main__":
    main()
