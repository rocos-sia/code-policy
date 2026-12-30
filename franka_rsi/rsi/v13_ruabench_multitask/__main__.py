"""Serve V13 with RUABench's official HTTP transport and optional traces."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import time

from PIL import Image

from .router import SkillRouter


def _save_frames(directory: Path, stem: str, images: dict) -> None:
    for name, rgb in images.items():
        Image.fromarray(rgb).save(directory / f"{stem}_{name}.png", compress_level=1)


class Backend:
    """make_server serializes inference and reset. Encode PNGs off that path."""

    def __init__(self, trace_dir: Path | None = None):
        self.router = SkillRouter()
        self.previous = {}
        self.directory = trace_dir
        self.sequence = 0
        self.run = time.time_ns()
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            self.log = (trace_dir / "trace.jsonl").open(
                "a", encoding="utf-8", buffering=1
            )
            self.writer = ThreadPoolExecutor(max_workers=1)
            self.pending = []

    def reset(self):
        self.router.reset()
        self.previous.clear()

    def close(self):
        if self.directory is not None:
            self.log.close()
            self.writer.shutdown()
            for future in self.pending:
                future.result()

    def __call__(self, obs):
        result = self.router(obs)
        trace = self.router.last_trace
        key = (trace["stream"], trace["env_id"])
        current = (trace["episode_id"], trace["skill"], trace["phase"])
        changed = obs.get("first") or self.previous.get(key) != current
        if changed:
            self.previous[key] = current
            logging.info("skill=%s phase=%s tcp=%s", *current[1:], trace["tcp"])
        if self.directory is not None:
            self.sequence += 1
            if changed:
                while self.pending and self.pending[0].done():
                    self.pending.pop(0).result()
                stem = f"{self.run}_{self.sequence:06d}_{current[1]}_{current[2]}"
                images = {
                    name: obs[name + "_rgb"][..., :3].copy()
                    for name in ("main", "wrist")
                    if obs.get(name + "_rgb") is not None
                }
                self.pending.append(
                    self.writer.submit(_save_frames, self.directory, stem, images)
                )
                trace["keyframe"] = stem
            self.log.write(json.dumps(trace, allow_nan=False) + "\n")
        return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8783)
    parser.add_argument("--trace-dir", type=Path)
    args = parser.parse_args(argv)

    from policy.common.transport import make_server
    from .http_contract import META

    logging.basicConfig(level=logging.INFO)
    backend = Backend(args.trace_dir)
    try:
        with make_server("127.0.0.1", args.port, backend, META) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
