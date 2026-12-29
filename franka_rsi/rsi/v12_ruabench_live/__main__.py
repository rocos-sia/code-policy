"""CLI server for V12 zero-privilege RUABench HTTP policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .controller import CTr01Policy, ControllerParams


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8782)
    ap.add_argument("--params-json", type=str, default="")
    ap.add_argument("--trace-dir", type=str, default="")
    args = ap.parse_args(argv)

    from policy.common.transport import make_server
    from .spec import META

    params = ControllerParams()
    if args.params_json:
        raw = json.loads(Path(args.params_json).read_text())
        params = ControllerParams(**{k: v for k, v in raw.items() if hasattr(params, k)})

    pol = CTr01Policy(params=params)
    trace_path = Path(args.trace_dir) if args.trace_dir else None
    if trace_path is not None:
        trace_path.mkdir(parents=True, exist_ok=True)
    last_phase = {"p": None}

    def handler(obs):
        res = pol(obs)
        if trace_path is not None:
            tr = pol.last_trace
            changed = tr.get("phase") != last_phase["p"]
            if changed or tr.get("call", 0) % 25 == 0:
                last_phase["p"] = tr.get("phase")
                with open(trace_path / "trace.jsonl", "a") as f:
                    f.write(json.dumps(tr) + "\n")
                if changed and tr.get("phase") in ("HOVER_CHECK", "DESCEND", "INSPECT_READ", "BASKET_LOWER", "RETURN_PLACE"):
                    Image.fromarray(obs["main_rgb"][..., :3]).save(
                        trace_path / f"call{tr['call']:04d}_{tr['phase']}_main.png"
                    )
                    if tr.get("phase") in ("HOVER_CHECK", "INSPECT_READ") and "wrist_rgb" in obs:
                        Image.fromarray(obs["wrist_rgb"][..., :3]).save(
                            trace_path / f"call{tr['call']:04d}_{tr['phase']}_wrist.png"
                        )
        return res

    with make_server("127.0.0.1", args.port, handler, META) as app:
        app.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
