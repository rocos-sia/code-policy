import argparse
from pathlib import Path
import json
import numpy as np
from .http_server_v11 import serve
from .parcel_binding import Camera, Tracker
from .check import run


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    server = sub.add_parser("serve")
    server.add_argument("--port", type=int, default=8780)
    server.add_argument(
        "--brain",
        choices=["deterministic", "openai_api", "codex_cli"],
        default="deterministic",
    )
    sub.add_parser("self-test").add_argument("--output", type=Path)
    check = sub.add_parser("check-binding")
    check.add_argument("--frame", type=Path)
    check.add_argument("--prompt", default="parcel 2")
    args = parser.parse_args()
    if args.cmd == "serve":
        serve(args.port, args.brain)
    elif args.cmd == "self-test":
        print(json.dumps(run(args.output), indent=2))
    else:
        if args.frame:
            with np.load(args.frame, allow_pickle=False) as f:
                rgb = f["rgb"]
                d = f.get("depth")
                c = (
                    Camera(
                        f["intrinsics"],
                        f["base_from_camera"],
                        float(f.get("plane_z", 0.038)),
                    )
                    if "intrinsics" in f
                    else None
                )
        else:
            from .fixtures import frame

            rgb, d, c, _ = frame()
        b = Tracker().bind(args.prompt, rgb, d, c)
        print(
            json.dumps(
                dict(
                    number=b.parcel.number,
                    xyz=b.parcel.xyz.tolist(),
                    confidence=b.parcel.confidence,
                )
                if b
                else None
            )
        )


if __name__ == "__main__":
    main()
