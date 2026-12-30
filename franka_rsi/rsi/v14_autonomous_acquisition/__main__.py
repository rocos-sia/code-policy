"""Serve a registry. No acquisition or model client runs on the HTTP thread."""

import argparse
import signal
from pathlib import Path

from .server import V14Backend


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8784)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--gap-queue", type=Path)
    parser.add_argument("--sample-interval-s", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--readonly", action="store_true")
    parser.add_argument("--improver", choices=("off",), default="off")
    args = parser.parse_args(argv)
    from policy.common.transport import make_server
    from .http_contract import META

    backend = V14Backend(
        args.registry,
        args.trace_dir,
        args.gap_queue,
        args.readonly,
        args.sample_interval_s,
        args.max_frames,
    )
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        backend.router.prewarm()
        with make_server("127.0.0.1", args.port, backend, META) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
