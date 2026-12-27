"""Fresh Python interpreter per episode, JSON lines only. Linux Landlock required."""

import ctypes
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from franka_rsi.rsi.v6.channels import Channels
from franka_rsi.rsi.v6.store import Store


def no_training(*args, **kwargs):
    raise PermissionError("inference worker has no training or teacher access")


def confine(folder):
    """Constrain the whole process, including native code, to read-only deployment files."""
    libc = ctypes.CDLL(None, use_errno=True)

    def check(code):
        if code < 0:
            raise OSError(ctypes.get_errno(), "Landlock required for cold inference")
        return code

    abi = check(libc.syscall(444, 0, 0, 1))
    if abi < 3:
        raise RuntimeError("Landlock ABI 3+ required")
    # Filesystem rights through TRUNCATE, no read outside the deployment directory.
    mask = ctypes.c_uint64((1 << 15) - 1)
    rules = check(libc.syscall(444, ctypes.byref(mask), 8, 0))
    handle = os.open(folder, os.O_PATH | os.O_CLOEXEC)

    class Beneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int32)]

    allow = Beneath((1 << 2) | (1 << 3), handle)
    check(libc.syscall(445, rules, 1, ctypes.byref(allow), 0))
    check(libc.prctl(38, 1, 0, 0, 0))
    check(libc.syscall(446, rules, 0))
    os.close(handle)
    os.close(rules)
    forbidden = (
        "acquire",
        "trainer",
        "teacher",
        "lever_env",
        "evaluate",
        "protocol",
        "improve",
        "learner",
        "slider_env",
        "coupled_env",
    )
    for module in forbidden:
        key = "franka_rsi.rsi.v6." + module
        if key in sys.modules:
            raise RuntimeError("unexpected training dependency")
        sys.modules[key] = (
            SimpleNamespace(fit=no_training, samples=no_training)
            if module == "trainer"
            else None
        )
    # Exercise the tripwire in every child before opening a version.
    try:
        sys.modules["franka_rsi.rsi.v6.trainer"].fit()
    except PermissionError:
        pass
    else:
        raise RuntimeError("training tripwire missing")

    def guard(event, args):
        if event.startswith(
            ("socket.", "subprocess.", "os.system", "os.exec", "os.fork", "ctypes.")
        ):
            no_training()

    sys.addaudithook(guard)
    return abi


def serve():
    if list(Path.cwd().iterdir()):
        raise PermissionError("expected empty working directory")
    root = Path(sys.argv[1]).resolve(strict=True)
    lib = next((root / "skill_library/branches").iterdir()).name
    store = Store(root, lib, Channels.standard(), readonly=True)
    abi = confine(root)
    # Probe actual kernel denials. A missing path does not count as a denial.
    for path, mode in [(Path(__file__), "r"), (store.path / "index.json", "r+")]:
        try:
            with path.open(mode):
                raise RuntimeError("isolation ineffective")
        except PermissionError:
            pass
    actor = None
    for line in sys.stdin:
        request = json.loads(line)
        if request.keys() != {"goal", "obs"}:
            raise PermissionError("non-public request")
        obs = store.channels.observation(request["obs"])
        reply = {}
        if actor is None:
            version, ranking = store.retrieve(request["goal"], obs)
            reply.update(
                pid=os.getpid(),
                abi=abi,
                ranking=ranking,
                selected=version,
                readonly=True,
                training_disabled=True,
                empty_cwd=True,
                write_probe_denied=True,
                training_tripwire_verified=True,
                snapshot=store.snapshot()["sha256"],
            )
            if version is None:
                print(json.dumps(reply), flush=True)
                return
            spec, _ = store.load(version)
            actor = store.execute(version)
            reply.update(
                code_sha256=spec["skill"]["code_sha256"],
                weights_sha256=spec["weights_sha256"],
                runtime_sha256=spec["runtime_sha256"],
            )
        reply["action"] = actor(obs)
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    serve()
