"""Private policy interpreter. Install a syscall allowlist BEFORE loading user code."""

import builtins
import ctypes
import hashlib
import importlib.util
import json
import os
import resource
import struct
import sys
import time


def _restrict():
    # No open/stat-by-path, sockets, process creation, signals to other processes,
    # debugger, networking, or access to any descriptor except the private channel.
    seccomp = ctypes.CDLL("libseccomp.so.2")
    os.closerange(3, resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    resource.setrlimit(resource.RLIMIT_NOFILE, (3, 3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    ptr, integer, uint = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
    seccomp.seccomp_init.argtypes = (uint,)
    seccomp.seccomp_init.restype = ptr
    seccomp.seccomp_attr_set.argtypes = (ptr, integer, uint)
    seccomp.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    seccomp.seccomp_rule_add.argtypes = (ptr, uint, integer, uint)
    seccomp.seccomp_load.argtypes = (ptr,)
    seccomp.seccomp_release.argtypes = (ptr,)
    ctx = seccomp.seccomp_init(0x00050001)  # SCMP_ACT_ERRNO(EPERM)
    if not ctx or seccomp.seccomp_attr_set(ctx, 4, 1):  # synchronize all threads
        raise RuntimeError("cannot initialize OS sandbox")
    for name in b"""
        read write close fstat brk mmap munmap mprotect mremap madvise futex
        clock_gettime getrusage getpid gettid getrandom sched_yield sched_getaffinity
        rt_sigreturn rt_sigprocmask restart_syscall exit exit_group
    """.split():
        number = seccomp.seccomp_syscall_resolve_name(name)
        if number >= 0 and seccomp.seccomp_rule_add(ctx, 0x7FFF0000, number, 0):
            raise RuntimeError("cannot configure OS sandbox")
    if seccomp.seccomp_load(ctx):
        raise RuntimeError("cannot activate OS sandbox")
    seccomp.seccomp_release(ctx)


def _read():
    (size,) = struct.unpack("!I", sys.stdin.buffer.read(4))
    return json.loads(sys.stdin.buffer.read(size))


def _send(result):
    data = json.dumps(result, allow_nan=False).encode()
    sys.stdout.buffer.write(struct.pack("!I", len(data)) + data)
    sys.stdout.buffer.flush()


def _run():
    # Pin during import so numerical libraries do not create large BLAS pools.
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cores[os.getpid() % len(cores)]})
    cap = 2 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    import cv2
    import numpy as np
    from franka_rsi.rsi.v14_autonomous_acquisition.sandbox import (
        _FORBIDDEN,
        _HELPERS,
        _LIBRARIES,
        _PUBLIC,
        allowed_import,
    )

    for name in (
        *sorted(_LIBRARIES),
        *(_HELPERS + "." + n for n in sorted(_PUBLIC)),
        "scipy.ndimage",
        "scipy.spatial.transform",
        "scipy.optimize",
    ):
        importlib.import_module(name)
    # Pre-warm internal C-triggered lazy imports (e.g. numpy._core._methods)
    # BEFORE seccomp disables open() and safe_import restricts user imports.
    _w = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    _ = (
        _w.mean(),
        _w.std(),
        _w.min(),
        _w.max(),
        _w.sum(),
        _w.any(),
        _w.all(),
        np.median(_w),
        np.percentile(_w, 50),
        np.linalg.norm(_w[:3]),
        np.linalg.pinv(np.eye(3)),
    )
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    # Python and native modules can synthesize additional locale/loader variables.
    for key in set(os.environ) - {"PATH", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE"}:
        del os.environ[key]

    _INTERNAL_PREFIXES = ("numpy._core", "numpy.core", "numpy.linalg", "scipy.")

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level:
            raise ImportError("module outside candidate API")
        if allowed_import(name, fromlist or ()):
            return builtins.__import__(name, globals, locals, fromlist, level)
        # Allow already-loaded internal scientific submodules invoked by NumPy/SciPy C APIs
        # (user AST already forbids direct imports of private submodules).
        if (
            name in sys.modules
            and any(name == p or name.startswith(p + ".") for p in _INTERNAL_PREFIXES)
            and not any(n in _FORBIDDEN for n in (fromlist or ()))
        ):
            return builtins.__import__(name, globals, locals, fromlist, level)
        raise ImportError(f"module outside candidate API: {name}")

    spec = importlib.util.spec_from_file_location("_v14_policy", "candidate_skill.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    module.__builtins__ = {
        k: v for k, v in vars(builtins).items() if k not in _FORBIDDEN and k != "print"
    }
    module.__builtins__["__import__"] = safe_import
    _restrict()
    start = _read()
    source = start["source"]
    if hashlib.sha256(source.encode()).hexdigest() != start["digest"]:
        raise ValueError("worker source SHA-256 mismatch")
    exec(compile(source, spec.origin, "exec"), module.__dict__)
    policy = module.Policy()
    policy.reset()
    _send({})
    while True:
        request = _read()
        if request.get("reset"):
            policy.reset()
            _send({})
            continue
        obs = request["obs"]
        for key, shape in request["shapes"].items():
            image = np.empty(shape, dtype=np.uint8)
            if sys.stdin.buffer.readinto(image) != image.nbytes:
                raise EOFError
            obs[key] = image
        start_cpu = time.process_time_ns()
        result = policy(obs)
        elapsed = (time.process_time_ns() - start_cpu) * 1e-6
        trace = policy.last_trace
        if not isinstance(result, dict) or not isinstance(trace, dict):
            raise TypeError("Policy must return dict and set last_trace dict")
        if not isinstance(result["actions"], list) or not isinstance(
            result["actions"][0], list
        ):
            raise ValueError("expected HTTP actions=[[...]]")
        _send(
            dict(
                actions=result["actions"],
                model_inference_s=result["model_inference_s"],
                phase=trace["phase"],
                tcp=np.asarray(trace["tcp"]).tolist(),
                cpu_ms=elapsed,
            )
        )


if __name__ == "__main__":
    try:
        _run()
    except BaseException as exc:
        _send({"error": f"{type(exc).__name__}: {exc}"[:512]})
