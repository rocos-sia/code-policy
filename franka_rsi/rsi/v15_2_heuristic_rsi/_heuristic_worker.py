"""Single invocation. Install a default-deny Linux syscall filter before user code."""

import builtins
import ctypes
import importlib
import json
import os
import resource
import sys
import types


def confine():
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x00050001))  # EPERM
    if not ctx:
        raise RuntimeError("seccomp unavailable")
    for name in b"""brk mmap mremap munmap mprotect madvise futex clock_gettime
            rt_sigaction rt_sigreturn rt_sigprocmask sigaltstack exit exit_group write""".split():
        number = lib.seccomp_syscall_resolve_name(name)
        if number < 0 or lib.seccomp_rule_add(ctx, 0x7FFF0000, number, 0):
            raise RuntimeError("seccomp rule failed")
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp load failed")


def main():
    resource.setrlimit(resource.RLIMIT_AS, (768 << 20,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (4, 5))
    source, names, method, args = json.load(sys.stdin)
    modules = {}
    for name in names:
        module = importlib.import_module(name)
        proxy = types.ModuleType(name)
        for key in dir(module):
            item = getattr(module, key)
            if not key.startswith("_") and not isinstance(item, types.ModuleType):
                setattr(proxy, key, item)
        modules[name] = proxy
    os.environ.clear()

    def allowed(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in modules:
            raise ImportError
        return modules[name]

    safe = {
        k: getattr(builtins, k)
        for k in """
        __build_class__ abs all any bool callable chr dict divmod enumerate
        Exception filter float frozenset int isinstance issubclass iter len list
        map max min next object ord pow range reversed round set slice sorted str sum
        tuple zip ArithmeticError IndexError KeyError ValueError TypeError RuntimeError
        ZeroDivisionError StopIteration AssertionError staticmethod classmethod property
        """.split()
    }
    safe["__import__"] = allowed
    ns = {"__builtins__": safe, "__name__": "heuristic"}
    code = compile(source, "<heuristic>", "exec", dont_inherit=True)
    confine()
    exec(code, ns)
    result = getattr(ns["HeuristicPolicy"](), method)(**args)

    def check(value):
        if type(value) is list:
            for v in value:
                check(v)
        elif type(value) is dict:
            for k, v in value.items():
                if type(k) is not str:
                    raise ValueError
                check(v)
        elif type(value) not in (int, float, bool, str, type(None)):
            raise ValueError

    check(result)
    raw = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > 32768:
        raise ValueError
    sys.stdout.buffer.write(raw)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        sys.exit(1)
