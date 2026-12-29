"""Exercise the real upstream HTTP codec, chunk builder and YAML resolver."""

import ast
import contextlib
import hashlib
import http.client
import io
import json
import os
import subprocess
import threading
import time
import types
import urllib.request
import numpy as np
import yaml
from .official import load, REV
from .http_server import Policy, server, reason
from .agent_adapter import TOOLS, chunk


def catalogue(root):
    from ruabench.task import registry
    from ruabench.runner.evaluation.run.layouts import detect_task_embodiment

    found = {}
    for k in registry.TASK_IDS:
        if detect_task_embodiment(k) != "panda_gripper":
            continue
        path = registry.task_config_path(k)
        if yaml.safe_load(path.read_text())["task_id"] != k:
            raise ValueError(k)
        found[k] = dict(
            axis=path.parent.parent.name,
            path=str(path.relative_to(root)),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    if len(found) != 42 or set(found) != set(registry.TASK_IDS[:42]):
        raise ValueError("Panda coverage")
    return found


def check_tools(root):
    folder = root / "policy/agent/rpent/robots/_ruabench_common/tools"
    signatures = {}
    for name in ("toolkit_base", "observations", "primitives_single"):
        for node in ast.walk(ast.parse((folder / f"{name}.py").read_text())):
            if isinstance(node, ast.FunctionDef) and node.name in TOOLS:
                signatures[node.name] = ast.unparse(node.args)
    if set(signatures) != set(TOOLS):
        raise ValueError("missing RPent tool")
    return signatures


def pair_client(policy):
    # Restricted CI uses anonymous pipes. Reuse upstream request handler and urllib;
    # replace just the listening socket constructor and connect operation in this test.
    from policy.common import transport
    from .spec import META

    fn = transport.make_server
    factory = types.FunctionType(
        fn.__code__,
        dict(fn.__globals__, _PolicyHTTPServer=lambda address, handler: handler),
    )
    factory.__kwdefaults__ = fn.__kwdefaults__
    handler = factory("127.0.0.1", 0, policy, META)

    class Pipe:
        def __init__(self, r, w):
            self.r, self.w = r, w

        def makefile(self, mode, *args):
            return os.fdopen(os.dup(self.r), mode)

        def settimeout(self, value):
            pass

        def sendall(self, b):
            while b:
                b = b[os.write(self.w, b) :]

        def close(self):
            if self.r >= 0:
                os.close(self.r)
                os.close(self.w)
                self.r = -1

    class Connection(http.client.HTTPConnection):
        def connect(self):
            r, w = os.pipe()
            rx, wx = os.pipe()
            self.sock, peer = Pipe(r, wx), Pipe(rx, w)
            self.sock.settimeout(5)

            def run():
                try:
                    handler(peer, ("local", 0), None)
                finally:
                    peer.close()

            threading.Thread(target=run, daemon=True).start()

    class OverPair(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(Connection, req)

    client = transport.HttpPolicyClient("http://127.0.0.1:8780")
    client._opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), OverPair()
    )
    return client


@contextlib.contextmanager
def local_client(policy, require_tcp):
    from policy.common.transport import HttpPolicyClient

    try:
        srv = server(policy, 0)
    except PermissionError:
        if require_tcp:
            raise
        with pair_client(policy) as client:
            yield client, "HTTP_stdio_pipes_EPERM"
    else:
        with srv:
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                with HttpPolicyClient(f"http://127.0.0.1:{srv.server_port}") as client:
                    yield client, "HTTP_127.0.0.1"
            finally:
                srv.shutdown()
                thread.join()


def check(root_out=None, require_tcp=False, samples=48):
    root = load()
    from .spec import CONTRACT, META
    from policy.vla.base import make_http_vla_policy
    from policy.common.embodiment import PANDA_JOINTS
    from ruabench.runner.evaluation.launcher import main
    from ruabench.core.clock import DIFFICULTY_PRESETS
    from ruabench.env.planner.actions import RobotAction
    from ruabench.runner.evaluation.run.speeds import VLA_TIERS

    revision = subprocess.check_output(
        ["git", "-C", root, "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REV:
        raise ValueError("unverified RUABench revision")
    cfg = catalogue(root)
    tools = check_tools(root)
    commands = {}
    for mode in VLA_TIERS:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            code = main(
                [
                    "--spec",
                    __package__ + ".spec",
                    "--task",
                    "C-TR-01",
                    "--difficulty",
                    mode,
                    "--output",
                    "runs/v10-preview",
                    "--dry-run",
                ]
            )
        if code:
            raise ValueError(mode)
        commands[mode] = json.loads(buf.getvalue())

    def slow(*args):
        time.sleep(2.0)
        return reason(*args)

    policy = Policy(worker=slow)
    times = []
    rtt = []
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[286:348, 250:348, 0] = 210
    req = dict(
        robots={
            "panda": dict(
                joint_names=PANDA_JOINTS,
                positions=[0, -0.569, 0, -2.81, 0, 3.037, 0.741],
                state=dict(finger_gap=0.08, gripper_max_width_m=0.08),
            )
        },
        frames=dict(external=frame, wrist=frame),
        instruction="pick parcel",
        control_hz=20,
        env_id=0,
        episode_id="check",
    )
    try:
        with local_client(policy, require_tcp) as (client, transport):
            if client.metadata() != META or client.reset() != {"reset": True}:
                raise ValueError("handshake")
            infer = make_http_vla_policy(client, CONTRACT, expected_metadata=META)
            start = time.perf_counter()
            for i in range(samples):
                time.sleep(max(0, start + 0.05 * i - time.perf_counter()))
                now = time.perf_counter()
                result = infer(
                    dict(
                        req, sim_time_s=i / 20, captured_sim_time_s=i / 20, request_id=i
                    )
                )
                rtt.append(1000 * (time.perf_counter() - now))
                times.append(1000 * result["model_inference_s"])
                a = result["arms"]["panda"]["actions"][0]
                RobotAction(**a)
                if (
                    result["arms"]
                    != chunk([[*a["values"], a["gripper_width_m"]]])["arms"]
                ):
                    raise ValueError("chunk")
            moved = any(
                abs(x - y) > 1e-8
                for x, y in zip(a["values"], req["robots"]["panda"]["positions"])
            )
            if not client.reset()["reset"] or policy.last is not None:
                raise ValueError("reset")
    finally:
        policy.brain.send(None)

    def stats(v):
        return dict(
            zip(
                ("median", "p95", "p99", "max"),
                np.percentile(v, [50, 95, 99, 100]).tolist(),
            )
        )

    result = dict(
        revision=revision,
        configs=cfg,
        metadata=META,
        agent_tool_signatures=tools,
        planner="RobotAction",
        dry_runs=commands,
        presets=DIFFICULTY_PRESETS,
        transport=transport,
        samples=samples,
        rgb=[2, 480, 640, 3],
        model_ms=stats(times),
        roundtrip_ms=stats(rtt),
        brain_delay_s=2,
        moved_after_plan=moved,
        reset=True,
        missed_50ms=sum(t > 50 for t in rtt),
        isaac_run=False,
    )
    if root_out:
        root_out.mkdir(exist_ok=True, parents=True)
        (root_out / "protocol_check.json").write_text(json.dumps(result, indent=2))
    return result
