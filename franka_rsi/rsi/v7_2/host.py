"""Trusted host. Only support results return across the deployment port."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from ..v7 import protocol as original
from ..v7_1.host import prior, append, engine
from ..v7_1.baseline import digest, sha, now
from . import learner, probe_host, cam_detent_env
from .probe import ActiveShortProbe
from .protocol import scene, SPEEDS, B


def archive(path, tags, layout, p, result, ctrl=None):
    trace = result.pop("trace")
    key = digest([tags, layout, p])
    dest = path / "traces" / f"{key}.npz"

    def flat(k):
        return [a for t in trace for a in t[k]]

    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            qpos=[t["qpos"] for t in trace] + [result.pop("final_qpos")],
            forces=flat("forces_n"),
            contact=np.asarray(flat("contact_steps"), dtype=int),
            checks=flat("checks"),
            action=[t["action"] for t in trace],
            tool=flat("tool_forces_n")
            if "tool_forces_n" in trace[0]
            else np.zeros(result["steps"]),
            obs=[
                t["obs"]["tcp"]
                + t["obs"]["tip"]
                + t["obs"]["pivot"]
                + [t["obs"].get("force", 0.0)]
                for t in trace
            ],
            **result.pop("mechanics", {}),
        )
    r = dict(
        tags,
        **result,
        layout=layout,
        program=p,
        id=key,
        trace=str(dest.relative_to(path)),
        trace_sha256=sha(dest),
    )
    r["unsafe"] = bool(
        r["peak_n"] > 15
        or r["tilt_deg"] > 12
        or r["reason"] not in ("timeout", "success", "probe_complete")
    )
    if isinstance(ctrl, ActiveShortProbe):
        fb = ctrl.features()
        fb["valid"] = bool(
            fb["valid"]
            and r["reason"] == "probe_complete"
            and r["detached"]
            and r["contact"]
            and not r["unsafe"]
        )
        r["feedback"] = dict(fb, source=key)
    elif ctrl:
        r["release"] = ctrl.release
    return r


def initial(sim, layout):
    class Captured(Exception):
        pass

    def read_packet(o):
        if o["time"] != 0:
            raise ValueError("late observation")
        raise Captured(float(np.linalg.norm(np.subtract(o["pivot"], o["tip"])[:2])))

    try:
        sim.run(layout, read_packet)
    except Captured as e:
        return e.args[0]
    raise ValueError("missing initial packet")


def metrics(rows, d):
    support = [r for r in rows if r["role"] == "support"]
    bench = [r for r in rows if r["role"] in ("validation", "eval")]
    if (
        [r["index"] for r in bench] != [10, 20, 21]
        or len(support) > 2
        or len(rows) != len(bench) + len(support)
    ):
        raise ValueError("incomplete protocol")
    unsafe = any(r["unsafe"] for r in rows)
    full = not unsafe and all(r["safe_success"] for r in bench)
    timeout = any(r["reason"] == "timeout" for r in support)
    strict = full and not timeout
    total = sum(r["steps"] for r in rows)
    if total > B:
        raise ValueError("over budget")
    return dict(
        **{k: d[k] for k in ("split", "arm", "case", "kind", "stratum", "seed")},
        strict=int(strict),
        full=int(full),
        unsafe=int(unsafe),
        first_force=int(rows[0]["peak_n"] > 15),
        force=int(any(r["peak_n"] > 15 for r in rows)),
        probe_timeout=int(timeout),
        online=int(d["decision"]["samples"] > 0),
        adapt=sum(r["steps"] for r in support),
        validation=bench[0]["steps"],
        eval_steps=sum(r["steps"] for r in bench[1:]),
        total=total,
        charge=total if strict else B,
    )


def job(args):
    path, split, c, arm, spec = args
    tags = dict(
        split=split,
        kind=c["kind"],
        case=c["case"],
        seed=c["seed"],
        stratum=c["stratum"],
        arm=arm,
    )
    rows = []
    sim = cam_detent_env if c["kind"] == "cam_detent" else engine(c["kind"])

    def trial(j, p):
        if j != len(rows) or j not in (0, 1):
            raise ValueError("support only")
        pulse = ActiveShortProbe(**p)
        layout = scene(c, j)
        r = archive(
            path,
            dict(tags, role="support", index=j),
            layout,
            p,
            probe_host.run(layout, pulse),
            pulse,
        )
        rows.append(r)
        return json.loads(json.dumps(r["feedback"]))

    body, skill, law, _ = prior(
        c["robot"] if c["stratum"] != "unfamiliar" else "unknown"
    )
    if c["kind"] == "lever":
        x = {}
        final = dict(graph=original.old_skill(), model=None, speed=0.008)
        decision = dict(route="retain", first=final, updates=[], samples=0, model=None)
    else:
        x = dict(body, distance=initial(sim, scene(c, 0)), time=0.0)
        final, decision = learner.decide(x, trial, spec)
    for j, request in SPEEDS.items():
        layout = scene(c, j)
        if c["kind"] == "lever":
            result = original.simulate("lever", layout, final)[0]
            ctrl = None
        else:
            ctrl = learner.Drive(final, request)
            result = sim.run(layout, ctrl)
        rows.append(
            archive(
                path,
                dict(tags, role="validation" if j == 10 else "eval", index=j),
                layout,
                final,
                result,
                ctrl,
            )
        )
    d = dict(
        tags,
        inputs=x,
        decision=decision,
        final=final,
        spec=spec,
        episode_ids=[r["id"] for r in rows],
        knowledge=digest([body, skill, law]),
        time=now(),
    )
    d["metrics"] = metrics(rows, d)
    return rows, d


def batch(path, jobs, workers):
    out = []
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        (path / "episodes.jsonl").open("a") as episodes,
        (path / "decisions.jsonl").open("a") as decisions,
    ):
        for rows, d in pool.map(job, [(Path(path), *j) for j in jobs], chunksize=1):
            for r in rows:
                append(episodes, r)
            append(decisions, d)
            out.append((rows, d))
    print(
        now(),
        jobs[0][0],
        len(out),
        "pairs",
        sum(len(r) for r, _ in out),
        "episodes",
        flush=True,
    )
    return out
