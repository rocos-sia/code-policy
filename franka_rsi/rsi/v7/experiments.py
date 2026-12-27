"""Paired experiments and independent nuisance interventions (host only)."""

from statistics import mean
import numpy as np
from . import student as s
from .protocol import Port, make_case, old_skill, PROFILE
from .meta_evolve import BUDGET
from .stores import digest

SPEEDS = (0.0043, 0.0077)
DEVICES = {1: "unit-46", 3: "unit-18", 5: "unit-73"}
CHANNELS = ("onset", "onset", "coast", "load")


def slide(seed, mode, compound=False):
    r = np.random.default_rng(seed)
    delay = (3, 5, 1, 1)[mode]
    m, f, d, t = r.uniform(0.08, 0.16), r.uniform(0.20, 0.40), r.uniform(1.8, 3.3), 0.0
    if mode == 2:
        m, f, d = r.uniform(0.32, 0.49), r.uniform(0.032, 0.052), r.uniform(0.18, 0.35)
    if mode == 3:
        m, f, d, t = (
            r.uniform(0.16, 0.26),
            r.uniform(1.8, 3.3),
            r.uniform(3.0, 6.0),
            r.uniform(0.8, 2.4),
        )
    if compound:
        delay = (3, 5)[mode % 2]
        t += r.uniform(0.5, 1.8)
        m *= 1.25
    return make_case("slide", seed, delay, m, f, d, t, DEVICES[delay])


def prior(arm, a):
    return (
        s.fixed(a)
        if arm == "prior"
        else s.program(s.constant(0.01117), a, retreat="lift")
    )


def usable(rows):
    return [r for r in rows if "travel" in r and r["peak"] <= 15 and r["tilt"] <= 12]


def prediction_error(model, rows):
    return (
        mean(abs(s.predict(model, r["v"])[0] - r["travel"]) for r in rows)
        if rows
        else None
    )


def acquisition(job):
    path, day, c, nominal, policy = job
    rows = []
    facts = {}

    def lane(name):
        p = Port(path, day, "discovery", c, name)
        facts[name] = p.rows
        return p

    if day == 1 and nominal:
        p = lane("published")
        for j, a in enumerate([0.0043, 0.0077, 0.0053, 0.0067]):
            p("eval", 20 + j, dict(nominal, speed=a))
        return p.rows, {}
    if day == 2:
        for arm in ("prior", "fixed11", "frozen"):
            port = lane(arm)
            for i, a in enumerate(SPEEDS):
                port(
                    "eval",
                    30 + i,
                    dict(nominal, speed=a) if arm == "frozen" else prior(arm, a),
                )
        return sum(facts.values(), []), {}
    probe = lane("active")
    experiment = []
    samples = []
    for i in range(10):
        kind = "sweep"
        if samples:
            first = s.signature(samples)
            if first["peak"] > 11 or first["load"] > 4 and i == 1:
                kind = "micro"
            elif i == 8 and first["scatter"] > 0.004:
                kind = "repeat"
        a = s.probe_speed(kind, samples)
        experiment.append(dict(design=kind, speed=a))
        samples.append(probe("probe", i, s.program(s.constant(0.00764), a)))
    clean = usable(samples)
    law = s.fit(clean)
    plain = s.fit(clean, allow_local=False)
    local = s.radial_candidate(clean, plain)
    mem = s.fit(clean, degree=0, allow_local=False)
    resistance = s.fit([dict(r, travel=r["load"]) for r in clean])
    # Matched-size passive support at a single speed, endpoint feedback only.
    blind = lane("passive")
    offsets = []
    blind_rows = []
    for i in range(10):
        d = float(np.median(offsets)) if offsets else 0.00764
        row = blind(
            "search", i, s.program(s.constant(float(np.clip(d, 0, 0.04))), 0.006)
        )
        offsets.append(d + row["error"])
        blind_rows.append(row)
    final = float(np.clip(np.median(offsets), 0, 0.04))
    programs = dict(
        passive=s.constant(final), constant=mem, law=plain, residual=local, active=law
    )
    # Independent common prediction cases: new speeds AND different strokes.
    hold = lane("prediction")
    forecast = [
        hold("predict", 15 + i, s.program(s.constant(0.00764), a))
        for i, a in enumerate([0.0038, 0.0047, 0.0063, 0.0074])
    ]
    test = usable(forecast)
    errors = {k: prediction_error(m, test) for k, m in programs.items()}
    errors["prior"] = prediction_error(s.constant(0.00764), test)
    metrics = {}
    for arm in ["prior", "fixed11", *programs]:
        p = {"passive": blind, "active": probe}.get(arm)
        if p is None:
            p = lane(arm)
        validation = []
        for j, a in enumerate([0.0043, 0.0077, 0.0053, 0.0067]):
            ctrl = s.program(programs[arm], a) if arm in programs else prior(arm, a)
            validation.append(p("eval", 20 + j, ctrl))
        metrics[arm] = mean(float(r["ok"]) for r in validation)
    rows = sum(facts.values(), [])
    return rows, dict(
        case=c["case"],
        day=day,
        samples=samples,
        experiment=experiment,
        law=law,
        plain=plain,
        local=local,
        load_model=resistance,
        validation=metrics,
        clean=len(clean),
        tested=len(test),
        errors=errors,
        passive_offset=final,
        passive_spread=float(np.std(offsets)),
        constant=mem,
        sources=[r["source"] for r in clean],
        test_sources=[r["source"] for r in test],
        support_steps=sum(r["steps"] for r in samples),
        passive_steps=sum(r["steps"] for r in blind_rows),
    )


def knowledge(c, layers):
    l1, l2, l3 = layers[:3]
    skill = l1.records[0]["program"]
    body = l2.lookup(c["robot"], PROFILE)
    if body is None:
        return skill, None
    candidates = [
        r
        for r in l3.lookup("sliding_contact")
        if r["scope"] == [c["robot"], PROFILE] and r["verified"]
    ]
    if not candidates:
        return skill, None
    record = min(
        candidates, key=lambda m: (abs(m["onset"] - body["tau"]), m["uncertainty"])
    )
    return skill, record["model"]


def adapt_job(job):
    path, day, phase, c, arm, policy, skill, law = job
    port = Port(path, day, phase, c, arm)
    if policy is None:
        chosen = None
        details = dict(
            cap=0.008,
            route="fixed",
            validated=True,
            plans=[],
            support=[],
            validation=[],
        )
    else:
        chosen, details = s.adapt(policy, port, skill, law)
    steps = sum(r["steps"] for r in port.rows)
    if steps > BUDGET:
        raise RuntimeError("budget overrun")
    success = []
    for j, a in enumerate(SPEEDS):
        p = (
            prior(arm, a)
            if chosen is None
            else dict(chosen, speed=min(details["cap"], a))
        )
        if arm == "frozen":
            p = dict(skill, speed=a, model=law or skill["model"])
        success.append(port("eval", 20 + j, p)["ok"])
    unsafe = sum(r["peak_n"] > 15 or r["tilt_deg"] > 12 for r in port.rows)
    met = all(success) and details["validated"] and not unsafe
    return port.rows, dict(
        case=c["case"],
        arm=arm,
        phase=phase,
        success=success,
        steps=steps,
        charge=steps if met else BUDGET,
        met=met,
        unsafe=unsafe,
        details=details,
        policy=policy.sha if policy else None,
        knowledge=digest([skill, law]),
        student=chosen,
    )


def backward(job):
    path, c, skill, law, mem = job
    rows = []
    for arm in ("prior", "fixed11", "frozen", "transfer", "constant"):
        port = Port(path, 4, "backward", c, arm)
        for j, a in enumerate(SPEEDS):
            if c["kind"] == "lever":
                if arm in ("fixed11", "constant"):
                    continue
                if arm == "prior":
                    # Typical geometric prior, 50 ms, no learned gap.
                    from ..v6.baselines import planar_push

                    graph = planar_push()
                    for step in graph["states"]:
                        step["frame"] = "tangent"
                    graph["states"][2].update(
                        origin="tip",
                        offset=[-0.014, 0.0, 0.0],
                        speed=0.008,
                        until="remaining",
                        threshold=0.038,
                    )
                    graph["states"][3].update(offset=[-0.055, 0.0, 0.0])
                else:
                    graph = old_skill()
                p = dict(
                    graph=graph, model=law if arm == "transfer" else None, speed=0.008
                )
            elif arm == "constant":
                if not mem:
                    continue
                p = dict(skill, speed=a, model=mem)
            elif arm in ("prior", "fixed11"):
                p = prior(arm, a)
            else:
                p = dict(
                    skill,
                    speed=a,
                    model=law if arm == "transfer" and law else skill["model"],
                )
            port("eval", 20 + j, p)
        rows.extend(port.rows)
    return rows, dict(case=c["case"], hit=law is not None)
