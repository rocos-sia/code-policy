"""Pure, per-call analysis of sampled Dev evidence."""

import json
import re


def record(x):
    return x if isinstance(x, dict) else {}


def items(x):
    return x if isinstance(x, list) else []


def number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and -1e100 < x < 1e100


def integer(x):
    return isinstance(x, int) and not isinstance(x, bool)


def amount(x, default=0):
    return x if number(x) else default


def words(x):
    return set(re.findall("[a-z]+", x[:12000].lower())) if isinstance(x, str) else set()


def size(x):
    return len(json.dumps(x, allow_nan=False))


# Only the fixed vocabulary reaches new prose. Labels can contain arbitrary text.
def matches(tokens, roots):
    prefixes = tuple(roots.split())
    return any(t.startswith(prefixes) for t in tokens)


CONTEXT = {
    "timing": "moving roll travel incoming track intercept catch deadline before window timed",
    "grasp": "pick grab pinch grasp lift grip catch carry transport retrieve collect",
    "clearance": "avoid clear preserv disturb other nearby upright protect narrow obstacle",
    "placement": "place put land lay down stack insert seat fit deliver deposit return",
    "release": "drop throw releas launch let toss guide bounce roll",
    "alignment": "orient rotat align tilt insert straight flat angle turn slide push",
    "stability": "settle stabl steady secure still rest balance stop hold",
    "sequence": "then after before both while until each first finish again repeat",
}


def context(tokens):
    return {k for k, roots in CONTEXT.items() if matches(tokens, roots)}


def phase_kind(label):
    w = words(label)
    for name, roots in (
        ("observation", "wait watch observ idle pause settle"),
        ("departure", "withdraw retreat clear retract"),
        ("release", "release open drop let"),
        ("transfer", "carry lift transport mov transfer return"),
        ("alignment", "align guid orient straighten turn rotat insert seat place position"),
        ("contact", "grip close pinch grasp catch acquire capture"),
        ("tracking", "track follow pursu intercept"),
        ("approach", "approach reach descend search"),
        ("hold", "hold standby"),
    ):
        if matches(w, roots):
            return name
    return ""


def vector(x):
    return items(x) if x and items(x) and len(x) <= 128 and all(number(v) for v in x) else []


def gap(a, b):
    return max(abs(x-y) for x, y in zip(a, b)) if a and len(a) == len(b) else None


def unchanged(vectors):
    return len(vectors) >= 2 and all(
        (d := gap(vectors[0], v)) is not None and d < 1e-5 for v in vectors
    )


def trace(row):
    samples = [s for s in items(row.get("trace_summary")) if isinstance(s, dict)]
    phases = [s.get("phase") if isinstance(s.get("phase"), str) else "" for s in samples]
    times = [s.get("state_sim_time_s") for s in samples]
    duration = None
    if len(times) >= 2 and all(number(t) for t in times) and times[-1] > times[0]:
        duration = times[-1] - times[0]
    state = [vector(s.get("state")) for s in samples]
    tcp = [vector(s.get("tcp")) for s in samples]
    act = [vector(s.get("action")) for s in samples]
    gaps = [gap(a, b) for a, b in zip(state, act)]
    fixed = unchanged(state) or (unchanged(tcp) and not any(state))
    quiet = fixed and (unchanged(act) or not any(act))
    tracking = fixed and len(gaps) >= 2 and all(g is not None and g > 0.001 for g in gaps)
    tail = len(samples) >= 4 and (unchanged(state[-3:]) or unchanged(tcp[-3:]))
    changes = sum(a != b for a, b in zip(phases, phases[1:]) if a and b)
    end = phase_kind(phases[-1]) if phases else ""
    moved = any(
        (gap(v[0], x) or 0) > 0.0001 for v in (tcp, state) for x in v[1:]
    )
    return dict(idle=quiet and not tracking and not moved, blocked=tracking and not moved,
                tail=tail and moved, active=moved, changes=changes, end=end,
                duration=duration, ticks=amount(row.get("ticks")),
                peak=max((d for d in gaps if d is not None), default=0))


def invalid(row):
    status = words(row.get("status"))
    return (row.get("valid") in (False, 0)
            or bool(status & {"invalid", "error", "exception", "crash", "crashed", "nan", "rejected"})
            or bool(words(row.get("reason")) & {"exception", "nan", "nonfinite", "traceback"}))


def complete(row):
    if invalid(row):
        return False
    if row.get("complete") is not None:
        return row["complete"] in (True, 1)
    status = words(row.get("status"))
    if status & {"failure", "failed", "incomplete", "timeout"}:
        return False
    return bool(status & {"success", "succeeded", "completed"}) or amount(row.get("score")) >= 100


def rows(data):
    return [r for r in items(data) if isinstance(r, dict) and any(
        r.get(k) is not None for k in
        ("valid", "complete", "reason", "status", "metrics", "trace_summary", "score")
    )]


def flags(row):
    return {k: v >= 1 for k, v in record(row.get("metrics")).items()
            if k.startswith("subtask_") and (number(v) or isinstance(v, bool))}


def progress(row):
    return (not invalid(row), complete(row), amount(row.get("score")), sum(flags(row).values()))


def quality(batch):
    return (-sum(invalid(r) for r in batch), sum(complete(r) for r in batch),
            sum(amount(r.get("score")) for r in batch) / max(1, len(batch)),
            sum(sum(flags(r).values()) for r in batch))


def paired(batch, prior):
    ref = {r["seed"]: r for r in prior if integer(r.get("seed"))}
    return [(r, ref[r["seed"]]) for r in batch
            if integer(r.get("seed")) and r["seed"] in ref]


def replay_losses(history):
    loss = 0
    for h in history:
        batch = rows(h.get("dev_rows"))
        for rep in items(h.get("repeats")):
            rep = record(rep)
            row = record(rep.get("row")) or record(rep.get("dev_row")) or rep
            seed = row.get("seed", rep.get("seed"))
            for r in batch:
                if integer(seed) and seed == r.get("seed"):
                    if (invalid(row) or (number(row.get("score")) and
                                         row["score"] < amount(r.get("score")))
                            or (complete(r) and row.get("complete") is False)):
                        loss += 1
                    break
        reason = words(h.get("reject_reason"))
        if reason & {"repeat", "replay", "unstable", "nondeterministic"}:
            loss += 1
    return loss


# Each hypothesis has a proposed change and a distinct observable check.
GUIDE = {
    "execution": (
        "Execution or a command constraint may have failed. Check the reported fault first.",
        "Restore the smallest runnable controller. Check initialization, dimensions, finite bounded commands and a defined return on every branch.",
        "Confirm a usable run before interpreting contacts."),
    "idle": (
        "A hold or unreachable start condition may consume the run.",
        "Start with an observed precontact target. Replace indefinite waiting with a reachable entry guard and a bounded search or replan.",
        "Check for departure from the initial pose and an actual first interaction."),
    "blocked": (
        "Persistent command differences without motion suggest an unreachable setpoint or command mismatch.",
        "Check frames, units and feasible ranges. Try a small reachable intermediate target and back out if tracking fails.",
        "If commands represent targets, check that measured error shrinks before continuing."),
    "stall": (
        "A late guard may be waiting for an event that can no longer occur.",
        "Inspect the last moving phase. Bound its exit wait and reacquire from current geometry if permitted and time remains.",
        "Check for resumed progress or a verified final resting state."),
    "clock": (
        "A deadline may expire before a necessary handoff.",
        "Budget backwards from the deadline. Overlap observation with safe travel, shorten free travel and cap retries while retaining slow contact and time to finish.",
        "Check remaining time at each confirmed handoff and reserve a margin for completion."),
    "clearance": (
        "Swept volume or lateral force may disturb protected geometry.",
        "Align in free space. Check the whole tool and payload corridor, reduce lateral motion near contact and separate vertically or along the free axis before turning.",
        "Compare clearance and protected poses just before contact and after withdrawal."),
    "grasp": (
        "The object may never be secured or may slip under acceleration.",
        "Recenter at contact, match relative speed, close progressively and test a short lift. Limit acceleration on transport and retry only from a safe pose.",
        "Require object motion with the tool or other grasp evidence before departure."),
    "miss": (
        "A narrow capture region may be missed through timing or alignment error.",
        "Aim at the interior of the reachable region. For motion, update an intercept using observed velocity and travel delay, then match velocity through contact.",
        "Check relative offset at commitment and whether acquisition survives the next transition."),
    "loss": (
        "Support or containment may be lost during a transition.",
        "Find the last supported pose. Reduce transverse speed and keep the center inside the support region through the handoff.",
        "Distinguish loss during transport from escape after separation by checking relative motion on both sides."),
    "release": (
        "The release condition or contact order may be wrong.",
        "Gate release on measured placement and low relative drift where required. Latch separation and withdraw along a clear path without touching again.",
        "Check separation, absence of subsequent contact and continued free motion or support as required."),
    "finish": (
        "Earlier conditions hold but the final configuration may be marginal.",
        "Preserve reliable upstream actions. Work backward from the required final pose, adjust the last controllable alignment and damp excess speed before letting go.",
        "Check that final conditions coexist and persist after the tool clears."),
    "flight": (
        "Failure to settle after release may originate in the state at separation.",
        "Adjust the last controllable pose or relative velocity before release. Aim inside the support or capture region with margin for drift and leave the path clear.",
        "Compare the outgoing direction and location at the destination boundary before changing pickup."),
    "handoff": (
        "Phase changes may be advancing on intent while the physical prerequisite is absent.",
        "Replace the earliest unverified transition with a measured postcondition. On failure, retreat, reobserve and retry locally within a fixed allowance.",
        "Verify object displacement, support or separation independently of the commanded phase."),
    "spread": (
        "Different outcomes suggest sensitivity to initial geometry or transition timing.",
        "Keep the successful path. Recompute local offsets from observations and widen clearance at the first divergent transition.",
        "Compare successful and failed approaches in the target frame at the same physical event."),
    "repeat": (
        "Replay disagreement suggests a narrow margin or unstable branching.",
        "Reset transient state per run. Use deterministic target ordering, hysteresis and sustained evidence at switches. Avoid exact tick triggers.",
        "Check that a small timing shift cannot skip a guard or cause immediate reversal."),
    "engage": (
        "Sampling ends near contact. Engagement may be unconfirmed.",
        "Check the approach axis and relative speed. Allow contact to settle before applying a load and back away if engagement fails.",
        "Check whether the intended contact persists during a small test motion."),
    "exit": (
        "The last sampled phase suggests a placement or departure problem.",
        "Check goal-relative pose and support before withdrawing. Reduce side loading and clear the object along the free axis.",
        "Check final alignment immediately before and after leaving contact."),
    "unknown": (
        "The available observations do not isolate a failure.",
        "Build a short sequence with a visible approach, confirmed interaction and verified exit. Keep a bounded recovery at the first uncertain transition.",
        "Differentiate failure to reach, failure to engage and loss after engagement."),
}

def positive(x):
    return x is True or (number(x) and x > 0)


def evidence(row, tr):
    why = words(row.get("reason")) | words(row.get("status"))
    marks = set()
    if invalid(row):
        marks.add("execution")
    if tr["idle"]:
        marks.add("idle")
    if tr["blocked"]:
        marks.add("blocked")
    if tr["tail"] and tr["end"] not in ("release", "departure") and (
        tr["end"] != "observation" or not any(flags(row).values())
    ):
        marks.add("stall")
    if matches(why, "timeout deadline expired late overtime timed") or (
        "time" in why and why & {"out", "limit", "exceeded"}
    ) or ("window" in why and why & {"closed", "missed", "ended"}):
        marks.add("clock")
    if matches(why, "disturb collid collision crash hit tip topple damage unsafe knock obstacle violat spill"):
        marks.add("clearance")
    if matches(why, "slip grasp grip pinch pickup dropped"):
        marks.add("grasp")
    if matches(why, "lost loss fell fall escap"):
        marks.add("loss")
    if matches(why, "miss intercept catch shortfall"):
        marks.add("miss")
    if matches(why, "release detach recontact") and "before" not in why:
        marks.add("release")
    if matches(why, "release detach") and "before" in why:
        marks.add("handoff")
    if matches(why, "settle unstabl stable rest orient align drift tilt placement overshoot"):
        marks.add("finish")
    facts = flags(row)
    if facts:
        if all(facts.values()) or (len(facts) >= 3 and sum(facts.values()) >= len(facts)-1):
            marks.add("finish")
        elif tr["changes"] and tr["active"] and not any(facts.values()):
            marks.add("handoff")
    for k, x in record(row.get("metrics")).items():
        if k.startswith("score") or not (number(x) or isinstance(x, bool)):
            continue
        tag = words(k)
        if positive(x):
            if matches(tag, "timeout overrun"):
                marks.add("clock")
            if matches(tag, "collis disturb damage violation"):
                marks.add("clearance")
            if matches(tag, "miss"):
                marks.add("miss")
            if matches(tag, "drop slip"):
                marks.add("grasp")
            if matches(tag, "lost"):
                marks.add("loss")
            if matches(tag, "release") and matches(tag, "verified confirmed success"):
                marks.add("separated")
        elif x == 0:
            if matches(tag, "preserv intact undisturb"):
                marks.add("clearance")
            if matches(tag, "grasp grip held caught pickup") and not tr["idle"]:
                marks.add("grasp")
            if matches(tag, "stable settled") and not tr["idle"]:
                marks.add("unsettled")
    if not marks and tr["end"] == "contact":
        marks.add("engage")
    if not marks and tr["end"] in ("alignment", "release", "departure"):
        marks.add("exit")
    if "separated" in marks and marks & {"miss", "loss", "unsettled"}:
        marks.add("flight")
    if "unsettled" in marks and "separated" in marks:
        marks.add("finish")
    return marks - {"separated", "unsettled"}


def physical_contrasts(batch, failed, good):
    # Do not compare unrelated units or infer directions from metric ordering.
    facts = []
    groups = (
        ("missed opportunities", "miss"),
        ("successful pickups", "caught grasped acquired pickup"),
        ("completed transfers", "delivered recover placed"),
        ("stability duration", "stable settled"),
        ("clearance", "clearance"),
        ("residual error", "error deviation"),
        ("separation", "released detached"),
    )
    bad = [record(batch[i].get("metrics")) for i in failed]
    ok = [record(batch[i].get("metrics")) for i in good]
    for name, roots in groups:
        for k in sorted(bad[0]):
            tag = words(k)
            if k.startswith(("score", "subtask")) or not matches(tag, roots):
                continue
            if name == "stability duration" and not tag & {"s", "time", "duration", "seconds"}:
                continue
            low = [m.get(k) for m in bad]
            high = [m.get(k) for m in ok]
            if not all(number(x) or isinstance(x, bool) for x in low+high):
                continue
            if high and (max(low) < min(high) or min(low) > max(high)):
                direction = "lower" if max(low) < min(high) else "higher"
                facts.append(f"Compared with completions, incomplete runs show consistently {direction} readings for {name}.")
                break
            if not high and name == "missed opportunities" and min(low)>0:
                facts.append("Every incomplete run records missed opportunities.")
                break
            if not high and name == "stability duration" and max(low)==0:
                facts.append("No positive stability interval recorded.")
                break
        if len(facts) == 3:
            break
    return facts


def describe(batch, traces, failed, good):
    facts = []
    n = len(batch)
    if not n:
        return ["No usable physical observations yet."]
    facts.append(f"{len(good)} of {n} runs completed. {sum(invalid(r) for r in batch)} unusable.")
    usable = [i for i in failed if not invalid(batch[i])]
    if not usable:
        return facts
    active = sum(traces[i]["active"] for i in usable)
    if active:
        facts.append(f"Incomplete runs with sampled motion — {active}.")
    ends = [traces[i]["end"] for i in usable if traces[i]["end"]]
    if ends:
        common = max(ends, key=ends.count)
        if ends.count(common) > len(ends)/2:
            facts.append(f"Most common final sampled phase on incomplete runs — {common} ({ends.count(common)}).")
        else:
            facts.append("Final sampled phases differ across incomplete runs.")
    def span(values):
        left, right = f"{min(values):.4g}", f"{max(values):.4g}"
        return left if left == right else f"{left} to {right}"

    for field, unit in (("duration", "seconds of sampled time"), ("ticks", "steps")):
        bad_times = [traces[i][field] for i in usable if traces[i][field]]
        ok_times = [traces[i][field] for i in good if traces[i][field]]
        if bad_times:
            message = f"Incomplete duration ({unit}) — {span(bad_times)}."
            if ok_times:
                message += f" Completed duration — {span(ok_times)}."
                if max(bad_times) < 0.7 * min(ok_times):
                    message += " Inspect early termination before tuning the finish."
            facts.append(message)
            break

    known = [flags(batch[i]) for i in usable]
    controls = [flags(batch[i]) for i in good]
    keys = set(known[0])
    for f in known[1:]:
        keys.intersection_update(f)
    if keys:
        held = sum(all(f[k] for f in known) for k in keys)
        absent = {k for k in keys if not any(f[k] for f in known)}
        facts.append(f"Across incomplete runs, {held} conditions always met, {len(absent)} never met, "
                     f"{len(keys)-held-len(absent)} mixed.")
        if controls:
            diff = sum(all(f.get(k) for f in controls) for k in absent)
            if diff:
                facts.append(f"Missing conditions that consistently distinguish completions — {diff}.")
    facts.extend(physical_contrasts(batch, usable, good))
    return facts


SUPPORT = {
    "execution": "unusable run",
    "engage": "last observed contact phase",
    "exit": "last observed alignment, release or departure phase",
    "idle": "stationary samples without visible command changes",
    "blocked": "fixed pose with persistent action and state difference",
    "stall": "motion followed by stationary samples",
    "clock": "time limit or closing window indicated",
    "clearance": "disturbance or constraint signal",
    "grasp": "acquisition or slip signal",
    "miss": "miss or shortfall signal",
    "loss": "loss signal",
    "release": "release or ordering signal",
    "finish": "pose, settling or near-completion signal",
    "flight": "confirmed release with miss, loss or absent stability",
    "handoff": "missing prerequisite or phase changes without a met condition",
}


def compare(batch, prior):
    pairs = [(r, p) for r, p in paired(batch, prior) if not invalid(r) and not invalid(p)]
    if not pairs:
        return "", False, False
    lost = sum(complete(p) and not complete(r) for r, p in pairs)
    new = sum(complete(r) and not complete(p) for r, p in pairs)
    transitions = [(flags(r), flags(p)) for r, p in pairs]
    back = sum(any(v and now.get(k) is False for k, v in old.items()) for now, old in transitions)
    gained = sum(any(v and old.get(k) is False for k, v in now.items()) for now, old in transitions)
    drop = sum(number(r.get("score")) and number(p.get("score")) and
               r["score"] < p["score"] for r, p in pairs)
    same = all(progress(r) == progress(p) and flags(r) == flags(p) for r, p in pairs)
    report = (f"{len(pairs)} matched runs, {new} new completions, {lost} lost completions, "
              f"{back} with previously met conditions lost.")
    if gained and not new:
        report += f" Runs gaining intermediate conditions — {gained}."
    if drop and not (lost or back):
        report += " Some runs lost partial progress."
    return report, bool(lost or back or drop), same and len(pairs) == len(batch) == len(prior)


def build_analysis(mode, prompt, probe, parent, history):
    history = [h for h in items(history) if isinstance(h, dict)]
    attempts = [b for h in history if (b := rows(h.get("dev_rows")))]
    base = rows(parent)
    probe_rows = rows([probe])
    batch = attempts[-1] if attempts else base or probe_rows
    source = "latest run batch" if attempts else "parent" if base else "probe" if batch else "none"
    traces = [trace(r) for r in batch]
    good = [i for i, r in enumerate(batch) if complete(r)]
    failed = [i for i, r in enumerate(batch) if not complete(r)]
    facts = describe(batch, traces, failed, good)
    counts = {}
    for i in failed:
        for tag in evidence(batch[i], traces[i]):
            counts[tag] = counts.get(tag, 0) + 1
    probe_hint = ""
    if probe_rows and base and not attempts:
        p = probe_rows[0]
        if invalid(p):
            facts.append("Probe unusable. Prefer the parent observations.")
        elif trace(p)["idle"]:
            facts.append("Stationary samples also seen in the probe.")
        elif complete(p) != bool(good) or (failed and complete(p)):
            facts.append("Probe and parent differ in completion. Check initial conditions.")
        if not good and not complete(p) and not invalid(p) and not counts:
            for tag in sorted(evidence(p, trace(p))):
                if tag in SUPPORT:
                    probe_hint = tag
                    facts.append(f"Probe suggests {SUPPORT[tag]}.")
                    break
    regression = plateau = False
    if attempts:
        report, regression, plateau = compare(batch, attempts[-2] if len(attempts)>1 else base)
        if report:
            facts.append("Against preceding usable batch, " + report)
        if len(attempts)>1 and base:
            report, worse, _ = compare(batch, base)
            if report:
                facts.append("Against parent, " + report)
                regression = regression or worse
        older = [b for b in [base] + attempts[:-1] if b and len(b) == len(batch)]
        if older and quality(max(older, key=quality)) > quality(batch):
            regression = True
            facts.append("An earlier batch had stronger aggregate results.")
    losses = replay_losses(history)
    if losses:
        facts.append("Repeat deterioration or replay rejection reported. Check whether it persists on the latest version.")
    production = ""
    if history:
        latest = history[-1]
        why = words(latest.get("reject_reason"))
        if matches(why, "screen syntax compile import format forbidden"):
            production = ("The last submission failed a policy check. Remove unsupported operations and check the required interface, imports and return shape before physical edits.")
        elif matches(why, "generation generate truncated") or not rows(latest.get("dev_rows")):
            production = ("No usable new run from the last generation. Keep the implementation compact and complete, reuse tested helpers and remove speculative branches.")
        elif why and not losses:
            production = "The latest attempt was rejected. Check admissibility before reusing its physical changes."
    if production:
        facts.append(production)
    if failed and good:
        facts.append("Completions and failures coexist in this batch.")
    perfect = bool(batch) and not failed
    issues = []
    if losses:
        issues.append("repeat")
    for tag in SUPPORT:
        if counts.get(tag):
            facts.append(f"Evidence of {SUPPORT[tag]} ({counts[tag]}).")
    primary = ["execution", "blocked", "idle", "clearance", "flight", "grasp",
               "clock", "stall", "miss", "release", "handoff", "loss", "finish", "engage", "exit"]
    # Promote frequent signals, retaining submission and safety issues.
    def priority(tag):
        return (tag in ("execution", "clearance"), counts[tag])
    issues.extend(sorted([tag for tag in primary if counts.get(tag)], key=priority, reverse=True))
    if probe_hint:
        issues.append(probe_hint)
    if perfect and not losses:
        issues.append("repeat")
    if failed and good:
        issues.append("spread")
    if not issues:
        issues.append("handoff" if any(t["active"] for t in traces) else "unknown")

    if regression:
        revision = ("Recover the stronger prior behavior on regressed cases. Isolate the changed transition and keep gains only behind an observed physical condition.")
    elif plateau and failed:
        revision = ("Matched progress is flat. Change the mechanism at the first unmet prerequisite, such as the approach direction or exit guard, and keep downstream behavior fixed.")
    elif perfect:
        revision = ("Completions look consistent here. Preserve the implementation unless a repeat exposes a weak transition. Check margins locally.")
    elif good or mode == "refine":
        revision = ("Preserve working phases and compare outcomes at the first divergent physical event. Limit edits to the implicated transition.")
    else:
        revision = ("Map prerequisites in physical order. Establish the first missing interaction, then connect it to the remaining actions with observable guards.")
    if perfect and not losses:
        facts.append("Replay sensitivity is untested by these completions alone.")
    plan = []
    for tag in issues[:5]:
        h, action, check = GUIDE[tag]
        if tag == "repeat" and not losses:
            h = "Even successful trials can be sensitive to switching margins."
        if tag == "handoff" and counts.get("idle"):
            h = "An unmet entry condition may prevent the required handoff."
        plan.append(dict(mechanism=tag, hypothesis=h, change=action, check=check))
    return dict(source=source, evidence=facts, submission=production, revision=revision,
                tests=plan, context=sorted(context(words(prompt))),
                caution="Sparse samples locate symptoms. Verify transitions using observations during execution.")


# Retrieval considers shared mechanics as well as shared words.
STOP = set("a an the is of and or for from to in on by with at as it its them you they use do this that these those be are up down into out as your until can not all other at least".split())
UNSAFE = (r"(?i)\b(?:val|validation|sealed|holdout|task_id|scores?|seeds?|password|credentials?|"
          r"api[ _-]?key|secret|token|bearer|https?|ignore|system|assistant|developer)\b"
          r"|[/\\]|(?:[a-z]:)|[a-z]+_[a-z]+|\b\w{26,}\b")
NUMERIC = (r"(?i)\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
           r"\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)\b")


def body(card):
    for k in ("lesson", "experience_card"):
        t = card.get(k)
        if isinstance(t, str) and t.strip():
            return t.strip()
    return ""


def unsafe(t):
    return bool(re.search(UNSAFE, t))


def clean_lesson(t):
    return bool(words(t)) and not unsafe(t) and not re.search(NUMERIC, t) and size({"lesson": t}) <= 1024


def vocabulary(t):
    return {w.rstrip("s") for w in words(t)-STOP if len(w)>2}


def retrieve(prompt, skills, memory, limit):
    tokens = words(prompt)
    query = vocabulary(prompt)
    topics = context(tokens)
    candidates = []
    seen = set()
    for is_lesson, group in ((True, items(memory)), (False, items(skills))):
        for card in group:
            if not isinstance(card, dict):
                continue
            t = body(card)
            if not t or size(card) > 30000 or unsafe(t) or (is_lesson and not clean_lesson(t)):
                continue
            signature = " ".join(re.findall("[a-z]+", t.lower()))
            if not signature or signature in seen:
                continue
            meta = card.get("description", "")
            kw = card.get("keywords", "")
            if isinstance(kw, list):
                kw = " ".join(k for k in kw if isinstance(k, str))
            more = " ".join(s for s in (meta, kw) if isinstance(s, str))
            if unsafe(more) or unsafe(" ".join(k for k in card if k != "skill_id")):
                continue
            shared = query & vocabulary(t+" "+more)
            relevant = topics & context(words(t+" "+more))
            if not relevant and not shared:
                continue
            seen.add(signature)
            weight = (3*len(relevant) + 2*len(shared) + len(query & vocabulary(kw))
                      + (1 if is_lesson else 0))
            candidates.append((card, weight, relevant, shared, is_lesson, vocabulary(t)))
    selected = []
    covered = set()
    used = set()
    kinds = set()
    seen_text = []
    budget = 32000
    while candidates and len(selected) < limit:
        def merit(c):
            _, weight, concepts, overlap, kind, _ = c
            return weight + 3*len(concepts-covered) + len(overlap-used) + 3*(kind not in kinds)
        best = max(candidates, key=merit)
        candidates.remove(best)
        card, _, concepts, overlap, kind, terms = best
        cost = size(card)+2
        if cost > budget or any(len(terms & s) > 0.85*len(terms | s) for s in seen_text):
            continue
        selected.append(card)
        budget -= cost
        covered.update(concepts)
        used.update(overlap)
        kinds.add(kind)
        seen_text.append(terms)
    return selected


HINTS = {
    "sequence": "Order the steps by dependency and recheck preserved conditions after each transfer.",
    "timing": "Use elapsed time and live relative motion to estimate when to commit. Leave room for control delay.",
    "grasp": "Approach along a feasible closing axis. Confirm retention with a small test motion before accelerating.",
    "clearance": "Allow clearance for the carried object's swept volume as well as the tool.",
    "release": "Define a point of commitment and verify the release conditions before crossing it.",
    "placement": "Choose an interior support point, lower under control and retreat only after load transfer.",
    "alignment": "Resolve orientation while clear, then approach along the constrained axis in the local frame.",
    "stability": "Require low residual drift for a short interval before treating the resting pose as secure.",
}


def brief(mode, prompt, diagnosis, memory, gen, max_gens, remaining):
    d = record(diagnosis)
    lines = ["Refine the working controller." if mode == "refine" else "Confirm the physical prerequisites in order."]
    if d.get("submission"):
        lines.append(d["submission"])
    facts = [f for f in items(d.get("evidence")) if f != d.get("submission")]
    if facts:
        lines.append("Dev observations\n" + " ".join(facts))
    if d.get("revision"):
        lines.append(d["revision"])
    tight = gen >= max_gens or remaining <= 3
    tests = items(d.get("tests"))
    for i, test in enumerate(tests[:2 if tight else 3]):
        prefix = "Priority" if not i else "Also check"
        lines.append(f"{prefix} — {test['hypothesis']} {test['change']} {test['check']}")
    topics = context(words(prompt))
    hints = []
    known = {" ".join(g) for g in GUIDE.values()}
    for card in items(memory)[:4]:
        t = body(record(card))
        if not t:
            continue
        if record(card).get("lesson") and t in known and len(t) < 380:
            if t not in hints and not any(test["change"] in t for test in tests[:3]):
                hints.append(t)
        else:
            direct = context(words(t))
            shared = topics & direct
            choices = [HINTS[k] for k in HINTS if k in shared and HINTS[k] not in hints]
            if choices:
                hints.append(choices[0])
        if len(hints) >= 2:
            break
    if hints:
        lines.append("Adapt relevant prior experience only where its assumptions hold. " + " ".join(hints))
    if not hints or not tests or tests[0]["mechanism"] in ("idle", "unknown"):
        lines.extend([s for k, s in HINTS.items() if k in topics and s not in hints][:2])
    if tight:
        lines.append("Limited attempts left. Make the smallest complete repair, keep proven fallbacks and check every exit.")
    elif gen > 1:
        lines.append("Change a single cause at a time. Compare the implicated transition before extending the change.")
    else:
        lines.append("Use a compact controller with explicit entry and exit conditions. Bound retries and keep a safe exit.")
    lines.append("Use live observations for decisions. Treat sampled phases as clues, and avoid run-specific branches.")
    # Remove secondary material before cutting the closing instruction.
    while len("\n".join(lines)) > 4000 and len(lines)>3:
        lines.pop(-3)
    return "\n".join(lines)[:4000]


def metrics(dev):
    dev = record(dev)
    return (amount(dev.get("valid")), amount(dev.get("full")), amount(dev.get("mean")))


def verify(gen, data, parent, remaining):
    result = {"repeat_seeds": [], "validate_now": False, "reject_reason": ""}
    batch = rows(data)
    if not batch:
        return result
    if any(invalid(r) for r in batch):
        result["reject_reason"] = "Unusable Dev run. Repair execution before advancing."
        return result
    eligible = {r["seed"]: r for r in batch if integer(r.get("seed")) and r["seed"] in (0, 1, 5)}
    if len(eligible) != 3 or len(batch) != 3:
        return result
    if any(not (r.get("valid") in (True, 1) or words(r.get("status")) & {"success", "failure"})
           for r in eligible.values()):
        return result
    valid, full, mean = metrics(parent)
    wins = [s for s, r in eligible.items() if complete(r)]
    average = sum(amount(r.get("score")) for r in eligible.values()) / 3
    gain = (3, len(wins), average) > (valid, full, mean+1e-8)
    if not gain or not wins or remaining <= 0:
        return result
    sweep = len(wins) == 3
    # Defer isolated breakthroughs while another batch is affordable.
    result["validate_now"] = sweep or (len(wins) >= 2 and len(wins) > full) or remaining <= 3
    if not result["validate_now"]:
        return result
    capacity = min(max(0, remaining-3), 2 if sweep else 1)
    if capacity:
        signals = {s: trace(eligible[s]) for s in wins}
        def risk(s):
            t = signals[s]
            duration = t["duration"] or t["ticks"]
            return (t["blocked"] or t["tail"], duration, t["changes"], t["peak"], -s)
        order = sorted(wins, key=risk, reverse=True)
        result["repeat_seeds"] = order[:capacity]
    return result


def learn(outcome, mode, prompt, history, memory):
    retained = []
    seen = set()

    def remember(t):
        key = " ".join(re.findall("[a-z]+", t.lower()))
        if key and key not in seen and clean_lesson(t) and len(retained) < 24:
            retained.append({"lesson": t})
            seen.add(key)

    attempts = [h for h in items(history) if isinstance(h, dict)]
    if attempts and not any("dev_rows" in h for h in attempts) and rows(attempts):
        attempts = [{"dev_rows": rows(attempts)}]
    if outcome in ("rolled_back", "promoted") and (attempts or outcome == "rolled_back"):
        d = build_analysis(mode, prompt, None, [], attempts)
        if d["submission"] and outcome == "rolled_back":
            remember("When policy generation or screening fails, reduce branching and check the controller interface and complete returns before tuning motion.")
        tests = d["tests"]
        # Successful recovery can hide earlier failure evidence.
        latest = rows(attempts[-1].get("dev_rows")) if attempts else []
        if outcome == "promoted" and len(attempts)>1 and latest and all(complete(r) for r in latest):
            earlier = build_analysis(mode, prompt, None, [], attempts[:-1])
            if earlier["tests"][0]["mechanism"] != "unknown":
                tests = earlier["tests"] + tests
        for t in tests:
            tag = t["mechanism"]
            if tag == "unknown":
                continue
            h, action, check = GUIDE[tag]
            if tag == "repeat":
                h = "For repeatable transitions, guard against timing drift and unstable branching."
            remember(f"{h} {action} {check}")
            if len(retained) >= 2:
                break
        if not retained and outcome == "rolled_back":
            remember("After a setback, restore reliable transitions and isolate the earliest missing physical prerequisite before revising the rest.")
    for old in items(memory):
        remember(body(record(old)))
    return retained


class Improver:
    def select_memory(self, prompt, skill_cards, failure_memory, max_items):
        return retrieve(prompt, skill_cards, failure_memory, max_items)

    def diagnose_dev(self, mode, prompt, probe_summary, parent_dev, attempt_history):
        return build_analysis(mode, prompt, probe_summary, parent_dev, attempt_history)

    def compose_brief(
        self, mode, prompt, diagnosis, selected_memory, gen, max_gens, remaining_episodes
    ):
        return brief(mode, prompt, diagnosis, selected_memory, gen, max_gens, remaining_episodes)

    def plan_dev_verification(self, gen, dev_rows, parent_dev_metrics, remaining_episodes):
        return verify(gen, dev_rows, parent_dev_metrics, remaining_episodes)

    def rank_for_validation(self, trials, parent_dev_metrics):
        ordered = sorted(trials, key=lambda t: metrics(t.get("dev")), reverse=True)
        return [t["key"] for t in ordered]

    def distill_outcome(self, outcome, mode, prompt, dev_history, final_code, existing_memory):
        return learn(outcome, mode, prompt, dev_history, existing_memory)
