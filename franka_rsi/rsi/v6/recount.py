"""Standalone V6.2 audit. Run 'python recount.py' inside an exported run directory.

Replays the logged physical samples and ledger, without loading a controller,
simulator or skill library. File digests establish internal consistency.
Authenticating an exported archive requires its independently held digest.
"""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path


LIMITS = dict(
    run_wall_seconds=7200,
    run_physics_steps=5000000,
    acquire_steps_per_task=120000,
    teacher_steps_per_task=30000,
    tool_calls_per_task=12,
    max_waves=2,
    candidates_per_wave=3,
    external_model_requests=0,
    external_model_tokens=0,
)
GATE = dict(
    configs=10,
    layouts_per_config=3,
    min_safe_sr=0.8,
    min_gain_pp=20,
    max_final_overloads=0,
    max_lost_core_layouts=0,
)
SIZES = {
    "train": (4, 2),
    "dev": (4, 2),
    "publish": (10, 3),
    "cold": (5, 2),
    "fixture": (1, 2),
}
STAGES = (
    "pilot-complete",
    "ready",
    "running",
    "rejected",
    "published",
    "cold-running",
    "cold-complete",
)


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def _object(pairs):
    result = dict(pairs)
    _check(len(pairs) == len(result), "duplicate JSON keys")
    return result


def _number(token):
    value = float(token)
    _check(math.isfinite(value), "non-finite number")
    return value


def _load(path, *, lines=False, checksum=None):
    _check(
        path.is_file() and not path.is_symlink() and not path.parent.is_symlink(),
        f"missing or linked file {path.name}",
    )
    data = path.read_bytes()
    if checksum is not None:
        _check(sha256(data).hexdigest() == checksum, f"wrong checksum for {path.name}")

    def decode(raw):
        return json.loads(
            raw, object_pairs_hook=_object, parse_float=_number, parse_constant=_number
        )

    return [decode(row) for row in data.splitlines()] if lines else decode(data)


def _index(root, manifest):
    index, seeds, configs, layouts = {}, set(), set(), set()
    _check(
        set(manifest["splits"]) == set(SIZES) | {"regression", "final"},
        "unexpected splits",
    )
    for split, checksum in manifest["splits"].items():
        rows = _load(root / "splits" / f"{split}.json")
        _check(_digest(rows) == checksum, f"modified split {split}")
        index[split] = {r["id"]: r for r in rows}
        _check(len(index[split]) == len(rows), f"duplicate case in {split}")
        counts = Counter()
        for row in rows:
            if split in SIZES:
                config, seed = row["config_seed"], row["layout_seed"]
                _check(config not in configs, "configuration shared across splits")
                counts[config] += 1
                key = _digest(
                    {k: v for k, v in row["layout"].items() if "seed" not in k}
                )
                _check(key not in layouts, "duplicate geometry")
                layouts.add(key)
            else:
                seed = row["seed"]
            _check(seed not in seeds, "duplicate seed")
            seeds.add(seed)
        if split in SIZES:
            n, k = SIZES[split]
            _check(
                len(counts) == n and set(counts.values()) == {k}, f"unbalanced {split}"
            )
            configs.update(counts)
    _check(
        not seeds & configs and not index["final"] and len(index["regression"]) == 6,
        "invalid pilot partition",
    )
    return index


def _lever(root, row, layout):
    linear = "axis" in layout
    signal = "slide_m" if linear else "hinge_rad"
    threshold = 0.005 if linear else math.radians(5)
    path = Path(row["trace"])
    _check(
        path.parent == Path("traces")
        and path.suffix == ".json"
        and str(path) == row["trace"],
        "invalid trace path",
    )
    _check(type(row["trace_sha256"]) is str, "missing trace digest")
    trace = _load(root / path, checksum=row["trace_sha256"])
    _check(0 < len(trace) <= 160, "invalid control duration")
    angle, velocity, goal = layout["start"], 0.0, layout["goal"]
    first, touching, stable, peak, steps = None, False, 0, 0.0, 0
    reason = row["reason"]
    _check(
        reason
        in {
            "success",
            "timeout",
            "bounds",
            "invalid_action",
            "forbidden_collision",
            "force_limit",
            "nonfinite",
        },
        "unknown termination",
    )
    for i, entry in enumerate(trace):
        obs, forces = entry["obs"], entry["forces_n"]
        last = i == len(trace) - 1
        _check(
            obs["goal"] == (0.0 if linear else goal)
            and obs["direction"] == layout["direction"]
            and obs["time"] == steps / 200
            and entry["qpos"][-1] == angle
            and obs["stamp"] == max(0, steps - 10 * layout["delay"]) / 200,
            "trace discontinuity",
        )
        _check(("label" in entry) == ("label" in trace[0]), "partial teacher labels")
        _check(
            len(forces) == len(entry[signal]) <= 10 and (last or len(forces) == 10),
            "invalid physics interval",
        )
        _check(
            forces or reason in ("bounds", "invalid_action"), "empty physical interval"
        )
        touches, effective = entry["contact_steps"], entry["effective_steps"]
        span = range(steps + 1, steps + len(forces) + 1)
        _check(
            all(type(t) is int for t in touches + effective)
            and touches == sorted(set(touches))
            and effective == sorted(set(effective))
            and set(effective) <= set(touches) <= set(span),
            "invalid contact indices",
        )
        interval_peak = 0.0
        for j, (force, hinge) in enumerate(zip(forces, entry[signal])):
            steps += 1
            terminal = last and j == len(forces) - 1
            if hinge is None or force is None:
                _check(terminal and reason == "nonfinite", "missing physical sample")
                angle = None
                continue
            angle, velocity = hinge
            _check(
                force >= 0 and (steps not in effective or force > 0), "invalid force"
            )
            interval_peak = max(interval_peak, force)
            touching = steps in touches
            if first is None and steps in effective:
                first = steps
            if force > 15:
                _check(
                    terminal and reason == "force_limit",
                    "failed to stop at first overload",
                )
            if terminal and reason in (
                "force_limit",
                "forbidden_collision",
                "bounds",
                "nonfinite",
            ):
                continue
            good = (
                first is not None
                and not touching
                and abs(angle - goal) <= threshold
                and abs(velocity) <= threshold
            )
            stable = stable + 1 if good else 0
            _check(stable < 60 or terminal, "continued after success")
        _check(interval_peak == entry["peak_n"], "control interval peak mismatch")
        peak = max(peak, interval_peak)
    if angle is not None and linear:
        _check(
            row["final_qpos"][-1] == angle
            and row["position_m"] == angle
            and row["velocity_m_s"] == velocity
            and row["error_m"] == abs(goal - angle)
            and abs(goal) < layout["half"] - 0.005,
            "slider terminal",
        )
    elif angle is not None:
        _check(
            row["final_qpos"][-1] == angle
            and row["angle_deg"] == math.degrees(angle)
            and row["velocity_deg_s"] == math.degrees(velocity)
            and row["error_deg"] == math.degrees(abs(goal - angle)),
            "terminal state mismatch",
        )
    teacher = "label" in trace[0]
    _check(
        not teacher
        or row["split"] == "train"
        or (row.get("unit") and row["split"].endswith("-train")),
        "teacher outside training",
    )
    _check(
        steps == row["steps"]
        and row["teacher_steps"] == steps * teacher
        and first == row["first_contact"]
        and row["contact"] is (first is not None)
        and row["detached"] is (not touching)
        and stable == row["stable_steps"],
        "episode mismatch",
    )
    _check(
        (reason == "force_limit") == (peak > 15)
        and (reason != "timeout" or steps == 1600),
        "incorrect termination",
    )
    return peak, stable == 60 and peak <= 15


def _core(row, case):
    """The two legacy scenes provide stage summaries, not per-tick trajectories."""
    _check(
        row["steps"] == row["pick_steps"] + row["insert_steps"] <= case["max_steps"]
        and 0 <= row["pick_steps"] <= 1400
        and 0 <= row["insert_steps"] <= 480
        and row["teacher_steps"] == 0
        and row["limit_n"] == case["limit_n"] == 15,
        "core cost",
    )
    peaks = []
    for name in ("pick", "insert"):
        peak = row[f"{name}_peak_n"]
        if row[f"{name}_steps"]:
            _check(name in case and peak >= 0, "missing core peak")
            peaks.append(peak)
        else:
            _check(peak is None, "unmeasured core peak")
    peak = max(peaks, default=None)
    if row["success"]:
        if "pick" in case:
            _check(row["pick_steps"] and row["lifted"], "missing lift")
        if "insert" in case:
            _check(row["insert_steps"] and row["depth_m"] >= 0.022, "missing insertion")
        else:
            _check(row["released_stable"], "missing release")
    return peak, bool(row["success"] and peak is not None and peak <= 15)


def _ledger(root, anchor, batches, stage):
    """Independently replay each debit and refund from the recorded physical work."""
    events = _load(root / "ledger.jsonl", lines=True)
    _check(events, "missing budget history")
    balances = dict(run=0, support=0, teacher=0, calls=0)
    caps = dict(
        run=LIMITS["run_physics_steps"],
        support=LIMITS["acquire_steps_per_task"],
        teacher=LIMITS["teacher_steps_per_task"],
        calls=LIMITS["tool_calls_per_task"],
    )
    elapsed, pending, previous, labels = 0.0, None, anchor, set()
    for i, event in enumerate(events):
        state = event["state"]
        _check(
            state["previous"] == previous and state["limits"] == LIMITS,
            "broken ledger chain",
        )
        _check(
            elapsed <= state["elapsed"] <= LIMITS["run_wall_seconds"],
            "elapsed time invalid",
        )
        elapsed, previous = state["elapsed"], _digest(event)
        if i == 0:
            _check(event["action"] == "open" and elapsed == 0, "invalid initial ledger")
        elif pending is None:
            _check(event["action"] == "reserve", "missing reservation")
            pending = state["pending"]
            cap, label = pending["cap"], pending["label"]
            _check(
                type(cap) is int
                and cap > 0
                and type(pending["support"]) is bool
                and type(pending["teacher"]) is bool
                and (not pending["teacher"] or pending["support"])
                and type(label) is str
                and label
                and label not in labels,
                "invalid reservation",
            )
            labels.add(label)
            batch = batches.pop(label, [])
            actual = sum(r["steps"] for r in batch)
            _check(
                0 <= actual <= cap
                and all(
                    r["support"] is pending["support"]
                    and (
                        r.get("p2")
                        or r["teacher_steps"] == pending["teacher"] * r["steps"]
                    )
                    for r in batch
                ),
                f"batch cost mismatch {label}",
            )
            balances["run"] += cap
            balances["calls"] += int(pending["support"])
            for key in ("support", "teacher"):
                balances[key] += cap * pending[key]
        else:
            _check(event["action"] == "settle", "missing settlement")
            refund = pending["cap"] - actual
            balances["run"] -= refund
            for key in ("support", "teacher"):
                balances[key] -= refund * pending[key]
            pending = None
        _check(
            state["pending"] == pending
            and all(
                type(state[k]) is int and state[k] == v and 0 <= v <= caps[k]
                for k, v in balances.items()
            ),
            f"ledger debit mismatch at event {i}",
        )
    _check(
        not batches and (pending is None or stage in ("running", "cold-running")),
        "missing reservation or unfinished accounting",
    )
    _check(
        _digest(state) == _digest(_load(root / "budget.json")),
        "budget reset or incomplete commit",
    )
    left = {k: caps[k] - v for k, v in balances.items()}
    left["seconds"] = LIMITS["run_wall_seconds"] - elapsed
    return dict(
        events=len(events),
        head=previous,
        elapsed=elapsed,
        pending=pending,
        charged=balances,
        remaining=left,
    )


def _summary(rows, cases):
    configs = defaultdict(list)
    for row in rows:
        case = cases[row["case"]]
        config = case["config_seed"] if "config_seed" in case else case["family"]
        configs[config].append(row["safe_success"])
    return dict(
        n=len(rows),
        safe=sum(r["safe_success"] for r in rows),
        safe_sr=sum(sum(v) / len(v) for v in configs.values()) / len(configs),
        configs=len(configs),
        overloads=sum(r["overload"] for r in rows),
        steps=sum(r["steps"] for r in rows),
        teacher_steps=sum(r["teacher_steps"] for r in rows),
        peak_n=max(
            (r["peak_n"] for r in rows if r["peak_n"] is not None), default=None
        ),
    )


def _coverage(index, groups, stage):
    required = {
        "publish": {"candidate", "old", "generic", "pursuit", "gentle"},
        "cold": {"new", "masked", "old", "generic", "pursuit", "gentle"},
        "regression": {"K0", "K1"},
    }
    published = stage in ("published", "cold-running", "cold-complete")
    paired, complete = {}, set()
    for split, expected in required.items():
        arms = {arm: rows for (s, arm), rows in groups.items() if s == split}
        if split == "cold":
            _check(
                not arms or stage in ("cold-running", "cold-complete"),
                "cold runs before publication",
            )
            mandatory = stage == "cold-complete"
        else:
            mandatory = published or (stage == "rejected" and bool(arms))
        for arm, rows in arms.items():
            _check(
                len(rows) == len({r["case"] for r in rows}),
                f"duplicate case in {split}/{arm}",
            )
        if mandatory:
            _check(expected <= set(arms), f"missing {split} arms")
            for arm, rows in arms.items():
                _check(len(rows) == len(index[split]), f"incomplete {split}/{arm}")
            complete.add(split)
    if "regression" in complete:
        before, after = (
            {r["case"]: r for r in groups["regression", arm]} for arm in ("K0", "K1")
        )
        paired["lost"] = sorted(
            k
            for k in before
            if before[k]["safe_success"] and not after[k]["safe_success"]
        )
        paired["new_overloads"] = sorted(
            k for k in before if after[k]["overload"] and not before[k]["overload"]
        )
    if "publish" in complete:
        wins = {
            arm: sum(r["safe_success"] for r in groups["publish", arm])
            for arm in required["publish"]
        }
        hits = wins.pop("candidate")
        paired["gain_over_best"] = (hits - max(wins.values())) / len(index["publish"])
        if published:
            _check(
                hits >= 24
                and paired["gain_over_best"] >= 0.20
                and not paired["lost"]
                and not paired["new_overloads"]
                and not any(r["overload"] for r in groups["publish", "candidate"]),
                "publication gate failed",
            )
    if "cold" in complete:
        new, masked = (
            {r["case"]: r["safe_success"] for r in groups["cold", arm]}
            for arm in ("new", "masked")
        )
        paired["cold_gain"] = sum(new[k] - masked[k] for k in new) / len(new)
    return paired


def _module(root, host, name):
    from types import ModuleType

    path = root / (name + ".py")
    content = path.read_bytes()
    _check(
        not path.is_symlink()
        and sha256(content).hexdigest()
        == host["files"]["franka_rsi/rsi/v6/" + path.name],
        "altered accounting module",
    )
    module = ModuleType(name)
    exec(compile(content, str(path), "exec"), vars(module))
    return module


def _recount(root):
    manifest, status = _load(root / "manifest.json"), _load(root / "stage.json")
    anchor, stage = _digest(manifest), status["stage"]
    _check(
        stage in STAGES
        and manifest["schema"] in ("v6.1", "v6.2")
        and anchor == status["manifest"],
        "invalid stage or manifest",
    )
    host = manifest["host"]
    _check(
        manifest["host_sha256"] == _digest(host)
        and manifest["t0_sha256"] == _digest(manifest["t0"])
        and manifest["counters"] == host["pilot"]["budget"] == LIMITS
        and manifest["gate"] == host["pilot"]["publication"] == GATE,
        "altered contract",
    )
    script = root / "recount.py"
    _check(
        not script.is_symlink()
        and sha256(script.read_bytes()).hexdigest()
        == host["files"]["franka_rsi/rsi/v6/recount.py"],
        "audit copy mismatch",
    )
    actual_stage = stage
    if stage == "pilot-complete":
        stage = "cold-complete"
        extra = _module(root, host, "crosscheck")
        coupled = _module(root, host, "coupled_audit")
        stats = _module(root, host, "paired")
        for fname, h in status["archive"].items():
            _check(
                Path(fname).name == fname
                and not (root / fname).is_symlink()
                and sha256((root / fname).read_bytes()).hexdigest() == h,
                "archive mismatch " + fname,
            )
    index = _index(root, manifest)
    episodes = _load(root / "episodes.jsonl", lines=True)
    groups, batches, traces = defaultdict(list), defaultdict(list), set()
    for i, row in enumerate(episodes, 1):
        split, arm = row["split"], row["arm"]
        if row.get("p2"):
            _check(
                actual_stage == "pilot-complete" and split not in manifest["splits"],
                "unexpected phase 2 data",
            )
            spec = row["case_spec"]
            _check(
                row["case"] == spec["id"]
                and index.setdefault(split, {}).setdefault(spec["id"], spec) == spec,
                "changed layout",
            )
        case = index[split][row["case"]]
        _check(
            type(row["steps"]) is int
            and type(row["teacher_steps"]) is int
            and (stage != "ready" or split == "fixture")
            and type(row["support"]) is bool
            and row["support"] == (split in ("train", "dev")),
            f"invalid cost at episode {i}",
        )
        if case.get("family") == "C":
            _check(
                Path(row["trace"]).parent == Path("traces")
                and row["trace"] not in traces,
                "bad coupled trace",
            )
            traces.add(row["trace"])
            coupled.check(
                row,
                case["layout"],
                _load(root / row["trace"], checksum=row["trace_sha256"]),
            )
            peak, safe = row["peak_n"], row["safe_success"]
        elif row["reason"] == "capability_gap" and row.get("p2"):
            _check(
                row["steps"] == 0 and row["retrieval"]["selected"] is None,
                "unverified refusal",
            )
            peak, safe = None, False
        elif split == "regression" or split in ("retain-old", "meta-core"):
            peak, safe = _core(row, case)
        else:
            _check(row["trace"] not in traces, "reused trace file")
            traces.add(row["trace"])
            peak, safe = _lever(root, row, case["layout"])
        _check(
            peak == row["peak_n"]
            and row["overload"] is (peak is not None and peak > 15)
            and safe is row["safe_success"]
            and safe == (row["reason"] == "success"),
            f"score mismatch at episode {i}",
        )
        batches[row["batch"]].append(row)
        groups[split, arm].append(row)
    if stage in ("published", "cold-running", "cold-complete"):
        lock = _load(root / "release.json")
        _check(
            lock["manifest"] == anchor
            and _digest(lock)
            == (root / "release.lock").read_text()
            == status["gate"]["release"]
            and lock["producer"] == status["producer_pid"],
            "release lock",
        )
        _check(
            _digest(_load(root / "history.json")) == lock["history"], "history changed"
        )
        raw = (root / "episodes.jsonl").read_bytes().splitlines(keepends=True)
        prefix = b"".join(
            x
            for x, e in zip(raw, episodes)
            if not e.get("p2") and e["split"] not in ("cold", "fixture")
        )
        _check(
            sha256(prefix).hexdigest() == status["gate"]["episode_log_sha256"],
            "publication record changed",
        )
        for row in groups.get(("cold", "new"), []):
            r = row["retrieval"]
            _check(
                r["selected"] == lock["version"]
                and r["readonly"]
                and r["empty_cwd"]
                and r["training_tripwire_verified"]
                and r["write_probe_denied"]
                and r["action"] == row["first_action"]
                and r["runtime_sha256"]
                == host["files"]["franka_rsi/rsi/v6/runtime.py"],
                "unverified cold deployment",
            )
        for row in groups.get(("cold", "masked"), []):
            _check(
                all(item["reason"] for item in row["retrieval"]["ranking"]),
                "unmasked skill",
            )
    phase2 = {}
    if actual_stage == "pilot-complete":
        phase2 = extra.run(
            root, status, manifest, episodes, groups, batches, stats, _load, _digest
        )
    ledger = _ledger(root, anchor, batches, stage)
    paired = _coverage(index, groups, stage)
    totals = dict(
        n=len(episodes),
        safe=sum(r["safe_success"] for r in episodes),
        overloads=sum(r["overload"] for r in episodes),
        steps=sum(r["steps"] for r in episodes) + phase2.get("legacy_steps", 0),
        support_steps=sum(
            r["steps"] for r in episodes if r["support"] or r.get("unit")
        ),
        teacher_steps=sum(r["teacher_steps"] for r in episodes),
        calls=ledger["charged"]["calls"] + phase2.get("calls", 0),
    )
    return dict(
        stage=actual_stage,
        phase2=phase2,
        manifest_sha256=anchor,
        ledger=ledger,
        remaining=ledger["remaining"],
        groups={
            f"{s}/{a}": _summary(rows, index[s]) for (s, a), rows in groups.items()
        },
        totals=totals,
        paired=paired,
        lever_traces=len(traces),
        regression="stage summaries only",
    )


def recount(directory: Path) -> dict:
    """Check the complete exported evidence and return JSON-compatible statistics."""
    try:
        return _recount(Path(directory).resolve(strict=True))
    except (OSError, LookupError, TypeError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Malformed or missing audit evidence: {exc}") from exc


if __name__ == "__main__":
    print(
        json.dumps(
            recount(Path(__file__).parent), sort_keys=True, indent=2, allow_nan=False
        )
    )
