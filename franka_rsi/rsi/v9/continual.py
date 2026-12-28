"""Train K0→K4 on fresh support layouts. Evaluate every row read-only."""

from copy import deepcopy
from functools import lru_cache
import json

from ..v8_1 import learner as rl
from . import stream_policy as student, stream_world

ConsolidationGate = student.ConsolidationGate
HARD = {"force_limit", "forbidden_collision", "timeout", "bounds"}
PROTECTED = {
    "U0",
    "U1",
    "matched_blind_order",
    "hand_continual_composer",
    "fixed_order_baseline",
}


@lru_cache(maxsize=192)
def _trajectory(seed, perturbation, index, layout, program, limit):
    """Memoize complete deterministic trials, charged in full to every caller."""
    c = stream_world.scene(seed, perturbation, index, layout)
    ctrl = student.Controller(json.loads(program)) if program else rl.ActiveShortProbe()
    ep, obs = stream_world.roll(c, ctrl, limit)
    obs.setflags(write=False)
    if program:
        ep.update(selection=ctrl.selection, scope=ctrl.scope)
    return ep, obs, ctrl.shield.event, ctrl.measure() if not program else None


def export(entries):
    """Portable K with a representative residual for downstream composition."""
    cold = dict(base=student.COLD, theta=student.ZERO)
    # Preserve insertion order. In particular, do not silently average
    # opposing unloading directions into a zero residual.
    reference = next(
        (e for e in entries if any(e["theta"])), entries[-1] if entries else cold
    )
    return dict(
        entries=entries,
        theta=reference["theta"],
        lag_s=reference["base"]["lag"],
        stop_m=reference["base"]["margin"],
    )


def run_stream(seed: int, perturbation: str, policy: dict, method: str):
    """One independent configuration. Only support observations reach updates."""
    if method not in PROTECTED | {"naive_continual", "flat_no_library"}:
        raise ValueError("unknown stream method")
    gate = ConsolidationGate(policy)
    episodes, events, matrix = [], [], []
    entries, slots = [], []
    checkpoint = 0
    history = [deepcopy(export(entries))]

    def play(index, phase, layout, bank, limit=1600):
        encoded = (
            json.dumps(bank, sort_keys=True, allow_nan=False)
            if bank is not None
            else None
        )
        ep, obs, event, measurement = _trajectory(
            seed, perturbation, index, layout, encoded, limit
        )
        episodes.append(
            dict(
                phase=phase,
                task=f"T{index + 1}",
                checkpoint=checkpoint,
                layout=layout,
                limit=limit,
                event=event,
                **ep,
            )
        )
        return obs, event, measurement

    def test(index, bank):
        # Paired common-random-number evaluation throughout the entire matrix.
        play(index, "matrix" if checkpoint else "cold", 20, bank)
        return int(episodes[-1]["reason"] == "success")

    cold = [test(j, entries) for j in range(4)]
    for i in range(4):
        checkpoint = i + 1
        pulse, _, sample = play(i, "probe", 0, None, 750)
        scope = student.signature(pulse)
        if scope is None:
            raise ValueError("probe failed to establish a contact signature")
        candidate, borrowed = student.identify(sample, scope, entries, policy["reuse"])
        obs, event, _ = play(i, "validate", 10, [candidate])
        failure, fit = None, []
        if event is not None or not rl.confirmed(obs):
            failure = rl.signature(obs, event, sample)
            trial = 0

            def support(weights, limit, role):
                nonlocal trial
                if role != "search":
                    raise ValueError("teacher forbidden")
                entry = dict(candidate, theta=weights["theta"].tolist())
                obs, event, _ = play(i, "train", 30 + trial, [entry], limit)
                trial += 1
                return obs, event

            # A failed transfer is not a safe incumbent. Search symmetrically
            # around zero, retaining its measured force ramp as the warm start.
            weights, fit = rl.SafeResidualRL(student.SEARCH).fit(support, warm=failure)
            candidate = dict(candidate, theta=weights["theta"].tolist())
            obs, event, _ = play(i, "retry", 11, [candidate])
        accepted = bool(event is None and rl.confirmed(obs))
        if method == "naive_continual":
            entries = [candidate]
            decision = dict(action="overwrite")
        elif method == "flat_no_library":
            decision = dict(action="ephemeral")
        else:

            def replay(slot, bank):
                obs, event, _ = play(slots[slot], "replay", 40 + i, bank)
                return student.quality(obs, event)

            entries, decision = gate.update(entries, candidate, accepted, replay)
            if len(slots) < len(entries):
                slots.append(i)
        history.append(deepcopy(export(entries)))
        events.append(
            dict(
                checkpoint=checkpoint,
                probe=sample,
                candidate=candidate,
                borrowed=borrowed,
                failure=failure,
                fit=fit,
                accepted=accepted,
                **decision,
            )
        )
        # Flat discards the freshly trained local program after its immediate
        # test. It has no entry at all for either forward or retention tests.
        row = [None] * 4
        row[i] = test(i, [candidate] if method == "flat_no_library" else entries)
        for j in range(4):
            if j != i:
                row[j] = test(j, entries)
        matrix.append(row)
    strict = int(
        all(row[i] for i, row in enumerate(matrix))
        and all(matrix[-1])
        and not any(r["reason"] in HARD for r in episodes)
    )

    def count(reason):
        return sum(r["reason"] == reason for r in episodes)

    # Cache results are immutable from the caller's perspective.
    return deepcopy(
        dict(
            matrix=matrix,
            cold=cold,
            knowledge=dict(export(entries), history=history),
            events=events,
            episodes=episodes,
            strict=strict,
            steps=sum(r["steps"] for r in episodes),
            teacher_steps=0,
            hard_overload=count("force_limit"),
            timeout=count("timeout"),
            shield_abort=count("shield_abort"),
        )
    )
