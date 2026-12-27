"""Independent standard-library recount of the coupled Panda episode.

This checks sampled joint integration, contact sums, chronology and scoring.
It does not authenticate the producer or reconstruct robot kinematics.
"""

import math


def _require(ok, message):
    if not ok:
        raise ValueError("coupled: " + message)


def _vector(v, n=3):
    return (
        type(v) is list
        and len(v) == n
        and all(type(x) in (int, float) and math.isfinite(x) for x in v)
    )


def _packet(obs, layout, steps, pushing):
    _require(
        obs.keys()
        == {
            "tip",
            "pivot",
            "goal",
            "tcp",
            "time",
            "stamp",
            "frame",
            "direction",
            "gripper",
        },
        "unknown sensor fields",
    )
    delay = layout["slide_delay" if pushing else "delay"]
    d = layout["direction"]
    _require(
        obs["frame"] == ("world-point" if pushing else "world")
        and obs["goal"] == (0 if pushing else layout["goal"])
        and obs["direction"] == (-d if pushing else d)
        and obs["time"] == steps / 200
        and obs["stamp"] == max(0, steps - delay * 10) / 200
        and all(_vector(obs[k]) for k in ("pivot", "tip", "tcp")),
        "invalid public observation",
    )


def _legal(command, tcp):
    return (
        _vector(command)
        and math.hypot(*command) <= 0.008 + 1e-12
        and all(
            lo <= a + b <= hi
            for a, b, lo, hi in zip(
                command, tcp, [0.18, -0.38, 0.125], [0.68, 0.38, 0.45]
            )
        )
    )


def check(row, layout, trace):
    """Raise ValueError if the sampled history and published row disagree."""
    try:
        _check(row, layout, trace)
    except (IndexError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed coupled evidence") from exc


def _check(row, layout, trace):
    blocked = row["blocked_test"]
    cap = 1600 if blocked else 3200
    _require(type(blocked) is bool and 0 < len(trace) <= cap // 10, "invalid duration")
    _require(
        type(row["teacher_steps"]) is int and row["teacher_steps"] == 0, "teacher use"
    )
    _require(
        row["drop_applicable"] is False and row["dropped"] is False, "captive parts"
    )
    angle = layout["start"]
    position = layout["slide_start"]
    angle_tol = math.radians(5)
    clock = 0
    peak = 0.0
    seen_a = seen_b = passed_a = passed_b = jammed = False
    hold_a = hold_b = 0
    routes = row["retrieval"]
    previous = trace[0]["qpos"]
    _require(previous[-2:] == [angle, position], "incorrect initial joints")
    result = None
    for i, e in enumerate(trace):
        last = i == len(trace) - 1
        pushing = blocked or clock >= 1600
        obs = e["obs"]
        _require(
            result is None and "label" not in e,
            "continued after terminal state or teacher label",
        )
        _packet(obs, layout, clock, pushing)
        _require(
            _vector(e["qpos"], 11)
            and e["qpos"] == previous
            and math.isclose(e["sim_time"], clock / 200, abs_tol=1e-10, rel_tol=0)
            and obs["gripper"] == sum(previous[7:9]),
            "clock or robot pose discontinuity",
        )
        if clock in (0, 1600):
            route = routes[clock // 1600]
            _require(
                route["obs"] == obs
                and route["goal"]
                == ("translate_and_release" if pushing else "orient_and_release")
                and (route["version"] is None) == (e.get("refused") is True),
                "invalid retrieval",
            )
        n = len(e["forces_n"])
        _require(
            n <= 10
            and (last or n == 10)
            and all(
                len(e[k]) == n
                for k in ("contacts_n", "hinge_rad", "slide_m", "stable_steps")
            ),
            "incorrect physics sample count",
        )
        if not n:
            if e.get("refused"):
                _require(
                    clock in (0, 1600) and "action" not in e, "unexpected rejection"
                )
                result = "capability_gap"
            elif "action" not in e:
                result = "invalid_action"
            else:
                _require(
                    not _legal(e["action"], obs["tcp"]), "spurious command rejection"
                )
                result = "bounds"
            _require(e["peak_n"] == 0, "force without solve")
            break
        _require(
            not e.get("refused") and _legal(e["action"], obs["tcp"]), "illegal command"
        )
        interval_peak = 0.0
        for j, force in enumerate(e["forces_n"]):
            clock += 1
            terminal = last and j == n - 1
            groups = e["contacts_n"][j]
            hinge, slide = e["hinge_rad"][j], e["slide_m"][j]
            if force is None:
                _require(
                    terminal
                    and e["fault"] == "nonfinite"
                    and hinge is slide is groups is None,
                    "missing data",
                )
                result = "nonfinite"
            else:
                _require(
                    groups.keys() <= {"lever", "slide", "pads", "stop", "forbidden"}
                    and all(
                        type(f) in (int, float) and math.isfinite(f) and f >= 0
                        for f in groups.values()
                    )
                    and math.fsum(groups.values()) == force,
                    "contact accounting",
                )
                interval_peak = max(interval_peak, force)
                jammed |= groups.get("stop", 0) > 0
                _require(
                    _vector(hinge, 2)
                    and _vector(slide, 2)
                    and abs(hinge[0] - angle - hinge[1] / 200) < 1e-12
                    and abs(slide[0] - position - slide[1] / 200) < 1e-12,
                    "joint integration",
                )
                angle, speed = hinge
                position, rate = slide
                if force > 15:
                    result = "force_limit"
                elif (
                    "forbidden" in groups or ("lever" if pushing else "slide") in groups
                ):
                    result = "forbidden_collision"
                elif abs(angle) >= 2.1 or abs(position) >= layout["slide_half"]:
                    result = "bounds"
                elif terminal and e["fault"] in ("bounds", "nonfinite"):
                    # Host-only TCP/joint limit or numerical warning.
                    result = e["fault"]
                else:
                    seen_a |= groups.get("lever", 0) > 0
                    seen_b |= groups.get("slide", 0) > 0
                    a_ok = (
                        seen_a
                        and "lever" not in groups
                        and max(abs(angle - layout["goal"]), abs(speed)) <= angle_tol
                    )
                    b_ok = (
                        seen_b
                        and "slide" not in groups
                        and max(abs(position - layout["slide_goal"]), abs(rate))
                        <= 0.005
                    )
                    hold_a = hold_a + 1 if a_ok else 0
                    hold_b = hold_b + 1 if b_ok else 0
                    if clock == 1600 and not blocked:
                        passed_a = hold_a >= 60
                    if pushing and hold_b >= 60:
                        passed_b = True
                        result = (
                            "success" if passed_a and hold_a >= 60 else "lever_not_held"
                        )
            _require(e["stable_steps"][j] == [hold_a, hold_b], "stability mismatch")
            _require(result is None or terminal, "late termination")
        _require(
            e["fault"]
            == (None if result in (None, "success", "lever_not_held") else result),
            "fault mismatch",
        )
        _require(
            e["peak_n"] == interval_peak
            and math.isclose(e["end_time"], clock / 200, abs_tol=1e-10, rel_tol=0),
            "peak or duration mismatch",
        )
        peak = max(peak, interval_peak)
        previous = e["end_qpos"]
        _require(
            result == "nonfinite"
            or (_vector(previous, 11) and previous[-2:] == [angle, position]),
            "end state mismatch",
        )
    if result is None:
        _require(clock == cap, "premature timeout")
        result = "timeout"
    _require(
        len(routes) == 1 + int(len(trace) > 160) and row["final_qpos"] == previous,
        "route count or final pose mismatch",
    )
    _require(
        row["reason"] == result
        and row["steps"] == clock
        and row["peak_n"] == peak
        and row["safe_success"] is (result == "success")
        and row["lever_success"] is passed_a
        and row["slide_success"] is passed_b
        and row["jammed"] is jammed,
        "summary mismatch",
    )
    if "overload" in row:
        _require(row["overload"] is (peak > 15), "force limit mismatch")
    if "first_action" in row:
        _require(row["first_action"] == trace[0].get("action"), "first action mismatch")
