"""Synthetic paired evaluations. No simulator or policy calls are needed."""

import json

import pytest

from franka_rsi.rsi.l5_report import render, summarize


def _row(successes, steps, peaks):
    return {
        "sr": successes / 3,
        "safe_sr": successes / 3,
        "adaptation_steps": steps,
        "teacher_steps": steps // 2,
        "calls": steps // 10,
        "wasted_calls": int(steps > 20),
        "overloads": int(successes == 0),
        "trials": [
            {
                "trial_index": i,
                "success": i < successes,
                "safe_success": i < successes,
                "peak_force_n": peak,
                "steps": 10,
            }
            for i, peak in enumerate(peaks)
        ],
    }


@pytest.fixture
def arms():
    result = {"v0": {"a": _row(0, 0, [None] * 3), "b": _row(2, 0, [None] * 3)}}
    for i in range(6):
        gain = int(i > 0)
        a = _row(gain, 10, [0, None, 3])
        b = _row(2 + gain, 30, [12, 6, 9])
        result[f"U{i}"] = {"b": b, "a": a} if i % 2 else {"a": a, "b": b}
    return result


def test_paired_whole_task_intervals_and_carry_forward(arms):
    report = summarize(arms)
    assert report == summarize(arms)
    json.dumps(report, allow_nan=False)
    boot = report["paired_bootstrap"]
    assert boot["resamples"] == 10_000
    assert len(boot["comparisons"]) == 9
    assert report["scores"]["U0"]["ci95"]["safe_sr"] == pytest.approx([0, 2 / 3])
    # The gain is constant within every task, even with opposite input order.
    for name in ("U0->U1", "U0->U5", "v0->U5"):
        pair = boot["comparisons"][name]
        assert pair["safe_sr"]["delta"] == pytest.approx(1 / 3)
        assert pair["safe_sr"]["ci95"] == pytest.approx([1 / 3, 1 / 3])
    assert report["recursive_gains"]["R0"]["ci95_pp"] == pytest.approx([100 / 3] * 2)
    assert report["recursive_gains"]["R4"]["delta_pp"] == 0
    for metric in boot["comparisons"]["U2->U5"].values():
        assert metric == {"delta": 0, "ci95": [0, 0]}


def test_ratios_use_resampled_totals_and_undefined_denominators(arms):
    report = summarize(arms)
    score = report["scores"]["U0"]
    assert score["total_adaptation_steps"] == 40
    assert score["adaptation_steps"] == 20
    assert score["teacher_steps"] == 20
    assert score["overloads"] == 1
    assert score["mean_peak_force_n"] == 6
    assert score["max_peak_force_n"] == 12
    assert score["waste_rate"] == 0.25
    assert score["ci95"]["waste_rate"] == pytest.approx([0, 1 / 3])
    assert score["efficiency"] == pytest.approx(1000 / 60)
    pairs = report["paired_bootstrap"]["comparisons"]
    assert pairs["U0->U1"]["efficiency"]["ci95"] == pytest.approx([1000 / 90, 1000 / 30])
    for key in ("efficiency", "waste_rate", "max_peak_force_n", "mean_peak_force_n"):
        assert report["scores"]["v0"][key] is None
        assert pairs["v0->U5"][key] == {"delta": None, "ci95": [None, None]}


def test_reject_unmatched_evaluations(arms):
    arms["U4"]["b"]["trials"][1]["trial_index"] = 5
    with pytest.raises(ValueError, match="layouts"):
        summarize(arms)
    del arms["U4"]["b"]
    with pytest.raises(ValueError, match="task set"):
        summarize(arms)


@pytest.mark.parametrize("last", [3, 4, 5])
def test_render_report(arms, tmp_path, last):
    for i in range(last + 1, 6):
        del arms[f"U{i}"]
    report = {
        **summarize(arms),
        "arms": arms,
        "backend": "synthetic",
        "mujoco": "test",
        "budget": {"steps": 30, "calls": 3},
        "library": {"steps": 80, "teacher_steps": 12},
        "integrity": {"sha256": "fake_digest"},
        "support_overloads": {"U0": 1},
        "waves": [
            {
                "wave": i,
                "target_axis": "test",
                "promoted": False,
                "accepted": i,
                "candidates": 3,
                "attempts": [{"reason": "regression", "promoted": False}],
                "rejection_reasons": {"duplicate": 3 - i},
            }
            for i in range(1, last - 1)
        ],
        "failure_counts": {"overload": 1},
        "blind_test_frozen": True,
        "retain_all_failures": True,
    }
    render(report, tmp_path)
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert len(report["recursive_gains"]) == last
    assert f"U{last + 1}" not in markdown
    for expected in (
        f"U2 → U{last}",
        "R0",
        f"R{last - 1}",
        "10,000",
        "regression",
        "duplicate",
        "fake_digest",
    ):
        assert expected in markdown
    assert (tmp_path / "l5_curves.png").read_bytes().startswith(b"\x89PNG")
