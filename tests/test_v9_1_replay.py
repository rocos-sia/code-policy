"""Synthetic motion records only. No rollouts, real devices or held-out scenes."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from franka_rsi.rsi.v9_1 import replay


def _save(root, row, arrays):
    path = root / row["trace"]
    np.savez(path, **arrays)
    row["trace_sha256"] = sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def rows(tmp_path):
    def make(task, method, chain, passed, handle="mech_1"):
        hard = method == replay._LEGACY
        steps = 63 if hard else 142 if passed else 90
        ticks = (steps + 9) // 10
        events = [
            ("select", "target"),
            ("block", "target"),
            ("select", handle),
            ("release", handle),
            ("select", "target"),
        ]
        row = dict(
            task=task,
            config=80000000 + int(task[1]),
            method=method,
            chain=chain,
            stage="sealed",
            teacher_steps=0,
            perturbation="drift",
            order_correct=int(passed),
            knowledge_sha256="prior",
            policy_sha256="policy",
            distractor_skip=int(passed),
            strict=int(passed),
            hard_overload=int(hard),
            reason="force_limit" if hard else "success" if passed else "exhausted",
            trace=f"{task}-{method}-{chain}.npz",
            steps=steps,
            scene=dict(
                pos=dict(
                    target=[0, 0, 0], mech_0=[0.03, 0.13, 0], mech_1=[0.14, -0.13, 0]
                ),
                goal=[0.07, 0, 0],
            ),
            events=[
                dict(step=i * 10, event=kind, mech=key, mode="push")
                for i, (kind, key) in enumerate(events)
            ],
        )
        tip = np.zeros(steps)
        tip[4], tip[62] = 0.25, 13 if hard else 2.4
        totals = tip.copy()
        totals[62] += 2.5
        row["peak_n"] = float(totals.max())
        guard = np.zeros((ticks, 8))
        guard[6] = [int(not hard), 1, 0, 0, 0.004, 0.004 if hard else 0.001, 0.001, 0]
        gates = np.zeros((steps, 2), bool)
        if task == "T7":
            gates[56:, 0] = gates[74:, 1] = True
        qpos = np.zeros((ticks + 1, 12))
        travel = np.interp(np.arange(steps), [0, 62, 80], [0, 0.035, 0.07])
        qpos[1:, 9] = travel[np.minimum(np.arange(1, ticks + 1) * 10, steps) - 1]
        _save(
            tmp_path,
            row,
            dict(
                qpos=qpos,
                guard=guard,
                gates=gates,
                clock=np.arange(1, steps + 1) / 200,
                force=np.r_[0, np.maximum.reduceat(tip, np.arange(0, steps, 10))],
                totals=totals,
                tip_force=tip,
                contacts=np.where(tip > 0, 0, -1),
                travel=travel,
            ),
        )
        return row

    return [
        make("T6", replay._LEGACY, 2, False),
        make("T6", "U1", 2, True),
        make("T7", "U1", 3, True),
        make("T5", "U0", 0, True),
        make("T5", "U1", 1, True),
        make("T5", "U1", 2, False, "mech_0"),
    ]


def test_select_hard_and_guarded_witness_vault_and_outcome_blind_pair(tmp_path, rows):
    (old,), (guard,), (vault,), (u0, u1) = replay._select(tmp_path, reversed(rows))
    assert [t.row for t in (old, guard, vault, u0, u1)] == rows[:4] + rows[-1:]
    assert old.step(old.poster) == 63 and old.force[old.last] == 13
    assert old.mid == [
        dict(
            tick=7,
            peak_step=63,
            body_id=0,
            tip_n=13,
            total_n=15.5,
            travel_mm=35,
            limited=False,
        )
    ]
    assert "中段" in replay._title(0, old)
    assert guard.poster == 7 and guard.mid[0]["limited"] and guard.limited.sum() == 1
    assert vault.poster == 8 and vault.recording()["detent_release_steps"] == [57, 75]
    assert vault.recording()["steps_shown"] == 142
    assert u1.step(u0.last) == u1.steps < u0.steps
    assert u0.history(u0.poster)[-1]["mech"] == "mech_1"
    assert u1.history(u1.poster)[-1]["mech"] == "mech_0"


@pytest.mark.parametrize(
    "change",
    [
        {"stage": "reference"},
        {"teacher_steps": 1},
        {"chain": 3},
        {"config": 4},
        {"scene": {}},
        {"policy_sha256": "other"},
        {"knowledge_sha256": "other"},
        {"trace": None},
    ],
)
def test_no_unmatched_pair(tmp_path, rows, change):
    rows[0].update(change)
    with pytest.raises(ValueError, match="Missing matched"):
        replay._select(tmp_path, rows)


def test_initial_contact_and_other_mechanism_do_not_count(tmp_path, rows):
    row = rows[0]
    with np.load(tmp_path / row["trace"]) as z:
        arrays = dict(z)
    arrays["contacts"][4] = 1
    _save(tmp_path, row, arrays)
    old = replay._select(tmp_path, rows)[0][0]
    assert not old.renewals and "再接触，" not in replay._title(0, old)
    assert "硬停" in replay._title(0, old)


@pytest.mark.parametrize("name", ["gates", "clock", "totals", "force", "guard"])
def test_invalid_timeline_not_rendered(tmp_path, rows, name):
    row = rows[2]
    with np.load(tmp_path / row["trace"]) as z:
        arrays = dict(z)
    if name == "gates":
        arrays[name][-1, 1] = False
    elif name == "guard":
        arrays[name] = arrays[name][:-1]
    else:
        arrays[name][1] = 16
    _save(tmp_path, row, arrays)
    with pytest.raises(ValueError, match="Inconsistent"):
        replay._select(tmp_path, rows)


def test_only_project_saved_poses_and_hold_shorter_arm(tmp_path, rows, monkeypatch):
    short = replay._select(tmp_path, rows)[-1][-1]
    seen = []
    monkeypatch.setattr(replay.mj, "mj_step", lambda *a: pytest.fail("integrated"))
    monkeypatch.setattr(
        replay.mj, "mj_forward", lambda m, d: seen.append(d.qpos.copy())
    )
    view = replay._View.__new__(replay._View)
    view.model = view.camera = view.opts = None
    view.data = SimpleNamespace(qpos=np.zeros(short.qpos.shape[1]))
    view.renderer = SimpleNamespace(
        update_scene=lambda *a, **kw: None, render=lambda: np.zeros((2, 2, 3), np.uint8)
    )
    view.labels = lambda *a: None
    for frame in range(short.last + 6):
        view.photo(short, frame, short.history(frame))
    np.testing.assert_array_equal(seen, short.qpos)
    assert short.still is not None


def test_manifest_recomputed_and_outputs_published_only_after_decode(
    tmp_path, rows, monkeypatch
):
    def encode(groups, video, preview):
        video.write_bytes(b"video")
        preview.write_bytes(b"preview")

    def fail(*args):
        raise ValueError("decode failed")

    (tmp_path / "decisions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    out = tmp_path / "media"
    monkeypatch.setattr(replay, "_encode", encode)
    monkeypatch.setattr(replay, "_decode", fail)
    with pytest.raises(ValueError, match="decode failed"):
        replay.render(tmp_path, out)
    assert not list(out.iterdir())
    monkeypatch.setattr(replay, "_decode", lambda path, n: dict(frames=n))
    result = replay.render(tmp_path, out)
    assert replay.verify(tmp_path, out) == result
    assert result["new_physics_steps"] == 0
    assert result["frames"] == 8 + 16 + 16 + 16 + 4 * replay._HOLD
    with pytest.raises(FileExistsError):
        replay.render(tmp_path, out)
    result["chapters"][2]["recordings"][0]["steps_shown"] -= 1
    (out / "replay.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="manifest"):
        replay.verify(tmp_path, out)
    (tmp_path / rows[0]["trace"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="Trace digest"):
        replay.verify(tmp_path, out)
