"""Synthetic ledgers, poses and test doubles only. No simulation or held-out data."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from franka_rsi.rsi.v9 import replay


@pytest.fixture
def rows():
    def make(task, chain, handle, passed):
        events = [
            ("select", "target"),
            ("block", "target"),
            ("select", handle),
            ("release", handle),
            ("select", "target"),
        ]
        if task == "T6":
            events.extend([("barrier", "target"), ("switch_rl", "target")])
        return dict(
            task=task,
            stage="sealed",
            config=1,
            method="U1" if chain else "U0",
            teacher_steps=0,
            chain=chain,
            strict=passed,
            hard_overload=0,
            shield_abort=1,
            distractor_skip=passed,
            order_correct=passed,
            scene=dict(
                pos={"target": [0, 0, 0], "mech_0": [0, 0, 0], "mech_1": [0, 0, 0]},
                goal=[0.07, 0, 0],
            ),
            trace=f"{task}-{chain}.npz",
            steps=63,
            events=[
                dict(step=i * 10, event=e, mech=m) for i, (e, m) in enumerate(events)
            ],
        )

    return [
        make("T5", 0, "mech_0", 1),
        make("T5", 1, "mech_1", 0),
        make("T5", 2, "mech_0", 1),
        make("T6", 2, "mech_0", 1),
    ]


def test_prefer_decision_contrast_even_when_u1_loses(rows):
    blocked, ordered, rescue, contrast = replay._select(rows)
    assert blocked == (rows[0],)
    assert ordered == (rows[2],)
    assert rescue == (rows[3],)
    assert contrast == (rows[0], rows[1])


@pytest.mark.parametrize(
    "change",
    [
        (1, dict(config=2)),
        (1, dict(scene={"pos": {}})),
        (1, dict(stage="dev")),
        (2, dict(distractor_skip=0)),
        (2, dict(order_correct=0)),
        (3, dict(strict=0)),
        (3, dict(teacher_steps=1)),
        (3, dict(trace=None)),
    ],
)
def test_missing_witness_is_not_replaced(rows, change):
    i, fields = change
    rows[i].update(fields)
    with pytest.raises(ValueError, match="No recorded witness"):
        replay._select(rows)


def test_switch_requires_prior_unlock_and_barrier(rows):
    events = rows[-1]["events"]
    events[-2], events[-1] = events[-1], events[-2]
    with pytest.raises(ValueError, match="No recorded witness"):
        replay._select(rows)


def test_display_copies_paused_poses_and_holds_last(tmp_path, rows, monkeypatch):
    row = rows[0]
    qpos = np.arange(8 * 11).reshape(8, 11).astype(float)
    path = tmp_path / row["trace"]
    totals = np.zeros(63)
    totals[4] = 9.5
    np.savez(path, qpos=qpos, force=np.zeros(8), totals=totals)
    row["trace_sha256"] = sha256(path.read_bytes()).hexdigest()
    opening = replay._Take(tmp_path, row, 11, 0)
    assert opening.steps == 20 and opening.poster == 1 and len(opening.events) == 2
    t = replay._Take(tmp_path, row, 11, 1)
    assert t.step(7) == 63 and t.total.max() == 9.5
    assert len(t.history(0)) == 1
    poses = []
    monkeypatch.setattr(
        replay.mj, "mj_step", lambda *a: pytest.fail("integrated replay")
    )
    monkeypatch.setattr(
        replay.mj, "mj_forward", lambda m, d: poses.append(d.qpos.copy())
    )
    view = replay._View.__new__(replay._View)
    view.model = view.camera = view.opts = None
    view.data = SimpleNamespace(qpos=np.zeros(11))
    view.renderer = SimpleNamespace(
        update_scene=lambda *a, **kw: None, render=lambda: np.zeros((3, 3, 3), np.uint8)
    )
    view.labels = lambda *a: None
    for frame in range(10):
        view.photo(t, frame, t.history(frame))
    np.testing.assert_array_equal(poses, qpos)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        replay._Take(tmp_path, row, 11, 1)


def test_reject_overload_and_unsorted_events(tmp_path, rows):
    row = rows[0]
    totals = np.zeros(63)
    path = tmp_path / row["trace"]
    totals[4] = 15
    np.savez(path, qpos=np.zeros((8, 11)), force=np.zeros(8), totals=totals)
    with pytest.raises(ValueError, match="forces"):
        replay._Take(tmp_path, row, 11, 1)
    totals[4] = 0
    np.savez(path, qpos=np.zeros((8, 11)), force=np.zeros(8), totals=totals)
    row["events"][1]["step"] = 100
    with pytest.raises(ValueError, match="timeline"):
        replay._Take(tmp_path, row, 11, 1)


def test_export_requires_decode_and_keeps_inputs_read_only(tmp_path, rows, monkeypatch):
    def encode(root, groups, video, preview):
        video.write_bytes(b"sample video")
        preview.write_bytes(b"sample preview")
        return [], 20

    def fail(*args):
        raise ValueError("decode failed")

    ledger = tmp_path / "decisions.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "alternate"
    monkeypatch.setattr(replay, "_encode", encode)
    monkeypatch.setattr(replay, "_decode", fail)
    with pytest.raises(ValueError, match="decode"):
        replay.render(tmp_path, out)
    assert not list(out.iterdir())
    monkeypatch.setattr(replay, "_decode", lambda *args: {"frames": 20})
    record = replay.render(tmp_path, out)
    assert record["duration_s"] == 1 and record["new_physics_steps"] == 0
    assert replay.verify(tmp_path, out) == record
    with pytest.raises(FileExistsError):
        replay.render(tmp_path, out)
    ledger.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        replay.verify(tmp_path, out)
