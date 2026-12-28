"""Synthetic ledger and pose checks. No split, camera driver or encoder required."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from franka_rsi.rsi.v7_2 import replay


@pytest.fixture
def ledger():
    def row(kind, split, role, arm, reason, peak):
        return dict(
            kind=kind,
            split=split,
            arm=arm,
            role=role,
            index=20,
            case="demo",
            layout=dict(kind=kind, seed=42),
            reason=reason,
            safe_success=reason == "success",
            peak_n=peak,
        )

    a = row("drawer", "dev", "support", "U0", "probe_complete", 6)
    b = row("latch", "dev", "support", "U0", "probe_complete", 5)
    a.update(index=0, feedback=dict(valid=True, raw_disp=0.009, post_release_disp=0.0008))
    b.update(index=0, feedback=dict(valid=True, raw_disp=0.001, post_release_disp=-0.007))
    return [
        a,
        b,
        row("cam_detent", "fixture", "reference", "success", "success", 9),
        row("cam_detent", "fixture", "reference", "late", "force_limit", 20),
        row("cam_detent", "sealed", "eval", "U0", "success", 9),
        row("cam_detent", "sealed", "eval", "chain-4", "timeout", 4),
    ]


def test_contrast_uses_corrected_motion_and_does_not_require_child_win(ledger):
    masked = dict(ledger[0], feedback=dict(valid=False, raw_disp=1, post_release_disp=1))
    tied = dict(ledger[4], arm="chain-1", peak_n=1)
    pairs = replay._select([masked, tied, *ledger])
    assert [row for pair in pairs for row in pair] == ledger


@pytest.mark.parametrize(
    "bad",
    [
        dict(case="other"),
        dict(index=21),
        dict(layout={"seed": 1}),
        dict(split="dev"),
        dict(arm="hand"),
        dict(role="validation"),
    ],
)
def test_mismatched_eval_cannot_enter_replay(ledger, bad):
    ledger[-1].update(bad)
    with pytest.raises(ValueError, match="matching"):
        replay._select(ledger)


@pytest.mark.parametrize("bad", [dict(reason="timeout"), dict(peak_n=15)])
def test_cam_fixture_requires_recorded_overload(ledger, bad):
    ledger[3].update(bad)
    with pytest.raises(ValueError, match="force-limit"):
        replay._select(ledger)


def test_partial_last_tick_and_intersample_peak_are_retained(tmp_path, monkeypatch):
    trace = tmp_path / "trial.npz"
    qpos = np.arange(30).reshape(3, 10) / 1000
    np.savez(trace, qpos=qpos, forces=[0] * 10 + [19, 1], checks=np.zeros((12, 3)), obs=np.zeros((2, 10)))
    row = dict(
        kind="drawer",
        layout=dict(start=[0, 0, 0]),
        role="eval",
        steps=12,
        peak_n=19,
        trace=trace.name,
        trace_sha256=sha256(trace.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(replay.physics, "model_for", lambda *a, **k: SimpleNamespace(nq=10))
    take = replay._Take(tmp_path, row)
    assert take.ticks == 2 and take.force.argmax() == 10
    updates = []
    monkeypatch.setattr(replay.mj, "mj_step", lambda *a: pytest.fail("physics rerun"))
    monkeypatch.setattr(replay.mj, "mj_fwdPosition", lambda _, d: updates.append(d.qpos.copy()))
    take.data = SimpleNamespace(qpos=np.zeros(10))
    take.renderer = SimpleNamespace(
        update_scene=lambda *a, **k: None, render=lambda: np.zeros((1, 1, 3), dtype=np.uint8)
    )
    take.camera = take.options = None
    for tick in (0, 1, 2, 2):
        take.photo(tick)
    np.testing.assert_array_equal(updates, qpos)
    trace.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest"):
        replay._Take(tmp_path, row)


def test_existing_media_is_never_overwritten(tmp_path):
    (tmp_path / "replay.mp4").write_bytes(b"archive")
    with pytest.raises(FileExistsError):
        replay.render(tmp_path)
    assert (tmp_path / "replay.mp4").read_bytes() == b"archive"
