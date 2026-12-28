"""V8 replay tests use synthetic ledger rows and poses only."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from franka_rsi.rsi.v8 import replay


@pytest.fixture
def ledger():
    episodes, decisions = [], []

    def add(task, method, route, reason):
        key = dict(split="Sealed", config=7, task=task, method=method)
        episodes.append(
            dict(
                **key,
                stage="final",
                layout=20,
                reason=reason,
                peak_n=9,
                steps=12,
                trace=f"{task}-{method}.npz",
                case=dict(kind=task, distance=0.09),
            )
        )
        decisions.append(
            dict(
                **key,
                route=route,
                strict=int(reason == "success"),
                steps=2500,
                teacher_steps=100,
            )
        )

    for task in ("nonlinear_slot", "ratchet_peg"):
        add(task, "always_parametric", "parametric_law", "timeout")
        add(task, "always_dagger", "residual_dagger", "success")
    add("ratchet_peg", "U0", "residual_dagger", "success")
    add("ratchet_peg", "chain-1", "residual_dagger", "success")
    add("ratchet_peg", "chain-2", "parametric_law", "timeout")
    return episodes, decisions


def test_pair_selection_allows_u1_loss_and_keeps_strict_separate(ledger):
    episodes, decisions = ledger
    decisions[-3]["strict"] = 0
    groups = replay._select(episodes, decisions)
    assert [[row["method"] for row in pair] for pair in groups] == [
        ["always_parametric", "always_dagger"],
        ["always_parametric", "always_dagger"],
        ["U0", "chain-2"],
    ]
    assert groups[-1][0]["reason"] == "success" and not groups[-1][0]["strict"]


@pytest.mark.parametrize(
    "change",
    [
        dict(split="Dev"),
        dict(config=8),
        dict(stage="support"),
        dict(layout=21),
        dict(case=dict(kind="nonlinear_slot", distance=0.11)),
    ],
)
def test_rejects_mismatched_dagger(ledger, change):
    episodes, decisions = ledger
    episodes[1].update(change)
    with pytest.raises(ValueError, match="nonlinear_slot"):
        replay._select(episodes, decisions)


def test_alternative_ratchet_residual_and_truthful_fallback(ledger):
    episodes, decisions = ledger
    episodes[3].update(reason="timeout")
    decisions[3].update(strict=0)
    failed = replay._select(episodes, decisions)[1][1]
    assert failed["reason"] == "timeout" and not failed["strict"]
    episodes.append(dict(episodes[3], method="always_bc", reason="success"))
    decisions.append(
        dict(decisions[3], method="always_bc", route="residual_bc", strict=1)
    )
    alternate = replay._select(episodes, decisions)[1][1]
    assert alternate["route"] == "residual_bc" and alternate["reason"] == "success"


def test_saved_poses_and_intermediate_force_spike_only(tmp_path, monkeypatch, ledger):
    row = ledger[0][2]
    trace = tmp_path / row["trace"]
    poses = np.zeros((3, 13))
    poses[:, 9] = [0, 0.055, 0.045]
    np.savez(trace, qpos=poses, forces=[0] * 10 + [9, 1])
    row["trace_sha256"] = sha256(trace.read_bytes()).hexdigest()
    take = replay._Take(tmp_path, row, 13)
    np.testing.assert_allclose(take.times, [0, 0.05, 0.06])
    assert take.force_times[take.force.argmax()] == 0.055
    assert "回退 10.0 mm" in take.result()[0]

    updates = []
    monkeypatch.setattr(replay.mj, "mj_step", lambda *a: pytest.fail("physics rerun"))
    monkeypatch.setattr(
        replay.mj, "mj_fwdPosition", lambda _, d: updates.append(d.qpos.copy())
    )
    scene = replay._Scene.__new__(replay._Scene)
    scene.inset = False
    scene.model = scene.camera = scene.opts = None
    scene.data = SimpleNamespace(qpos=np.zeros(13))
    scene.renderer = SimpleNamespace(
        update_scene=lambda *a, **k: None,
        render=lambda: np.zeros((1, 1, 3), dtype=np.uint8),
    )
    for frame in range(5):
        scene.photo(take, frame)
    np.testing.assert_array_equal(updates, poses)
    trace.write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest"):
        replay._Take(tmp_path, row, 13)


def test_never_overwrites_media(tmp_path):
    video = tmp_path / "replay.mp4"
    video.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        replay.render(tmp_path)
    assert video.read_bytes() == b"existing"
