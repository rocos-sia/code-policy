"""Replay unit tests with synthetic ledgers and no simulation."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from franka_rsi.rsi.v8_1 import replay


@pytest.fixture
def ledgers():
    episodes, decisions = [], []
    es, safe, param = "unshielded_es_rl", "safe_residual_rl", "parametric_law"

    def arm(stage, task, method, records):
        key = dict(
            stage=stage, config=7, perturbation="drift", task=task, method=method
        )
        initial, final = records[0][2], records[-1][2]
        decisions.append(
            dict(
                **key,
                initial=initial,
                final=final,
                teacher_steps=0,
                steps=300,
                hard_overload=int(method == es),
                switched=int(initial != final),
                strict=int(records[-1][-1] == "success"),
                rescued=int(task == "C" and stage == "sealed"),
            )
        )
        for phase, layout, route, reason in records:
            episodes.append(
                dict(
                    **key,
                    phase=phase,
                    layout=layout,
                    route=route,
                    reason=reason,
                    scene=dict(distance=0.08, index=layout),
                    trace=f"{method}-{task}-{layout}.npz",
                    steps=12,
                    peak_n=15 if reason == "force_limit" else 9,
                )
            )

    arm("gate", "C", es, [("train", 30, es, "force_limit")])
    arm("gate", "C", safe, [("final", 20, safe, "success")])
    arm(
        "sealed",
        "C",
        "chain-1",
        [("validate", 10, param, "shield_abort"), ("retry", 11, safe, "success")],
    )
    arm("sealed", "D", "U0", [("final", 20, param, "success")])
    arm("sealed", "D", "chain-1", [("final", 20, param, "success")])
    arm(
        "sealed",
        "D",
        "chain-2",
        [("validate", 10, param, "stall"), ("final", 20, safe, "timeout")],
    )
    return episodes, decisions


def test_examples_show_actual_switch_even_when_u1_loses(ledgers):
    gate, rescue, d = replay._select(*ledgers)
    assert [r["layout"] for r in gate] == [30, 20]
    assert [r["reason"] for r in rescue] == ["shield_abort", "success"]
    assert [r["method"] for r in d] == ["U0", "chain-2"]
    assert d[0]["scene"] == d[1]["scene"]
    assert "→" in replay._label(d[1], 2) and d[1]["reason"] == "timeout"


@pytest.mark.parametrize(
    "index,change",
    [
        (0, dict(phase="validate")),
        (1, dict(teacher_steps=1)),
        (2, dict(reason="force_limit")),
        (3, dict(method="chain-2")),
        (3, dict(stage="dev")),
        (3, dict(config=8)),
        (3, dict(route="parametric_law")),
        (4, dict(scene=dict(index=99))),
        (4, dict(layout=21)),
    ],
)
def test_never_substitutes_a_different_comparison(ledgers, index, change):
    ledgers[0][index].update(change)
    with pytest.raises(ValueError, match="No recorded"):
        replay._select(*ledgers)


def test_recorded_pose_timing_force_and_digest(tmp_path, ledgers, monkeypatch):
    row = ledgers[0][1]
    path = tmp_path / row["trace"]
    poses = np.zeros((3, 13))
    poses[:, 9] = [0, 0.06, 0.08]
    np.savez(path, qpos=poses, forces=[0] * 10 + [9, 3])
    row["trace_sha256"] = sha256(path.read_bytes()).hexdigest()
    take = replay._Take(tmp_path, row, 13)
    np.testing.assert_allclose(take.times, [0, 0.05, 0.06])
    assert take.force_times[take.force.argmax()] == 0.055
    updates = []
    monkeypatch.setattr(replay.mj, "mj_step", lambda *a: pytest.fail("physics rerun"))
    monkeypatch.setattr(
        replay.mj, "mj_fwdPosition", lambda m, d: updates.append(d.qpos.copy())
    )
    scene = replay._Scene.__new__(replay._Scene)
    scene.model = scene.camera = scene.opts = None
    scene.data = SimpleNamespace(qpos=np.zeros(13))
    scene.inset = False
    scene.renderer = SimpleNamespace(
        update_scene=lambda *a, **k: None, render=lambda: np.zeros((1, 1, 3), np.uint8)
    )
    for frame in range(5):
        scene.photo(take, frame)
    np.testing.assert_array_equal(updates, poses)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        replay._Take(tmp_path, row, 13)


def test_immediate_overload_only_on_last_sample(tmp_path, ledgers):
    row = ledgers[0][0]
    path = tmp_path / row["trace"]
    poses = np.zeros((3, 13))
    np.savez(path, qpos=poses, forces=[0] * 11 + [15])
    assert replay._Take(tmp_path, row, 13).force[-1] == 15
    np.savez(path, qpos=poses, forces=[0] * 10 + [15, 1])
    with pytest.raises(ValueError, match="safety stop"):
        replay._Take(tmp_path, row, 13)


def test_cutaway_skips_unused_slots_and_invalid_objects():
    scene = replay._Scene.__new__(replay._Scene)
    scene.shoe, scene.pins, scene.left = 0, set(), 16
    scene.close = SimpleNamespace(lookat=np.zeros(3))
    scene.data = SimpleNamespace(geom_xpos=np.zeros((2, 3)))
    scene.model = SimpleNamespace(ngeom=2, nsite=0, geom_bodyid=[0, 1])
    scene.opts = None
    geoms = [
        SimpleNamespace(objid=i, objtype=replay.mj.mjtObj.mjOBJ_GEOM, rgba=[1, 1, 1, 1])
        for i in (0, 1, -1, 2)
    ]
    scene.renderer = SimpleNamespace(
        scene=SimpleNamespace(ngeom=4, geoms=geoms + [None]),
        update_scene=lambda *a, **k: None,
        render=lambda: np.zeros((1, 1, 3), np.uint8),
    )
    scene._cutaway(SimpleNamespace(paste=lambda *args: None))
    assert [g.rgba[3] for g in geoms] == [1, 0, 1, 1]


def test_decode_checks_frames_and_errors(monkeypatch):
    stream = dict(
        codec_name="h264",
        width=1920,
        height=1080,
        nb_read_frames="20",
        duration="1.0",
        r_frame_rate="20/1",
    )
    proc = SimpleNamespace(stdout=json.dumps(dict(streams=[stream])), stderr="")
    monkeypatch.setattr(replay.subprocess, "run", lambda *args, **kwargs: proc)
    assert replay._decode("video.mp4", 20)["streams"] == [stream]
    with pytest.raises(ValueError, match="timeline"):
        replay._decode("video.mp4", 21)
    proc.stderr = "damaged packet"
    with pytest.raises(ValueError, match="damaged packet"):
        replay._decode("video.mp4", 20)


def test_only_publish_after_decode_and_verify_ledgers(tmp_path, ledgers, monkeypatch):
    def encode(root, groups, video, preview):
        video.write_bytes(b"test video")
        preview.write_bytes(b"test preview")
        return [], 20

    def failed_decode(*args):
        raise ValueError("decode")

    for name, rows in zip(("episodes.jsonl", "decisions.jsonl"), ledgers):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(replay, "_encode", encode)
    monkeypatch.setattr(replay, "_decode", failed_decode)
    with pytest.raises(ValueError, match="decode"):
        replay.render(tmp_path)
    assert len(list(tmp_path.iterdir())) == 2
    monkeypatch.setattr(replay, "_decode", lambda path, n: {"frames": n})
    record = replay.render(tmp_path)
    assert record["new_physics_steps"] == 0 and record["duration_s"] == 1
    assert replay.verify(tmp_path) == record
    (tmp_path / "decisions.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        replay.verify(tmp_path)


def test_never_overwrites_existing_outputs(tmp_path):
    video = tmp_path / "replay.mp4"
    video.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        replay.render(tmp_path)
    assert video.read_bytes() == b"existing"
