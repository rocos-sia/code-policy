from copy import deepcopy
import pytest

from franka_rsi.rsi.v6 import improve, learner
from franka_rsi.rsi.v6.batches import pin


def test_update_needs_paired_evidence_no_score_feedback():
    state = dict(residual=1.0, separation=0.03, lag=0.04, baseline=0.0)
    h = [
        dict(route=k, n=4, safe_sr=sr, steps=20, overloads=0)
        for k, sr in (("probe", 0), ("program", 1), ("program", 1))
    ]
    item = dict(state=state, history=h, split="train")
    with pytest.raises(PermissionError):
        improve.update(learner.PARENT, [item | {"split": "gate"}], {})
    children, stats, _ = improve.update(learner.PARENT, [item], {})
    assert stats[0]["effects"]["program"]["gain"] == 1
    assert not children[0]["probe"] and children[0]["minimum_structures"] == 1
    assert not improve.update(learner.PARENT, [item | {"history": h[:2]}], {})[0]
    assert not improve.update(children[0], [item], {})[0]


def test_meta_reject_all_and_honor_safety_before_cost():
    parent = dict(
        safe_sr=1,
        cost=80,
        core_success={"a", "b"},
        core_overloads=set(),
        adapt_overloads=set(),
        overloads=0,
    )
    children = {
        k: parent | dict(cost=20) | bad
        for k, bad in [
            ("lost", dict(core_success={"a"})),
            ("unsafe", dict(overloads=1)),
            ("lower", dict(safe_sr=0.8)),
        ]
    }
    best, fail = improve.choose(parent, children)
    assert best == "P0" and len(fail) == 3
    assert improve.choose(parent, {"good": parent | dict(cost=79)}) == ("good", [])
    with pytest.raises(ValueError):
        improve.choose(parent, children | {"other": parent})


def test_checkpoint_cannot_change_or_relabel(tmp_path):
    v = dict(student={"states": []})
    path = tmp_path / "frozen.json"
    pin(path, v)
    pin(path, deepcopy(v))
    with pytest.raises(PermissionError):
        pin(path, v | dict(extra="replacement"))
