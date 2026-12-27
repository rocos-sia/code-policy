import pytest
from franka_rsi.rsi.v6 import expansion, continual
from franka_rsi.rsi.v6.batches import Batches
from franka_rsi.rsi.v6.protocol import Ledger, save
from types import SimpleNamespace


def test_curriculum_quota_and_shortfall():
    proposals = expansion.propose([("A", True), ("B", False)], 42)
    assert proposals[:2] == [("A", "forgetting"), ("B", "weakness")]
    assert len(expansion.approve(proposals, 43, {})) == 4
    assert not expansion.approve([("A", "uniform")] * 4, 43, {})
    assert not expansion.approve([("A", "change_reward"), ("final", "uniform")], 43, {})


def test_identical_batch_resume_without_simulation(tmp_path):
    save(tmp_path / "manifest.json", {})
    for f in ("ledger.jsonl", "episodes.jsonl"):
        (tmp_path / f).touch()
    exp = SimpleNamespace(
        ledger=Ledger(tmp_path, create=True), path=tmp_path, log=lambda *a, **k: None
    )
    b = Batches(exp)
    cases = [dict(id="test", max_steps=10)]
    result = dict(steps=9, teacher_steps=0, safe_success=False, peak_n=0.0)
    b.batch("demo-train", "probe", cases, lambda c: result, unit="demo")
    exp.ledger = Ledger(tmp_path)
    restored = Batches(exp)
    restored.batch(
        "demo-train", "probe", cases, lambda c: pytest.fail("retrained"), unit="demo"
    )
    assert exp.ledger.state["run"] == 9 and restored.left("demo")["calls"] == 11
    with pytest.raises(PermissionError):
        restored.batch(
            "demo-train", "probe", cases, None, unit="demo", student="replacement"
        )
    with pytest.raises(PermissionError):
        restored.batch("test", "private", cases, None, unit="demo", teacher=True)
    with pytest.raises(PermissionError):
        restored.batch(
            "demo-train", "over", [dict(id="test", max_steps=120000)], None, unit="demo"
        )
    exp.ledger.reserve("lost", 20)
    with pytest.raises(PermissionError):
        Batches(exp)
    assert Ledger(tmp_path).state["run"] == 29


def test_transfer_cannot_count_as_a_second_skill():
    cases = [dict(id=str(i), config_seed=i // 3, layout_seed=i + 30) for i in range(30)]

    def rows(n, ok):
        return [
            dict(
                case=str(i),
                safe_success=ok,
                overload=False,
                peak_n=1.0,
                steps=10,
                reason="done",
            )
            for i in range(n)
        ]

    groups = {arm: rows(30, False) for arm in continual.BASE}
    groups.update(directA=rows(30, True), candidate=rows(30, True))
    pre = (rows(6, True), rows(4, True))
    ok = dict(safe_sr=1.0, overloads=0)
    assert not continual.locked_gate(groups, pre, pre, cases, ok, ok)["passed"]
    groups["directA"] = rows(30, False)
    assert continual.locked_gate(groups, pre, pre, cases, ok, ok)["passed"]
    assert not continual.locked_gate(
        groups, pre, (pre[0], rows(4, False)), cases, ok, ok
    )["passed"]
