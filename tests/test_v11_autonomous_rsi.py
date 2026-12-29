import json
import numpy as np
import pytest
from franka_rsi.rsi.v11_autonomous_rsi import learner, study, policy, recount
from franka_rsi.rsi.v11_autonomous_rsi.plant import rail, fixture


@pytest.mark.parametrize(
    "text",
    [
        "stroke(speed=1+1)",
        "stroke(unknown=1)",
        "stroke(speed=1e309)",
        "stroke(speed=True)",
        "open('a')",
        "stroke(offset=[1,2])",
        "stroke(retry=-1)",
        "stroke(speed=foo.bar)",
        "stroke(**{})",
        "stroke(speed=1,speed=2)",
        "stroke(weights=[0]*4)",
    ],
)
def test_ast_rejection(text):
    with pytest.raises(ValueError):
        policy.parse(text)


def test_literal_and_network_disabled():
    p = policy.parse("stroke(height=39, offset=[-1,2,0], retry=3)")
    assert p["offset"] == [-1, 2, 0] and p["height"] == 39
    with pytest.raises(PermissionError):
        policy.propose_llm({}, "openai")


def test_meta_update_no_teacher_leak():
    group = [
        dict(
            diagnosis=dict(signature="anonymous"),
            choices=[dict(tool=learner.TOOLS[3])],
            strict=1,
            winner=learner.TOOLS[3],
            validation_failures=1,
        )
    ]
    u = learner.update(group)
    assert u["rules"]["anonymous"]["order"][0] == 3
    assert u["rules"]["anonymous"]["margin"] == 1
    assert not learner.U0["rules"]
    assert sorted(u["rules"]["anonymous"]["order"]) == list(range(5))


def test_truncated_trial():
    e, t, o = rail(fixture("nominal", 42), policy.BASE, 51)
    assert e["steps"] == len(t["totals"]) == 51
    assert set(o) == {"samples", "goal", "retreats", "stage"}
    assert np.asarray(o["samples"]).shape[1] == 8
    assert all(
        x not in json.dumps(o) for x in ["nominal", "seed", "delay", "wave", "mass"]
    )


def test_offline_reproducible():
    e, t, o = rail(fixture("nominal", 21), policy.BASE, 1800)
    assert e["reason"] == "success"
    assert learner.modify_code_policy(
        o, policy.BASE, 0, np.random.default_rng(123)
    ) == learner.modify_code_policy(o, policy.BASE, 0, np.random.default_rng(123))
    recount.verify_episode(dict(e, teacher_steps=0, role="initial"), t)
    with pytest.raises(ValueError):
        recount.verify_episode(dict(e, teacher_steps=1, role="initial"), t)


def test_exclusive_lock(tmp_path):
    lock = tmp_path / "sealed_lock.json"
    study.write(lock, {"freeze": "a"})
    with pytest.raises(FileExistsError):
        study.write(lock, {"freeze": "b"})
    assert recount.read(lock) == {"freeze": "a"}


def test_detect_source_change(tmp_path):
    p = tmp_path / "agent.py"
    p.write_text("x = 1")
    v = recount.digest(recount.sources(tmp_path))
    p.write_text("x = 2")
    assert v != recount.digest(recount.sources(tmp_path))
