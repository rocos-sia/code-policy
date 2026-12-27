"""Cross-checks on real Panda rollouts without using the terminal study cases."""

import json
import os
import subprocess
import sys

import pytest
from franka_rsi.rsi.v7 import experiments as exp, recount, stores, student
from franka_rsi.rsi.v7.meta_evolve import MetaImprover, verdict
from franka_rsi.rsi.v7.protocol import make_case, Port, PROFILE


def test_paired_gate_retention_precedes_total():
    base = dict(case="pair", success=[True, False, False], charge=12800, unsafe=0)
    replacement = dict(base, success=[False, True, True], charge=100)
    assert "lost held-out success" in verdict([base], [replacement])[1]


def test_independent_physics_rejects_tampering(tmp_path):
    (tmp_path / "traces").mkdir()
    c = make_case("slide", 7800, 1)
    port = Port(tmp_path, 1, "fixture", c, "arm")
    port("probe", 0, student.program(student.constant(0.002), 0.006))
    r = dict(port.rows[0], id=1)
    recount.verify_physics(tmp_path, r)
    with pytest.raises(ValueError):
        recount.verify_physics(tmp_path, dict(r, safe_success=not r["safe_success"]))
    with (tmp_path / r["trace"]).open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="trace hash"):
        recount.verify_physics(tmp_path, r)


def test_port_only_charges_physical_support_and_validation(tmp_path):
    (tmp_path / "traces").mkdir()
    c = make_case("slide", 7801, 3)
    policy = MetaImprover()
    rows, result = exp.adapt_job(
        (tmp_path, 3, "development", c, "parent", policy, None, None)
    )
    decisions = [dict(category="adapt_job", after_episode=len(rows), data=result)]
    for i, r in enumerate(rows, 1):
        r["id"] = i
    recount.validate_adapt(rows, decisions, dict(budget=12800))
    rows[-1]["index"] = 0
    with pytest.raises(ValueError):
        recount.validate_adapt(rows, decisions, dict(budget=12800))


def test_exact_scope_and_cold_execution_of_both_kinds(tmp_path):
    layers = (
        stores.ActionSkillStore(),
        stores.BodyKnowledgeStore(),
        stores.PhysicsLawStore(),
        stores.LearningExperienceStore(),
    )
    l1, l2, l3, _ = layers
    m = student.constant(0.003)
    for kind, model in [
        ("pure_code", m),
        ("code_plus_residual", dict(m, radial=[0.5], coef=[0.003, 0.0004])),
    ]:
        l1.add(
            dict(
                kind=kind,
                program=student.program(model, 0.006),
                preconditions=["chord"],
            )
        )
    l2.add(
        dict(
            robot_id="one",
            actuator_profile=PROFILE,
            tau=0.05,
            ci=[0.02, 0.08],
            sources=["a"],
        )
    )
    l3.add(
        dict(
            scope=["one", PROFILE],
            onset=0.05,
            verified=True,
            condition="sliding_contact",
            model=m,
            rmse=0.001,
            uncertainty=0.001,
            sources=["a"],
        )
    )
    assert exp.knowledge({"robot": "one"}, layers)[1] == m
    assert exp.knowledge({"robot": "two"}, layers)[1] is None
    path = tmp_path / "data"
    pin = stores.publish(path, layers, {})
    code = """from franka_rsi.rsi.v7 import physics,stores
from pathlib import Path
import sys,json
store=stores.load(Path(sys.argv[1]),sys.argv[2])[0]
c=physics.layout("slide",731,15,1,.12,.25,2.4,.075)
print(json.dumps([physics.run(c,store.controller(i))["safe_success"] for i in (0,1)]))
"""
    out = subprocess.check_output(
        [sys.executable, "-c", code, str(path), pin],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert json.loads(out) == [True, True]
    stores.load(path, pin)
