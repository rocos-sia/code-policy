import numpy as np
import pytest

from franka_rsi.rsi.v6 import slider_env as slide
from franka_rsi.rsi.v6.runtime import Controller
from franka_rsi.rsi.v6.baselines import planar_push
from franka_rsi.rsi.v6.channels import Channels
from franka_rsi.rsi.v6.store import Store
from franka_rsi.rsi.v6.cold import Cold


@pytest.mark.parametrize("sign", [-1, 1])
def test_passive_slide_physics(sign):
    case = slide.make_layout(1120, 1290)
    case.update(start=-sign * 0.08, goal=sign * 0.06, direction=sign)
    m = slide.model_for(case)
    assert m.nu == 8 and m.nq == 10 and m.jnt_type[-1] == 2
    assert not np.any(m.actuator_trnid[:, 0] == 9)
    row = slide.run(case, teacher=True)
    assert (
        row["safe_success"] and row["stable_steps"] == 60 and row["first_contact"] > 0
    )
    assert (
        row["detached"]
        and row["error_m"] <= 0.005
        and abs(row["velocity_m_s"]) <= 0.005
    )
    assert row["peak_n"] == max(max(x["forces_n"]) for x in row["trace"]) <= 15
    assert row["steps"] == sum(len(x["slide_m"]) for x in row["trace"]) <= 1600
    with pytest.raises(ValueError):
        slide.run(case | dict(goal=case["half"]), teacher=True)
    with pytest.raises(ValueError):
        slide.run(case | dict(goal=case["start"]), teacher=True)


def test_fault_contact_no_label_outside_support(monkeypatch):
    case = slide.make_layout(1400, 1500)
    original = slide.panda._reset
    monkeypatch.setattr(
        slide.panda, "_reset", lambda m, l, s, t: original(m, l, s, t - [0, 0, 0.055])
    )
    row = slide.run(case, lambda o: [0.0] * 3)
    assert row["reason"] == "force_limit" and row["steps"] == 1
    assert row["peak_n"] > 15 and "label" not in row["trace"][0]


def test_point_contract_cold_and_mask(tmp_path):
    lib = Store(tmp_path, "unit", Channels.standard())
    p = planar_push()
    v = lib.propose(
        dict(
            goal=slide.GOAL,
            source="engineered",
            kind="revision",
            program=p,
            method="test",
            trigger="unit",
            teacher_steps=0,
        )
    )
    lib.publish(
        v,
        dict(
            passed=True,
            n=30,
            safe_sr=1,
            gain_pp=20,
            peak_n=9,
            lost_core=0,
            new_core_overloads=0,
        ),
    )
    row = slide.run(slide.make_layout(1500, 1600), Controller(p))
    o = row["trace"][0]["obs"]
    assert lib.retrieve(slide.GOAL, o, blocked=[v])[0] is None
    assert lib.retrieve(slide.GOAL, o | dict(frame="world"))[0] is None
    with Cold(lib, slide.GOAL) as remote:
        assert remote(o) == Controller(p)(o)
        assert (
            remote.first["selected"] == v and remote.first["training_tripwire_verified"]
        )
