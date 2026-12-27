"""V6 host boundary counterexamples. All library fixtures live under tmp_path."""

import pytest

from franka_rsi.rsi.v6.channels import Channels, PUBLIC
from franka_rsi.rsi.v6.store import Store


def test_legacy_reuse_contact_restores_wrench_without_enable():
    from franka_rsi.rsi import vision_tasks as legacy
    from franka_rsi.rsi.contact_tools import ContactSkill, OBS_KEYS

    # Isolate the real transition from unrelated rollouts in Session.__init__.
    session = legacy.Session.__new__(legacy.Session)
    session.skill = legacy.Skill(
        legacy.RobotBodyModel(), ContactSkill(legacy.peg.BLIND_KEYS), legacy.ConveyorSkill({})
    )
    session.library = ContactSkill(OBS_KEYS)
    assert session.skill.contact.blind
    candidate, steps, evidence = session._apply("reuse_contact")
    assert "fz" in candidate.contact.keys
    assert not candidate.contact.blind and (steps, evidence) == (0, {})


# Synthetic unit-test gate ticket. No score, validation or rollout is claimed.
TICKET = dict(
    passed=True, n=30, safe_sr=0.8, gain_pp=20.0, peak_n=15.0, lost_core=0, new_core_overloads=0, fixture=True
)
OBS = dict(
    pivot=[0.4, 0, 0.17],
    tip=[0.52, 0, 0.17],
    tcp=[0.52, 0, 0.22],
    gripper=0.001,
    goal=0.4,
    direction=1,
    time=0.0,
    stamp=0.0,
    frame="world",
)
GOAL = "orient_and_release"


def proposal(speed=0.003, **extra):
    step = dict(
        frame="chord", origin="tcp", offset=[0.0, 0.0, 0.01], speed=speed, until="near", threshold=0.002
    )
    return (
        dict(
            goal=GOAL,
            program={"states": [step]},
            source="engineered",
            kind="new_skill",
            trigger="test fixture",
            method="fixture",
            teacher_steps=0,
        )
        | extra
    )


def weights():
    return dict(coef=[[0.0] * 3 for _ in range(13)], mean=[0.0] * 12, scale=[1.0] * 12, label_mean=[0.0] * 3)


@pytest.fixture
def library(tmp_path):
    return Store(tmp_path, "test", Channels.standard())


def test_sensor_hardware_and_explicit_paid_enable():
    calls = []

    def payment(name):
        calls.append(name)
        return True

    with pytest.raises(PermissionError, match="hardware"):
        Channels(["rx"], ["rx"]).enable("fz", validate=lambda _: True, charge=payment)
    channels = Channels(["rx", "fz"], ["rx"])
    with pytest.raises(PermissionError, match="enabled"):
        channels.require(["fz"])
    with pytest.raises(PermissionError):
        channels.enable("fz", validate=lambda _: False, charge=payment)
    assert not calls
    with pytest.raises(PermissionError):
        channels.enable("fz", validate=lambda _: True, charge=lambda _: False)
    enabled = channels.enable("fz", validate=lambda _: True, charge=payment)
    enabled.require(["fz"])
    assert calls == ["fz"] and "fz" not in channels.enabled


def test_legacy_wrench_model_cannot_grant_or_conceal_inputs():
    from franka_rsi.rsi.contact_tools import ContactSkill, OBS_KEYS
    from franka_rsi.rsi.peg_in_hole_tools import BLIND_KEYS

    full = ContactSkill(OBS_KEYS)
    spoofed = ContactSkill(BLIND_KEYS)
    for channels in (Channels(BLIND_KEYS, BLIND_KEYS), Channels(OBS_KEYS, BLIND_KEYS)):
        with pytest.raises(PermissionError):
            channels.require_legacy(full, OBS_KEYS)
        with pytest.raises(PermissionError, match="omits"):
            channels.require_legacy(spoofed, OBS_KEYS)
    Channels(OBS_KEYS, OBS_KEYS).require_legacy(full, OBS_KEYS)


def test_restore_rechecks_authority_on_load_rollback_compose_and_execute(library, tmp_path):
    first = library.publish(library.propose(proposal()), TICKET)
    second = library.publish(library.propose(proposal(0.004, parent=first, dependencies=[first])), TICKET)
    before = library.snapshot()
    closed = Channels(PUBLIC, set(PUBLIC) - {"tip"})
    restart = Store(tmp_path, "test", closed)
    assert restart.retrieve(GOAL, OBS)[0] is None
    for operation in (
        lambda: restart.restore(before["sha256"]),
        lambda: restart.load(second),
        lambda: restart.rollback(first),
        lambda: restart.propose(proposal(0.005, dependencies=[second])),
        lambda: restart.execute(second),
    ):
        with pytest.raises(PermissionError, match="tip"):
            operation()
    policy = library.execute(second)
    assert policy(OBS)[2] > 0
    library.channels = closed
    with pytest.raises(PermissionError, match="tip"):
        policy(OBS)
    assert restart.snapshot() == before
    active = Store(tmp_path, "test", Channels.standard())
    assert active.restore(before["sha256"]) == before
    with pytest.raises(ValueError, match="snapshot"):
        active.restore("0" * 64)
    active.rollback(first)
    restored = active.snapshot()
    assert restored["history"][:-1] == before["history"]
    assert restored["published"][GOAL] == first
    assert active.load(second)[0]["dependencies"] == [first]


def test_untrusted_fields_and_hidden_labels(library):
    for key in ("teacher", "task_id", "seed", "filename", "import", "weights_path", "observation_keys"):
        with pytest.raises(ValueError):
            library.propose(proposal(**{key: "forbidden"}))
        with pytest.raises(ValueError):
            library.propose(proposal(program=proposal()["program"] | {key: "forbidden"}))
    v = library.publish(library.propose(proposal()), TICKET)
    # Changing hidden metadata outside the wire packet leaves all decisions equal.
    cases = [dict(obs=OBS, task_id=i, filename=str(i), seed=i * 2) for i in range(2)]
    actions = []
    for case in cases:
        chosen, _ = library.retrieve(GOAL, case["obs"])
        actions.append(library.execute(chosen)(case["obs"]))
    assert actions[0] == actions[1]
    for key in ("task_id", "teacher_action", "judge", "fz"):
        bad = OBS | {key: 123}
        assert library.retrieve(GOAL, bad)[0] is None
        with pytest.raises(ValueError):
            library.execute(v)(bad)


def test_effect_identity_preview_and_quarantine(library):
    version = library.propose(proposal())
    assert library.propose(proposal(skill_id="alias")) == version
    library.validate(version)
    assert library.retrieve(GOAL, OBS)[0] is None
    assert library.retrieve(GOAL, OBS, preview=version)[0] == version
    assert library.retrieve("push", {}, preview=version)[0] is None
    with pytest.raises(PermissionError):
        library.load(version)
    library.publish(version, TICKET)
    snap = library.snapshot()
    library.publish(version, TICKET)
    assert library.snapshot() == snap
    assert library.retrieve(GOAL, OBS | {"tip": [1.0, 0.0, 1.0]})[0] is None
    other = library.publish(library.propose(proposal(0.004)), TICKET)
    assert library.load(other)[0]["kind"] == "revision"
    assert library.retrieve(GOAL, OBS, blocked=[version])[0] is None
    assert library.retrieve(GOAL, OBS, blocked=[GOAL])[0] is None
    assert library.retrieve(GOAL, OBS)[0] == other
    failed = library.propose(proposal(0.005))
    library.quarantine(failed, "fixture rejected")
    with pytest.raises(PermissionError):
        library.publish(failed, TICKET)
    assert library.snapshot()["statuses"][failed] == "quarantined"


@pytest.mark.parametrize(
    "violation",
    [
        {"passed": False},
        {"safe_sr": 0.799},
        {"peak_n": 15.01},
        {"n": 29},
        {"gain_pp": 19.99},
        {"new_core_overloads": 1},
        {"lost_core": 1},
    ],
)
def test_failed_validation_never_activates_candidate(library, violation):
    candidate = library.propose(proposal())
    with pytest.raises(ValueError):
        library.publish(candidate, TICKET | violation)
    library.quarantine(candidate, "unit test gate rejection")
    assert library.retrieve(GOAL, OBS)[0] is None


@pytest.mark.parametrize("bad", ["../a", "..", "/absolute", r"f\ile", "foo:bar", "x/y"])
def test_no_branch_escape(tmp_path, bad):
    with pytest.raises(ValueError):
        Store(tmp_path, bad, Channels.standard())


def test_level1_rejects_links_and_version_paths(tmp_path):
    (tmp_path / "skill_library").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(PermissionError):
        Store(tmp_path, "test", Channels.standard())
    (tmp_path / "skill_library").unlink()
    library = Store(tmp_path, "test", Channels.standard())
    with pytest.raises(ValueError):
        library.load("../forbidden")


def test_interrupted_commit_preserves_previous_route(library, tmp_path, monkeypatch):
    import os

    original = os.replace
    first = library.publish(library.propose(proposal()), TICKET)
    pending = library.propose(proposal(0.005))
    before = library.snapshot()

    def power_loss(src, dst):
        if dst.name == "index.json":
            raise OSError("fixture power failure")
        original(src, dst)

    with monkeypatch.context() as scope:
        scope.setattr(os, "replace", power_loss)
        with pytest.raises(OSError):
            library.publish(pending, TICKET)
    restarted = Store(tmp_path, "test", Channels.standard())
    assert restarted.snapshot() == before
    assert restarted.retrieve(GOAL, OBS)[0] == first
    restarted.publish(pending, TICKET)
    assert restarted.retrieve(GOAL, OBS)[0] == pending


def test_bad_model_shapes_and_nonfinite_data(library):
    spec = proposal(program={"states": [], "model": "bc"})
    for bad in (
        {"mean": [0.0]},
        {"coef": [[0.0]]},
        {"scale": [0.0] * 12},
        {"label_mean": [float("nan")] * 3},
        {"pickle": "forbidden"},
    ):
        with pytest.raises(ValueError):
            library.propose(spec, weights() | bad)
    assert not library.snapshot()["statuses"]


def test_missing_or_changed_weights_never_retrain(library):
    stamp = library.propose(proposal(program={"states": [], "model": "bc"}), weights())
    library.publish(stamp, TICKET)
    spec, model = library.load(stamp)
    assert model == weights()
    path = library.path / spec["skill"]["weights_path"]
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        library.execute(stamp)
    assert library.retrieve(GOAL, OBS)[0] is None
    path.unlink()
    with pytest.raises(FileNotFoundError):
        library.load(stamp)
    assert not path.exists()


def test_body_scope_memory_and_readonly_export(library, tmp_path):
    device = dict(device="panda-1", calibration="2026.2")
    value = dict(camera_bias_m=0.001)
    library.remember("body", device, value)
    library.remember("failure", "world", "lag")
    library.remember("failure", "world", "slip")
    library.remember("learning_rule", "world", "probe")
    restarted = Store(tmp_path, "test", Channels.standard())
    assert restarted.recall("body", device) == [value]
    assert restarted.recall("body", device | {"device": "panda-2"}) == []
    assert restarted.recall("body", device | {"calibration": "2026.1"}) == []
    assert restarted.recall("failure", "world") == ["lag", "slip"]
    assert restarted.recall("learning_rule", "world") == ["probe"]
    version = library.publish(library.propose(proposal()), TICKET)
    rejected = library.propose(proposal(0.005))
    library.quarantine(rejected, "rejected fixture")
    target = tmp_path / "cold"
    target.mkdir()
    readonly = Store(tmp_path, "test", Channels.standard(), readonly=True)
    cold = readonly.export_published(target)
    with pytest.raises(FileExistsError):
        readonly.export_published(target)
    snap = cold.snapshot()
    assert cold.recall("body", device) == [value] and not cold.recall("failure", "world")
    assert cold.execute(version)(OBS) == library.execute(version)(OBS)
    assert not (cold.path / f"{rejected}.json").exists()
    for attempt in (
        lambda: cold.propose(proposal(0.006)),
        lambda: cold.publish(version, TICKET),
        lambda: cold.rollback(version),
        lambda: cold.remember("body", device, value),
    ):
        with pytest.raises(PermissionError):
            attempt()
    assert cold.snapshot() == snap


def test_missing_index_cannot_silently_reinitialize(library, tmp_path):
    library.propose(proposal())
    (library.path / "index.json").unlink()
    with pytest.raises(ValueError, match="Missing index"):
        Store(tmp_path, "test", Channels.standard())


def test_cold_dependency_closure(library, tmp_path):
    first = library.publish(library.propose(proposal()), TICKET)
    other = library.publish(library.propose(proposal(0.005)), TICKET)
    child = library.publish(library.propose(proposal(0.007, dependencies=[first])), TICKET)
    (tmp_path / "cold").mkdir()
    copy = library.export_published(tmp_path / "cold")
    assert copy.snapshot()["statuses"] == {first: "retired", child: "published"}
    assert not (copy.path / f"{other}.json").exists()
    assert copy.retrieve(GOAL, OBS)[0] == child
    assert copy.retrieve(GOAL, OBS, blocked=[first])[0] is None
    (copy.path / f"{first}.json").unlink()
    assert copy.retrieve(GOAL, OBS)[0] is None


def test_no_private_nested_observations(library):
    library.publish(library.propose(proposal()), TICKET)
    for patch in (
        {"tip": [0.0, 0.2, {"seed": 0}]},
        {"gripper": "answer"},
        {"stamp": 0.01},
        {"tcp": [0, 0]},
        {"direction": True},
    ):
        assert library.retrieve(GOAL, OBS | patch)[0] is None
