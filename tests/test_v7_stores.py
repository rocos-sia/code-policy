import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from franka_rsi.rsi.v7 import stores


SKILL = {"kind": "pure_code", "preconditions": ["clear"], "program": {"gain": 2}}
BODY = {
    "robot_id": "a",
    "actuator_profile": "fast",
    "tau": 0.2,
    "ci": [0.1, 0.3],
    "sources": ["trial1"],
}
LAW = {
    "condition": "dry",
    "model": {"k": 2},
    "rmse": 0.01,
    "sources": ["trial1"],
    "uncertainty": 0.1,
}
LINEAGE = {"generation": 1, "parents": []}


def layers():
    result = (
        stores.ActionSkillStore(),
        stores.BodyKnowledgeStore(),
        stores.PhysicsLawStore(),
        stores.LearningExperienceStore(),
    )
    for store, record in zip(result, (SKILL, BODY, LAW, {"event": "学习\n1"})):
        assert store.add(record) == stores.digest(record)
    result[3].add({"event": "second"})
    return result


def test_digest_and_record_copy():
    record = {"b": ["é"], "a": 1}
    expected = hashlib.sha256(rb'{"a":1,"b":["\u00e9"]}').hexdigest()
    experiences = stores.LearningExperienceStore()
    assert experiences.add(record) == expected
    record["b"].clear()
    experiences.records[0]["b"].append("changed")
    assert experiences.records == [{"a": 1, "b": ["é"]}]
    with pytest.raises(ValueError):
        experiences.add({"loss": float("nan")})
    assert len(experiences.records) == 1


@pytest.mark.parametrize(
    "index, record",
    [
        (0, {**SKILL, "kind": "other"}),
        (0, {**SKILL, "preconditions": [False]}),
        (1, {**BODY, "tau": True}),
        (1, {**BODY, "actuator_profile": None}),
        (2, {**LAW, "model": []}),
        (2, {**LAW, "uncertainty": float("inf")}),
        (3, ["event"]),
        (3, {"nested": [{2: "two", 10: "ten"}]}),
    ],
)
def test_invalid_records(index, record):
    with pytest.raises(ValueError):
        layers()[index].add(record)


def test_lookup_scopes_and_versions(tmp_path):
    data = layers()
    data[0].add({**SKILL, "kind": "code_plus_residual"})
    data[1].add({**BODY, "tau": 0.25})
    data[1].add({**BODY, "actuator_profile": "slow", "tau": 0.5})
    data[1].add({**BODY, "robot_id": "b", "tau": 0.9})
    data[2].add({**LAW, "condition": "wet"})
    data[2].add({**LAW, "rmse": 0.02})
    root = stores.publish(tmp_path, data, LINEAGE)
    skills, body, laws, _, _ = stores.load(tmp_path, root)
    assert skills.records == data[0].records
    assert body.lookup("a", "fast")["tau"] == 0.25
    assert body.lookup("a", "slow")["tau"] == 0.5
    assert body.lookup("b", "fast")["tau"] == 0.9
    assert body.lookup("b", "slow") is None
    assert laws.lookup("dry") == [LAW, {**LAW, "rmse": 0.02}]
    assert laws.lookup("unknown") == []


def test_empty_layers_roundtrip(tmp_path):
    data = (
        stores.ActionSkillStore(),
        stores.BodyKnowledgeStore(),
        stores.PhysicsLawStore(),
        stores.LearningExperienceStore(),
    )
    root = stores.publish(tmp_path, data, {})
    assert (tmp_path / "l4_experience.jsonl").read_bytes() == b""
    *loaded, lineage = stores.load(tmp_path, root)
    assert all(store.records == [] for store in loaded)
    assert lineage == {}


def test_log_and_library_copies_are_identical_and_append_only(tmp_path):
    run = tmp_path / "logs/rsi-v7/first"
    library = tmp_path / "skill_library/v7/first"
    data = layers()
    run.mkdir(parents=True)
    (run / "unrelated").write_text("keep")
    root = stores.publish(run, data, LINEAGE)
    assert stores.publish(library, data, LINEAGE) == root
    assert (run / "unrelated").read_text() == "keep"
    assert len(list(library.iterdir())) == 6
    for path in library.iterdir():
        assert path.read_bytes() == (run / path.name).read_bytes()
    manifest = json.loads((library / "knowledge.json").read_bytes())
    assert manifest.pop("root") == root == stores.digest(manifest)
    for name, sha in manifest["files"].items():
        assert stores.file_sha(library / name) == sha
    assert manifest["records"]["l1_skills.json"] == [stores.digest(SKILL)]
    lines = (library / "l4_experience.jsonl").read_bytes().splitlines()
    assert [json.loads(line) for line in lines] == data[3].records
    data[3].add({"event": "later"})
    with pytest.raises(FileExistsError):
        stores.publish(library, data, LINEAGE)
    assert stores.load(library, root)[3].records == data[3].records[:2]
    assert stores.publish(library.with_name("second"), data, LINEAGE) != root


def test_partial_conflict_preserves_existing_files(tmp_path):
    target = tmp_path / "l5_meta_lineage.json"
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        stores.publish(tmp_path, layers(), LINEAGE)
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"existing"


@pytest.mark.parametrize(
    "name",
    [
        "l1_skills.json",
        "l2_body.json",
        "l3_physics_laws.json",
        "l4_experience.jsonl",
        "l5_meta_lineage.json",
        "knowledge.json",
    ],
)
def test_detects_tamper_even_if_valid_json(tmp_path, name):
    root = stores.publish(tmp_path, layers(), LINEAGE)
    with (tmp_path / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        stores.load(tmp_path, root)


def test_external_pin_and_record_versions(tmp_path):
    root = stores.publish(tmp_path, layers(), LINEAGE)
    path = tmp_path / "knowledge.json"
    manifest = json.loads(path.read_bytes())
    manifest.pop("root")
    manifest["records"]["l2_body.json"] = [stores.digest({})]
    manifest["root"] = stores.digest(manifest)
    path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n")
    with pytest.raises(ValueError, match="root mismatch"):
        stores.load(tmp_path, root)
    with pytest.raises(ValueError, match="Record hash mismatch"):
        stores.load(tmp_path, manifest["root"])


def test_cold_read_in_fresh_process(tmp_path):
    data = layers()
    root = stores.publish(tmp_path, data, LINEAGE)
    before = {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    script = """
import json
import sys
from franka_rsi.rsi.v7.stores import load
*stores, lineage = load(sys.argv[1], sys.argv[2])
for store in stores:
    row = store.records[0]
    try:
        store.add(row)
    except TypeError:
        pass
    else:
        raise AssertionError('mutable snapshot')
    row.clear()
print(json.dumps([*[store.records for store in stores], lineage]))
"""
    output = subprocess.check_output(
        [sys.executable, "-B", "-c", script, str(tmp_path), root],
        cwd=Path(__file__).resolve().parents[1],
    )
    assert json.loads(output) == [*[store.records for store in data], LINEAGE]
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
