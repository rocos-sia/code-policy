"""A closed seed set and a content-verified file store for acquisitions."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[3]
V13 = "franka_rsi.rsi.v13_ruabench_multitask.skills."


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(canonical(value) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    return path


def _seed(module, cls, keywords, patterns, description, lesson):
    return dict(
        module_path=module,
        class_name=cls,
        keywords=keywords.split(),
        prompt_patterns=patterns,
        description=description,
        experience_card=lesson,
    )


# Pattern clauses are conjunctive. Within a clause, whitespace separates alternatives.
SEEDS = {
    "C-TR-01": _seed(
        "franka_rsi.rsi.v12_ruabench_live.controller",
        "CTr01Policy",
        "parcel package pick conveyor motion prediction tracking gripper occlusion",
        [["parcel package", "basket pick #"]],
        "Pick and inspect a numbered parcel.",
        "Track belt velocity using image timestamps. Predict the intercept at contact, "
        "then use measured finger width to distinguish a grasp from an empty close.",
    ),
    "W-U12": _seed(
        V13 + "probe_buttons",
        "ProbeButtonsPolicy",
        "button buttons bin diverter ball probe visual servoing contact stall",
        [["button buttons diverter", "ball", "bin"]],
        "Probe a switch and observe the resulting route.",
        "Measure a visual baseline before pressing. Accept a contact stall only near "
        "the intended press axis and reobserve the effect after retracting.",
    ),
    "D-LEAK-02": _seed(
        V13 + "stop_leak",
        "StopLeakPolicy",
        "water faucet tap leak valve contact lever occlusion servoing",
        [["faucet tap", "water packages leak"]],
        "Locate a valve and stop a leak.",
        "Localize all stations before arm occlusion. Follow the lever's pivot arc "
        "with short Cartesian steps and release only after the end stop.",
    ),
    "W-U17": _seed(
        V13 + "match_rod",
        "MatchRodPolicy",
        "rod channel slot bar motion prediction moving alignment gripper yaw",
        [["rod rods bar bars", "channel slots groove"]],
        "Align rods with moving channels.",
        "Estimate yaw and length on the object's top plane. Update the moving goal "
        "through descent and keep the release axis aligned during finger opening.",
    ),
    "W-U07": _seed(
        V13 + "hang_mug",
        "HangMugPolicy",
        "mug cup rack peg moving visual servoing grasp gripper control",
        [["mug cup", "peg rack"]],
        "Thread a handle onto a moving peg.",
        "Pinch a rigid rim away from the insertion path. Compensate the offset "
        "between the grasp and the handle, tracking peg motion through release.",
    ),
    "BALL-REFLECT-01": _seed(
        V13 + "bank_ball",
        "BankBallPolicy",
        "rebound board ball reflection motion prediction trajectory visual calibration",
        [["rebound", "board"]],
        "Orient a board to redirect a moving ball.",
        "Back-project silhouettes at their actual height. Account for surface "
        "thickness and object radius when mapping an impact point to a tool pose.",
    ),
}


class SkillEntry(dict):
    """Resolve promoted files independently of cwd without serializing host paths."""

    base = Path(".")


def module_file(entry) -> Path:
    if entry.get("origin") == "k0_seed":
        seed = SEEDS.get(entry["skill_id"])
        if seed is None or any(entry.get(k) != v for k, v in seed.items()):
            raise ValueError("Unregistered atomic module or modified seed metadata")
        return ROOT.joinpath(*entry["module_path"].split(".")).with_suffix(".py")
    if (
        entry.get("origin") != "v14_acquired"
        or entry.get("class_name") != "Policy"
        or not re.fullmatch(r"V14-[0-9a-f]{16}", entry["skill_id"])
    ):
        raise ValueError("Invalid acquired skill")
    path = Path(entry["module_path"])
    if (
        path.suffix != ".py"
        or ".." in path.parts
        or not path.is_absolute()
        and path.parent != Path("promoted")
    ):
        raise ValueError("Invalid promoted path")
    return (getattr(entry, "base", Path(".")) / path).resolve()


def build_k0_registry(target_dir) -> Path:
    entries = []
    for skill_id, seed in SEEDS.items():
        entry = dict(
            seed,
            skill_id=skill_id,
            origin="k0_seed",
            lineage=dict(
                run_id=None, candidate_gen=None, audit_event_id=None, dev_scores=[]
            ),
        )
        entry["module_sha256"] = digest(module_file(entry).read_bytes())
        entries.append(entry)
    return write_json(Path(target_dir) / "registry.json", {"skills": entries})


def load_registry(path):
    path = Path(path).resolve()
    raw = json.loads(path.read_bytes())
    seen = set()
    skills = []
    for row in raw["skills"]:
        entry = SkillEntry(row)
        entry.base = path.parent
        module_file(entry)
        if entry["skill_id"] in seen or not re.fullmatch(
            "[0-9a-f]{64}", entry["module_sha256"]
        ):
            raise ValueError("Duplicate id or invalid module digest")
        seen.add(entry["skill_id"])
        skills.append(entry)
    return {"skills": skills}


def _entries(registry):
    if isinstance(registry, (str, Path)):
        registry = load_registry(registry)
    for entry in registry["skills"]:
        if not entry.get("quarantined") and entry.get("enabled", True):
            module_file(entry)
            yield entry


_STOPWORDS = frozenset(
    "a an the to of in on at by for from into onto with and or as is are be it its that this so all each both use using make keep".split()
)


def _words(prompt):
    return set(re.findall("[a-z]+|#", re.sub(r"\d+", "#", prompt.casefold())))


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _content_words(prompt):
    return {_stem(w) for w in (_words(prompt) - _STOPWORDS)}


def match_prompt(prompt, registry):
    """Only exact IDs, seed clauses or an acquired instruction can activate a policy."""
    normalized = " ".join(prompt.casefold().split())
    words = _words(prompt)
    content = _content_words(prompt)
    best = (None, 0.0, [])
    for entry in _entries(registry):
        sid = entry["skill_id"]
        if normalized == sid.casefold():
            return sid, 1.0, [sid]
        for pattern in entry["prompt_patterns"]:
            if isinstance(pattern, str):
                if normalized == " ".join(pattern.casefold().split()):
                    return sid, 1.0, [pattern]
                terms = _content_words(pattern)
                shared = content & terms
                denom = min(len(content), len(terms))
                score = len(shared) / max(1, denom)
                if len(shared) >= 2 and score >= 0.45 and score > best[1]:
                    best = sid, score, sorted(shared)
            else:
                matches = [words.intersection(clause.split()) for clause in pattern]
                if matches and all(matches) and best[1] < 0.99:
                    best = sid, 0.99, sorted(set.union(*matches))
    return best


def retrieve_experience_cards(prompt, registry, top_k=3):
    terms = _words(prompt)
    ranked = []
    for row in _entries(registry):
        if row["origin"] != "k0_seed":
            continue
        card = {
            k: row[k]
            for k in ("skill_id", "keywords", "description", "experience_card")
        }
        score = 3 * len(terms.intersection(card["keywords"])) + len(
            terms & _words(card["description"] + " " + card["experience_card"])
        )
        ranked.append((score, card))
    ranked.sort(key=lambda r: -r[0])
    return [card for _, card in ranked[: max(0, top_k)]]


_load_lock = threading.Lock()


def load_skill_class(entry, verify_sha256=True):
    """Hash the actual source, bypass stale bytecode and isolate non-seed imports."""
    path = module_file(entry)
    source = path.read_bytes()
    sha = digest(source)
    if verify_sha256 and sha != entry["module_sha256"]:
        raise ValueError(f"SHA-256 mismatch for {entry['skill_id']}")
    if entry["origin"] == "v14_acquired":
        from .sandbox import IsolatedPolicy

        class Policy(IsolatedPolicy):
            def __init__(self):
                super().__init__(path, sha)

        return Policy

    name = entry["module_path"] + "_verified_" + sha
    with _load_lock:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                exec(compile(source, str(path), "exec"), module.__dict__)
            except BaseException:
                del sys.modules[name]
                raise
        return getattr(sys.modules[name], entry["class_name"])
