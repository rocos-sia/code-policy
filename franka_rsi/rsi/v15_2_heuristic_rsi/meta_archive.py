"""Only the historical, authenticated aggregates and anonymous cards enter M."""

import json
from pathlib import Path

from ..v14_1_continuous_rsi.brain import experience_cards
from ..v14_autonomous_acquisition.registry import ROOT, canonical, digest, write_json
from ..v15_1_closed_loop_meta_rsi import freeze as previous
from ..v15_1_closed_loop_meta_rsi.snapshot import K7, require_k7
from ..v15_meta_rsi.meta_archive import archive_digest as archive_digest
from .heuristic_api import DEV, scrub, validate_input

ARCHIVE = "v15_2_archive_summary.json"


def anonymous_cards(cards):
    return [
        dict(
            skill_id=f"card{i}",
            experience_card=scrub(c["experience_card"]),
            description=scrub(c.get("description", "")),
            keywords=[scrub(k) for k in c.get("keywords", [])],
        )
        for i, c in enumerate(cards)
    ]


def archive_summary():
    root = ROOT / "skill_library"
    path = root / "v15_1_frozen/freeze_manifest.json"
    frozen = previous.require_freeze(path)
    data = json.loads(path.with_name(previous.ARCHIVE).read_bytes())
    record = previous.verify_u1_star_manifest(
        root / "v15_1_meta_val_result/u1_star_manifest.json", frozen["freeze_sha256"]
    )
    if record["synthetic"] or record["archive_sha256"] != frozen["archive_sha256"]:
        raise ValueError("Wrong historical evidence")
    comparison = record["meta_val_comparison"]
    second = comparison["rounds"][1]
    if second["round"] != 2 or not second["gate_passed"]:
        raise ValueError("Missing Round 2 evidence")
    jobs = [
        {
            k: r[k]
            for k in ("mode", "outcome", "cost", "replay_change", "parent_dev_metrics")
        }
        for r in data["v14_1"]["jobs"]
    ]
    require_k7()
    cards = anonymous_cards(experience_cards("Move the object.", K7 / "registry.json"))
    validate_input(
        "select_memory",
        dict(prompt="", skill_cards=cards, failure_memory=[], max_items=len(cards)),
    )
    summary = dict(
        v14_1=dict(jobs=jobs),
        v15={k: data["v15"][k] for k in ("jobs", "final_sr_gain", "failure_rationale")},
        v15_1=dict(
            u0_meta=comparison["u0_meta"],
            round_2=second["meta"],
            meta_promoted=record["meta_promoted"],
        ),
        skill_cards=cards,
        findings="Prompt-Bloat Interference was observed when verbose 1,200–2,000 character prompts hurt "
        "gpt-6.3-astra in historical comparisons. Structural revisions with all K7 "
        "cards preserved succeeded under U0, with two promotions and a Meta-Val mean of 87.5. "
        "Round 2 succeeded in conserving all nine K7 cards but lost Meta-Val. "
        "Use structural search to change parent choice, contrast and novelty while "
        "preserving K7 cards. Its performance benefit remains a hypothesis.",
    )

    # Fail closed if an upstream aggregate grows an unexpected text field.
    def inspect(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if not k.isidentifier() or k == "task_id":
                    raise ValueError("Unexpected evidence field")
                inspect(v)
        elif isinstance(value, list):
            for item in value:
                inspect(item)
        elif isinstance(value, str) and scrub(value) != value:
            raise ValueError("Unsafe historical evidence")

    for key in ("v14_1", "v15", "v15_1"):
        inspect(summary[key])
    return summary


def export_archive(directory):
    return digest(write_json(Path(directory) / ARCHIVE, archive_summary()).read_bytes())


def _entry(gen, scores):
    sha = digest(canonical([gen, scores]))
    return dict(
        gen=gen,
        sandbox_passed=bool(scores),
        dev_scores=dict(zip(map(str, DEV), scores)),
        dev_full=scores.count(100),
        dev_mean=sum(scores) / 3,
        dev_valid=len(scores),
        cpu_ms=1.0,
        ast_hash=sha,
        code_lines=200,
        norm_tokens_fingerprint=sha,
        external_checked=bool(scores) and (100 in scores or sum(scores) >= 150),
        reject_reason="" if scores else "Screening failed",
    )


def heuristic_replay_fixtures(archive):
    cards = json.loads(Path(archive).read_bytes())["skill_cards"]
    if len(cards) < 6:
        raise ValueError("Insufficient historical cards")
    strong = _entry(1, [100, 80, 40])
    cross = [_entry(1, [100, 0, 100]), _entry(2, [0, 100, 20])]
    cases = []

    def add(label, rows, similarity=0.55, changes=95):
        retry = bool(rows and rows[-1]["external_checked"])
        cases.append(
            dict(
                label=label,
                skill_cards=cards,
                archive=rows,
                external_retry=retry,
                candidate_stats=dict(
                    external_retry=retry,
                    exact_ast_duplicate=similarity == 1,
                    max_similarity=similarity if rows else 0.0,
                    min_diff_lines=changes,
                    nearest_gen=1 if rows else None,
                    code_lines=200,
                ),
            )
        )

    add("cards", [])
    add("broken", [strong, _entry(2, [])])
    add("regressed", [strong, _entry(2, [0, 10, 0])])
    add("complement", cross)
    add("duplicate", [strong], 1.0, 0)
    add("near", [strong], 0.99, 3)
    add("near_two", [strong], 0.99, 2)
    add("novel", [strong])
    return cases
