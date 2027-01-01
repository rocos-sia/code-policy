"""Closed JSON schemas at both sides of the heuristic boundary."""

import inspect
import math
import re
import unicodedata

from ..v14_autonomous_acquisition.registry import canonical
from ..v15_meta_rsi.improver_api import IMPORTS
from ..v15_meta_rsi.improver_api import unsafe as prior_unsafe
from .heuristic_u0 import HeuristicPolicy

DEV = (0, 1, 5)
METHODS = {
    k: tuple(inspect.signature(fn).parameters)[1:]
    for k, fn in vars(HeuristicPolicy).items()
    if not k.startswith("_")
}
HEURISTIC_API_DOC = (
    """# HeuristicPolicy

Write standalone UTF-8 Python (64 KiB maximum) defining class HeuristicPolicy.
Each hook starts fresh with finite JSON inputs and returns deterministic JSON
(32 KiB maximum) within 2.5 seconds, absolute timeout 5 seconds. No filesystem,
environment, network, introspection, private attributes, dynamic execution,
randomness, str.format, task identifiers, simulator APIs, credentials, paths,
hidden splits, slash characters (/ or \\), or raw score/val/sealed words in outputs.
Only public pure functions from these modules are allowed
"""
    + ", ".join(IMPORTS)
    + "\n\n"
    + "\n".join(f"- {name}(self, {', '.join(args)})" for name, args in METHODS.items())
    + """

mode is acquire or refine. gen is one-based, max_gens is four. external_retry
is one Boolean flag that the preceding generation had an external check.
archive is chronological, initially empty. Each summary contains gen (int),
sandbox_passed (bool), dev_scores (object keyed by strings "0","1","5" or
empty on failure), dev_full (count), dev_mean (0..100), dev_valid (count),
cpu_ms, ast_hash, code_lines, norm_tokens_fingerprint, external_checked (bool)
and reject_reason (short string). Use only Dev evidence.

* select_memory returns an ordered subset of unchanged unique cards or lessons,
  at most max_items. Keep at least min(5, len(skill_cards)) original cards.
  Cards have experience_card and optional skill_id, description, keywords.
* select_parents returns exactly {primary_gen, complement_gen, contrast_gen,
  strategy_tag}. Choose a sandbox-passing primary generation, null if none.
  Optional partners are null or passing generations different from the primary.
  Both may point to the same partner. strategy_tag is a short label (1..64).
  Recover the strongest parent after a broken or regressed attempt. Select a
  partner when another candidate wins on a seed, for crossover or contrast.
* check_novelty returns exactly {accept: bool, reason: str up to 240 chars}.
  candidate_stats contains exact_ast_duplicate (bool), max_similarity (0..1),
  min_diff_lines (int), nearest_gen (int or null), code_lines (int) and
  external_retry. Reject exact and near duplicates on external retries with a
  concise nonempty reason. Accept genuinely different code. One retry is allowed.
* compose_micro_signal gets the selected parents. Return a single concise
  directive string of at most 300 characters or the empty string.
* rank_for_validation returns a permutation of the string keys of trials,
  preferred first. Each trial has key, gen and dev. dev and parent_dev_metrics
  are {full: int, mean: number, valid: int}.
* distill_memory returns the entire next list of at most 12 lessons, each
  {"lesson": text} or {"experience_card": text}, at most 512 JSON bytes.
  No numbers, seeds or scores. outcome is promoted, rolled_back or already_mastered.
  prompt is an anonymous instruction string. failure_memory and existing_memory
  are prior lesson lists.
"""
)

_EXTRA = re.compile(
    r"hold[ _-]?out|task[ _-]?id|(?:^|[^a-z])scores?(?:$|[^a-z])|"
    r"[/\\]|(?:^|[^a-z0-9])(?:[a-z][a-z0-9]*[-_])+[a-z]?\d{2,}(?![a-z0-9])|"
    r"private[ _-]?key|access[ _-]?key|authorization|BEGIN [A-Z ]+ KEY",
    re.I,
)


def unsafe(text):
    text = unicodedata.normalize("NFKC", text)
    return (
        prior_unsafe(text)
        or _EXTRA.search(text)
        or any(
            unicodedata.category(ch) in {"Cf", "Cs", "Cc"} and ch not in "\n\t"
            for ch in text
        )
    )


def scrub(text):
    return "[redacted]" if unsafe(text) else text


def _require(ok):
    if not ok:
        raise ValueError("Invalid heuristic schema")


def _text(s, limit=None):
    _require(type(s) is str and (limit is None or len(s) <= limit))
    if unsafe(s):
        raise ValueError("Forbidden heuristic content")


def _fields(d, fields):
    _require(type(d) is dict and set(d) == set(fields.split()))


def _int(n, lo=0, hi=2**31):
    _require(type(n) is int and lo <= n <= hi)


def _number(n, hi=100):
    _require(type(n) in (int, float) and 0 <= n <= hi and math.isfinite(n))


def _memory(items):
    _require(type(items) is list and len(items) <= 12)
    for item in items:
        _require(type(item) is dict and set(item) in ({"lesson"}, {"experience_card"}))
        text = next(iter(item.values()))
        _text(text)
        _require(
            text.strip()
            and len(canonical(item)) <= 512
            and not any(c.isnumeric() for c in text)
            and not re.search(r"seed|score", text, re.I)
        )


def _metrics(row):
    _fields(row, "full mean valid")
    _int(row["full"], 0, 3)
    _int(row["valid"], 0, 3)
    _number(row["mean"])


def validate_archive(archive, *, first=1):
    _require(type(archive) is list and len(archive) <= 4)
    for gen, row in enumerate(archive, first):
        _fields(
            row,
            "gen sandbox_passed dev_scores dev_full dev_mean dev_valid cpu_ms "
            "ast_hash code_lines norm_tokens_fingerprint external_checked reject_reason",
        )
        _int(row["gen"], 1, 4)
        _require(row["gen"] == gen)
        for key in ("sandbox_passed", "external_checked"):
            _require(type(row[key]) is bool)
        _metrics({k: row["dev_" + k] for k in ("full", "mean", "valid")})
        _number(row["cpu_ms"], 1e6)
        _int(row["code_lines"])
        _text(row["reject_reason"], 240)
        for key in ("ast_hash", "norm_tokens_fingerprint"):
            _require(type(row[key]) is str and re.fullmatch(r"[a-f0-9]{64}|", row[key]))
        scores = row["dev_scores"]
        _fields(scores, "0 1 5" if row["sandbox_passed"] else "")
        for n in scores.values():
            _number(n)


def _parents(result, archive, linear):
    _fields(result, "primary_gen complement_gen contrast_gen strategy_tag")
    _text(result["strategy_tag"], 64)
    _require(result["strategy_tag"].strip())
    valid = {r["gen"] for r in archive if r["sandbox_passed"]}
    primary = result["primary_gen"]
    if linear:
        _require(primary is None or type(primary) is int)
        _require(result == HeuristicPolicy().select_parents("", archive, False, 1, 4))
    else:
        _require(
            (type(primary) is int and primary in valid) if valid else primary is None
        )
    for key in ("complement_gen", "contrast_gen"):
        g = result[key]
        _require(g is None or type(g) is int and g in valid and g != primary)


def validate_input(method, args, *, linear=False):
    _require(
        method in METHODS and type(args) is dict and set(args) == set(METHODS[method])
    )
    if "external_retry" in args:
        _require(type(args["external_retry"]) is bool)
    if "mode" in args:
        _require(args["mode"] in ("acquire", "refine"))
        _int(args["max_gens"], 1, 4)
        _int(args["gen"], 1, args["max_gens"])
    if "archive" in args:
        validate_archive(args["archive"])
        if "gen" in args:
            _require(args["gen"] == len(args["archive"]) + 1)
    if "prompt" in args:
        _text(args["prompt"])
    if method == "select_memory":
        _int(args["max_items"])
        _memory(args["failure_memory"])
        _require(type(args["skill_cards"]) is list)
        for c in args["skill_cards"]:
            _require(
                type(c) is dict
                and "experience_card" in c
                and set(c) <= {"skill_id", "experience_card", "description", "keywords"}
            )
            for key, v in c.items():
                if key == "keywords":
                    _require(type(v) is list)
                    for word in v:
                        _text(word)
                else:
                    _text(v)
    elif method == "check_novelty":
        s = args["candidate_stats"]
        _fields(
            s,
            "exact_ast_duplicate max_similarity min_diff_lines nearest_gen code_lines external_retry",
        )
        _require(
            type(s["exact_ast_duplicate"]) is bool
            and s["external_retry"] is args["external_retry"]
        )
        _number(s["max_similarity"], 1)
        _int(s["min_diff_lines"])
        _int(s["code_lines"])
        if s["nearest_gen"] is not None:
            _int(s["nearest_gen"], 1, len(args["archive"]))
            _require(args["archive"][s["nearest_gen"] - 1]["sandbox_passed"])
    elif method == "compose_micro_signal":
        _parents(args["parent_selection"], args["archive"], linear)
    elif method == "rank_for_validation":
        _metrics(args["parent_dev_metrics"])
        _require(type(args["trials"]) is list)
        keys = set()
        for row in args["trials"]:
            _fields(row, "key gen dev")
            _int(row["gen"], 1, 4)
            _metrics(row["dev"])
            _text(row["key"], 64)
            _require(row["key"] and row["key"] not in keys)
            keys.add(row["key"])
    elif method == "distill_memory":
        _require(args["outcome"] in ("rolled_back", "promoted", "already_mastered"))
        _memory(args["existing_memory"])
    _require(len(canonical(args)) <= 2**21)


def validate_output(method, result, args, *, linear=False):
    if method == "select_memory":
        validate_input(method, args)
        pool = args["skill_cards"] + args["failure_memory"]
        _require(
            type(result) is list
            and len(result) <= args["max_items"]
            and all(r in pool and r not in result[:i] for i, r in enumerate(result))
        )
    elif method == "select_parents":
        _parents(result, args["archive"], linear)
    elif method == "check_novelty":
        _fields(result, "accept reason")
        _text(result["reason"], 240)
        _require(
            type(result["accept"]) is bool
            and (result["accept"] or result["reason"].strip())
        )
    elif method == "compose_micro_signal":
        _text(result, 300)
    elif method == "rank_for_validation":
        _require(
            type(result) is list
            and all(type(k) is str for k in result)
            and sorted(result) == sorted(t["key"] for t in args["trials"])
        )
    elif method == "distill_memory":
        _memory(result)
    else:
        raise ValueError("Unknown hook")
    _require(len(canonical(result)) <= 32768)
    return result
