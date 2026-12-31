"""The only interchange format between a developer and the frozen kernel."""

import inspect
import re
import unicodedata

from ..v14_autonomous_acquisition.registry import canonical
from .improver_u0 import Improver

METHODS = {
    name: tuple(inspect.signature(method).parameters)[1:]
    for name, method in vars(Improver).items()
    if not name.startswith("_")
}
IMPORTS = "math json re statistics collections itertools functools heapq bisect dataclasses typing numpy".split()
DEV = (0, 1, 5)
IMPROVER_API_DOC = (
    """# Frozen Improver API

Write standalone UTF-8 Python defining class Improver with exactly the following
public instance methods. Keep the parameter names and order in improver_u0.py.
Every call starts fresh, takes JSON values and returns finite JSON. Be deterministic.
No side effects, external state, filesystem, environment, networking, introspection,
private attributes, dynamic execution or unapproved imports. Use f-strings instead
of str.format. Import only public pure functions or these top-level modules
"""
    + ", ".join(IMPORTS)
    + """.
Use less than 2.5 seconds per replay call, 5 seconds absolute timeout, 64 KiB source,
32 KiB per response. No task identifiers, paths, credentials, simulator APIs,
held-out information or raw score reports in outputs (also avoid the standalone words
val, validation, sealed, holdout, task_id, score, scores as keys or text in outputs).
Never seek hidden inputs.

"""
    + "\n".join(f"- {name}(self, {', '.join(args)})" for name, args in METHODS.items())
    + """

* select_memory takes the instruction string, a list of anonymized skill cards,
  a list of previous lesson objects and an integer maximum. Return an ordered
  subset of these unchanged objects, no duplicates, up to max_items. Cards use
  experience_card, optional description, keywords and an opaque skill_id.
* diagnose_dev returns a meaningful structured nonempty object within 16384
  JSON bytes. Infer physical failure modes and actionable changes. mode is
  acquire or refine. probe_summary is a Dev row or null. parent_dev is a list
  of Dev rows or null. attempt_history is a list of {gen,dev_rows,brief,
  repeats,reject_reason} records. Rows may include seed, score, status, valid,
  complete, metrics, reason and trace_summary (sampled phase, tcp, state,
  action, state_sim_time_s). Missing data is possible. Use Dev evidence only.
* compose_brief returns up to 4000 characters of additional strategy for the
  policy writer. diagnosis and selected_memory are your validated outputs.
  gen is one-based. max_gens and remaining_episodes are integer limits.
* plan_dev_verification returns exactly {"repeat_seeds": [], "validate_now":
  true, "reject_reason": ""}. Change the values as needed. Use at most two
  distinct integer seeds from [0,1,5], charged to remaining_episodes. A lower
  repeat score, invalid repeat or nonempty reason (max 512 chars) disqualifies
  the trial. False defers to fallback ranking. Metrics are {full,mean,valid}.
* rank_for_validation returns a permutation of all string keys from the list of
  {key,gen,dev} trials, preferred first. dev contains the same metrics.
* distill_outcome gets outcome promoted, rolled_back or already_mastered, mode
  (possibly baseline), prompt, Dev history, selected policy source or null,
  and existing memory. Return the entire next memory, at most 24 nonempty
  lesson objects (1024 bytes each), text only, no numbers, seeds or scores.
  Use experience_card or lesson for reusable advice. Learn from failures too.
"""
)

# Match split names as independent words even inside identifiers.
FORBIDDEN = re.compile(
    r"(?<![a-z0-9])(?:[a-z][a-z0-9]*[-_])+(?:[a-z]?\d{2,})(?![a-z0-9])"
    r"|(?<![a-z])(?:val(?:idation)?|sealed|holdout|task_id)(?![a-z])"
    r"|ruabench|isaaclab|omni|pxr|secret|password|passwd|api[ _-]?key|bearer|credential"
    r"|(?:access[_ -]?|auth[_ -]?)?token(?![a-z])|sk-[\w-]{6,}|AKIA[A-Z0-9]{16}"
    r"|(?:^|[\s'\":=,(\[])(?:[a-z]:)?[/\\](?=\S)|(?:^|\s)~/"
    r"|(?:score|success_rate)\s*[:=]?\s*\d",
    re.I,
)


def unsafe(text):
    return FORBIDDEN.search(unicodedata.normalize("NFKC", text))


def scrub(value):
    """Redact whole untrusted fields, including nested metric labels."""
    if isinstance(value, str):
        return "[redacted]" if unsafe(value) else value
    if isinstance(value, list):
        return [scrub(x) for x in value]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items() if not unsafe(k)}
    return value


def _safe(value, *, memory=False, output=True, depth=0):
    if depth > 16:
        raise ValueError("Excessive nesting")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str) or output and k.lower() in {"score", "scores"}:
                raise ValueError("Invalid field")
            if k == "seed" and (type(v) is not int or v not in DEV):
                raise ValueError("Non-Dev seed")
            if k == "split" and v != "dev":
                raise ValueError("Non-Dev split")
            _safe(k, memory=memory, output=output, depth=depth + 1)
            _safe(v, memory=memory, output=output, depth=depth + 1)
    elif isinstance(value, list):
        for v in value:
            _safe(v, memory=memory, output=output, depth=depth + 1)
    elif isinstance(value, str):
        if unsafe(value) or memory and re.search(r"\d|seed|score", value, re.I):
            raise ValueError("Forbidden content")
    elif memory:
        raise ValueError("Forbidden numeric content")


def validate_input(method, args):
    if method not in METHODS or set(args) != set(METHODS[method]):
        raise ValueError("Invalid hook arguments")
    if len(canonical(args)) > 2**21:
        raise ValueError("Oversized input")
    for k, v in args.items():
        if k in {"gen", "max_gens", "max_items", "remaining_episodes"}:
            valid = type(v) is int and v >= 0
        elif k in {"diagnosis", "parent_dev_metrics", "probe_summary"}:
            valid = isinstance(v, dict) or (v is None and k == "probe_summary")
        elif k in {"mode", "prompt", "outcome", "final_code"}:
            valid = isinstance(v, str) or (v is None and k == "final_code")
        else:
            valid = (isinstance(v, list) and all(isinstance(r, dict) for r in v)) or (
                v is None and k == "parent_dev"
            )
        if not valid:
            raise ValueError("Invalid hook argument type")
    _safe(args, output=False)


def validate_output(method, result, args):
    size = len(canonical(result))
    if size > 32768:
        raise ValueError("Oversized output")
    _safe(result, memory=method == "distill_outcome")
    if method == "select_memory":
        cards = args["skill_cards"] + args["failure_memory"]
        ok = (
            isinstance(result, list)
            and len(result) <= args["max_items"]
            and all(
                isinstance(c, dict) and c in cards and c not in result[:i]
                for i, c in enumerate(result)
            )
        )
    elif method == "diagnose_dev":
        ok = isinstance(result, dict) and size <= 16384
    elif method == "compose_brief":
        ok = isinstance(result, str) and len(result) <= 4000
    elif method == "plan_dev_verification":
        seeds = result.get("repeat_seeds") if isinstance(result, dict) else None
        ok = (
            isinstance(seeds, list)
            and set(result) == {"repeat_seeds", "validate_now", "reject_reason"}
            and len(seeds) <= 2
            and all(type(s) is int and s in DEV for s in seeds)
            and len(seeds) == len(set(seeds))
            and type(result["validate_now"]) is bool
            and isinstance(result["reject_reason"], str)
            and len(result["reject_reason"]) <= 512
        )
    elif method == "rank_for_validation":
        ok = (
            isinstance(result, list)
            and all(isinstance(k, str) for k in result)
            and sorted(result) == sorted(t["key"] for t in args["trials"])
        )
    elif method == "distill_outcome":
        ok = (
            isinstance(result, list)
            and len(result) <= 24
            and all(
                isinstance(c, dict) and c and len(canonical(c)) <= 1024 for c in result
            )
        )
    else:
        ok = False
    if not ok:
        raise ValueError(f"Invalid {method} response")
    return result
