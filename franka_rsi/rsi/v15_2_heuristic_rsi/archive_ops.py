"""Deterministic comparisons. Source stays in the kernel, outside hook inputs."""

import ast
import tokenize
from difflib import SequenceMatcher, unified_diff
from io import StringIO

from ..v14_autonomous_acquisition.registry import canonical, digest
from .heuristic_api import DEV, unsafe


def ast_signature(source):
    """Hash syntax without locations. Group non-comment tokens by source line."""
    tree = ast.parse(source)
    lines = {}
    for token in tokenize.generate_tokens(StringIO(source).readline):
        if token.type != tokenize.COMMENT and token.string.strip():
            lines.setdefault(token.start[0], []).append(token.string)
    return digest(ast.dump(tree).encode()), [" ".join(row) for row in lines.values()]


def compute_novelty_stats(source, evaluated_archive, external_retry):
    sha, lines = ast_signature(source)
    best, minimum, nearest, exact = -1, None, None, False
    for entry in sorted(evaluated_archive, key=lambda e: e["gen"]):
        if not entry.get("sandbox_passed", True):
            continue
        other, prior = ast_signature(entry["source"])
        if sha == other and prior == lines:
            best, nearest, minimum, exact = 1.0, entry["gen"], 0, True
            break
        match = SequenceMatcher(None, prior, lines, autojunk=False)
        ratio = match.ratio()
        changes = sum(
            b - a + d - c for op, a, b, c, d in match.get_opcodes() if op != "equal"
        )
        if ratio > best:
            best, nearest = ratio, entry["gen"]
        minimum = changes if minimum is None else min(changes, minimum)
        exact |= sha == other
    return dict(
        exact_ast_duplicate=exact,
        max_similarity=max(0.0, best),
        min_diff_lines=len(lines) if minimum is None else minimum,
        nearest_gen=nearest,
        code_lines=len(lines),
        external_retry=external_retry,
    )


def build_contrast_diff(primary_entry, contrast_entry):
    """Positive deltas mean the contrast improves on the primary."""

    def score(row, seed):
        scores = row["dev_scores"]
        return scores[str(seed)] if str(seed) in scores else scores[seed]

    result = dict(
        primary_gen=primary_entry["gen"],
        contrast_gen=contrast_entry["gen"],
        dev_delta={
            str(s): score(contrast_entry, s) - score(primary_entry, s) for s in DEV
        },
        diff="",
    )
    lines = unified_diff(
        primary_entry["source"].splitlines(),
        contrast_entry["source"].splitlines(),
        fromfile="primary",
        tofile="contrast",
        n=2,
        lineterm="",
    )
    for i, line in enumerate(lines):
        if i == 60:
            break
        if unsafe(line):
            line = line[:1] + "[redacted]"
        new = result["diff"] + line[:512] + "\n"
        if len(canonical(dict(result, diff=new))) + 1 > 4096:
            break
        result["diff"] = new
    return result
