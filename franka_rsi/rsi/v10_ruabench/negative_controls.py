"""Tamper tests in memory. Never edit original observations."""

from pathlib import Path
from copy import deepcopy

if __package__:
    from .recount import load, checked, LABEL
else:
    from recount import load, checked, LABEL


def test(root):
    rows = load(root)
    checked(rows, root, False)
    for patch in [
        dict(backend="isaac"),
        dict(Score=101),
        dict(AT_Score=-1),
        dict(peak_n=99),
        dict(think_steps=5),
        dict(seed=-1),
        dict(events=[[0, 0], [0, 100]]),
    ]:
        modified = deepcopy(rows[0])
        modified.update(patch)
        try:
            checked([modified, *rows[1:]], root, False)
        except ValueError:
            continue
        raise AssertionError(patch)
    for group in [rows[:-1], rows + [rows[0]]]:
        try:
            checked(group, root, False)
        except ValueError:
            continue
        raise AssertionError("coverage")
    print(LABEL, "9 negative controls rejected")


if __name__ == "__main__":
    test(Path(__file__).resolve().parent)
