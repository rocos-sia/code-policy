"""Load the local, read-only RUABench checkout. No installation or downloads."""

import os
import sys
from pathlib import Path

REV = "6a2f0845b0ec2532c1851e2f3bf6b33c5f51b0eb"
REFERENCE = Path(
    "/home/rocos/.gemini/antigravity/brain/3c5b752a-f6a1-45db-9eed-3dd95338fca1/scratch/ruabench_research/RUABench"
)


def load():
    root = Path(os.environ.get("RUABENCH_ROOT", REFERENCE)).resolve()
    if not (root / "policy/common/transport.py").is_file():
        raise FileNotFoundError(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if sys.version_info[:2] == (3, 10):
        # Local protocol tests only. Isaac uses the upstream Python 3.11 environment.
        import enum, typing, typing_extensions

        class StrEnum(str, enum.Enum):
            __str__ = str.__str__

        if not hasattr(enum, "StrEnum"):
            enum.StrEnum = StrEnum
        if not hasattr(typing, "NotRequired"):
            typing.NotRequired = typing_extensions.NotRequired
        dep = "/home/rocos/miniconda3/envs/langseg/lib/python3.10/site-packages"
        if dep not in sys.path:
            sys.path.append(dep)
    return root
