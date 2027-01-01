"""The only addition to the V15 interchange format is a required Boolean."""

import inspect
import re

from ..v15_meta_rsi import improver_api as prior
from .improver_u0 import Improver

IMPORTS = prior.IMPORTS
DEV = prior.DEV
METHODS = {
    name: tuple(inspect.signature(getattr(Improver, name)).parameters)[1:]
    for name in prior.METHODS
}
RETRY = {"diagnose_dev", "compose_brief"}
IMPROVER_API_DOC = prior.IMPROVER_API_DOC
for name in RETRY:
    IMPROVER_API_DOC = IMPROVER_API_DOC.replace(
        f"{name}(self, {', '.join(prior.METHODS[name])})",
        f"{name}(self, {', '.join(METHODS[name])})",
    )
IMPROVER_API_DOC += """
external_retry is strictly bool. True means the immediately preceding trial
cleared Dev and repeats and reached the external check without early stop.
It is false on the first generation. Even with perfect Dev, compose_brief
must respond to this bit with the same diagnosis and selected_memory.
Keep at least three original skill cards when three or more are available.
Forbidden output tokens include val, validation, sealed, holdout, task_id,
score, scores, ruabench, isaaclab, omni, pxr, secret, password, passwd,
api_key, bearer, credential and token. No task IDs, paths or key material.
"""
_EXTRA = re.compile(r"(?<![a-z])scores?(?![a-z])|(?:^|\s)\.{1,2}[/\\]", re.I)


def validate_input(method, args):
    if method in RETRY:
        args = args.copy()
        if type(args.pop("external_retry", None)) is not bool:
            raise ValueError("external_retry must be Boolean")
    prior.validate_input(method, args)


def validate_output(method, result, args):
    def check(value):
        if isinstance(value, str) and _EXTRA.search(value):
            raise ValueError("Forbidden output token")
        if isinstance(value, dict):
            for k, v in value.items():
                check(k)
                check(v)
        elif isinstance(value, list):
            for v in value:
                check(v)

    prior.validate_output(method, result, args)
    check(result)
    return result
