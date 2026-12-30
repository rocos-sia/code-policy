"""Runner-side registration only. The policy server never loads this module."""

from policy.common.transport import HttpPolicyClient
from policy.vla.base import make_http_vla_policy
from ruabench.runner.evaluation.policy_spec import PolicySpec

from .http_contract import CONTRACT, META

SPEC = PolicySpec(
    kind="vla",
    name="franka_rsi_v13_multitask",
    entries={"panda_gripper": __name__ + ":build"},
    endpoint_env="RSI_V13_ENDPOINT",
    default_endpoint="http://127.0.0.1:8783",
    protocol=META["protocol"],
    load_contract=lambda _: META,
    control_hz=20,
    chunk_size=1,
    reports_model_timing=True,
    auto_run_suite=True,
)


def build(env_index):
    if env_index != 0:
        raise ValueError("V13 requires a single Panda environment at index 0")
    return make_http_vla_policy(
        HttpPolicyClient(SPEC.resolve_endpoint(), timeout_s=10),
        CONTRACT,
        expected_metadata=META,
        max_chunk_actions=1,
    )
