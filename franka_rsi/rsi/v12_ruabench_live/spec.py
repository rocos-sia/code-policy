"""Official RUABench PolicySpec entry for V12 zero-privilege live controller."""

from policy.common.embodiment import EmbodimentContract
from policy.common.transport import HttpPolicyClient
from policy.vla.base import make_http_vla_policy
from ruabench.runner.evaluation.policy_spec import PolicySpec

CONTRACT = EmbodimentContract.from_dict(
    dict(
        embodiment="panda_gripper",
        execute_steps=1,
        control_hz=20,
        clip_gripper_width=True,
    )
)
META = CONTRACT.metadata()
SPEC = PolicySpec(
    kind="vla",
    name="franka_rsi_v12_live",
    entries={"panda_gripper": __name__ + ":build"},
    endpoint_env="RSI_V12_ENDPOINT",
    default_endpoint="http://127.0.0.1:8782",
    protocol=META["protocol"],
    load_contract=lambda _: META,
    chunk_size=1,
    reports_model_timing=True,
    auto_run_suite=True,
)


def build(env_index):
    if env_index != 0:
        raise ValueError("V12 live policy requires single environment index 0")
    return make_http_vla_policy(
        HttpPolicyClient(SPEC.resolve_endpoint(), timeout_s=10),
        CONTRACT,
        expected_metadata=META,
    )
