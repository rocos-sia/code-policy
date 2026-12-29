"""Entry for python -m ruabench eval --spec franka_rsi.rsi.v11_ruabench.spec."""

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
    name="franka_rsi_v11",
    entries={"panda_gripper": __name__ + ":build"},
    endpoint_env="RSI_V11_ENDPOINT",
    default_endpoint="http://127.0.0.1:8780",
    protocol=META["protocol"],
    load_contract=lambda _: META,
    chunk_size=1,
    reports_model_timing=True,
    auto_run_suite=True,
)


def build(env_index):
    if env_index != 0:
        raise ValueError("V11 suite requires one environment")
    return make_http_vla_policy(
        HttpPolicyClient(SPEC.resolve_endpoint(), timeout_s=10),
        CONTRACT,
        expected_metadata=META,
    )
