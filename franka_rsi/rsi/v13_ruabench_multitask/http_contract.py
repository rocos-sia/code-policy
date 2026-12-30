"""Public HTTP metadata shared by the client and the policy server."""

from policy.common.embodiment import EmbodimentContract

CONTRACT = EmbodimentContract.from_dict(
    dict(
        embodiment="panda_gripper",
        execute_steps=1,
        control_hz=20,
        clip_gripper_width=True,
    )
)
META = CONTRACT.metadata()
