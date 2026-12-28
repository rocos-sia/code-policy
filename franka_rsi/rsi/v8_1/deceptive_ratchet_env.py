"""Held-out double ratchet. Oppositely canted pawls with progressive springs."""

from ..v8.ratchet_peg_env import build as pawls


def build(xml, case):
    pawls(xml, case)
    # Additional progressive stiffness from a compliant travel stop
    # engaging under load via a passive joint limit.
    world = xml.find("worldbody")
    for name, travel in (("early", 0.00235), ("pin", 0.00255)):
        spring = world.find(f"body[@name='{name}']/joint")
        spring.attrib.update(
            limited="true",
            range=f"-.012 {travel}",
            solreflimit=".036 1",
            solimplimit=".15 .32 .002",
        )
