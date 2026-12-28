"""Held-out assembly. Build only in the independent control or locked batch."""

from ..v8_1 import deceptive_barrier_env as rail, world


def vault(seed, perturbation):
    c = world.scene(dict(config=seed, task="C", delay=1), 0)
    # Keep the two eccentric throats and the terminal spring/tendon detent.
    # The new compositional case adds two physical cross-bolts below the shoe.
    c.update(
        noise=0.0001, friction=c["friction"] * (1.05 if perturbation == "drift" else 1)
    )
    return c


def build(xml, c):
    rail.build(xml, c)
    b = xml.find("worldbody/body[@name='latch']")
    b.set("name", "target")
    b.find("joint").attrib.update(
        stiffness="1.15", solreffriction=".010 1", solimpfriction=".98 .995 .0005"
    )
    return b


def resistance(c, m, d, compression):
    compression += 0.12 * (d.qpos[10] - compression)
    d.qfrc_applied[9], pressure = rail.resistance(c, d.qpos[9], d.qvel[9], compression)
    m.dof_frictionloss[9] += 0.085 * (pressure - m.dof_frictionloss[9])
    return compression
