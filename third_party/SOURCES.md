# Vendored Third-Party Sources

All vendored libraries below are kept read-only / unmodified; integration is done via thin adapters in `franka_rsi/adapters/` and `third_party/pin_ik_py/`.

| Directory | Upstream Repository | Commit SHA | Purpose |
| :--- | :--- | :--- | :--- |
| `ultra-lavira-code` | `https://github.com/Darkness-hy/ultra-lavira-code` | `7dddace0d988cf2517fb1e8d87247ce9816cfc16` | Immutable LA→VA→RA, `SafetyLayer`, CBF tabletop guard, Franka FCI drivers, `Probe`/`Harness` |
| `pin_ik` | `https://github.com/thinkexist1989/pin_ik` | `92e2d56185a843d48ade921809fa1fa681a34cf7` | C++17 real-time Pinocchio + NLopt IK engine |
| `mujoco_menagerie` | `https://github.com/google-deepmind/mujoco_menagerie` (sparse: `franka_emika_panda/`) | `c78175e250ba36b0c131b8886bdce64eb77bb22a` | Canonical Franka Panda + Hand MJCF simulation model |
| `pin_ik_py` | Local `pybind11` binding | — | Thin Python extension exposing `pin_ik` (`solve`, `solve_all`, `fk`, `set_limits`) |
