# Franka RSI V12 — Official Isaac Sim 5.1.0 RUABench & Dual-Track RSI Report

> **Summary.** On official **NVIDIA Isaac Sim 5.1.0 + Isaac Lab 2.3.2 + RLinf/RUABench** (RTX 5080, Driver `580.196.11`, **zero simulator privilege**, pure 20 Hz RGB + 8-DoF proprioception HTTP policy), our programmatic cerebellum achieved **80.0 / 100 Mean Score and 80.0% Success Rate in Real-Time 1×** on `C-TR-01` (Pick Parcel, Dev seeds `0–4`), with **0% timing degradation** across `Low (80.0) → Medium (80.0) → Real-Time (80.0)` and **6.81 ms** mean CPU inference time. Three-generation Codex-driven RSI (`v0 → v1 → v2`, diagnosing *only* Dev failure traces without peeking at held-out seeds) increased **unseen held-out Real-Time SR monotonically from `20% → 40% → 60%`** (`seed 5–9`) and **All-10 Real-Time SR from `40% → 60% → 70%`** with **zero regressions**. Across an extra unseen `seed 42` in the 28-episode Official Pilot, `v2` scored **`100/100`** in `Low`, `Medium`, and `Real-Time` (45.0 s), bringing total unseen Real-Time `C-TR-01` success to **`4/6` (66.7%)** and all 11 Real-Time seeds to **`8/11` (72.7%)**.
>
> In parallel (Track B / Tier 3, archived at commit `e6e36c7`, see [RSI_V12_META_REPORT.md](RSI_V12_META_REPORT.md)), frozen-developer multi-generation Meta-RSI (`U0 → U1 → U2`) achieved **`R_strict = +20.67 pp` (95% CI `[+14.00, +27.67]`)** and **`R_steps = +2,152.66` (95% CI `[+1,513.56, +2,835.64]`)** across 120 unseen sealed MuJoCo configurations with **0/88** old-skill regressions.

---

## 1. Execution Environment & Zero-Privilege Boundary

| Component | Verified Value |
|---|---|
| Remote Eval Host | `sun@192.168.1.133` — Ubuntu 22.04.5 LTS, Kernel `6.8.0-163-generic`, Intel Core Ultra 9 285K, 62 GiB RAM |
| GPU & Driver | NVIDIA GeForce RTX 5080 (16,303 MiB), Driver `580.196.11` (`nvidia-580-open`), `render_gpu_effective = 0` |
| Simulator Stack | Official `RLinf/RUABench` (`6a2f0845`), `isaacsim==5.1.0.0`, `IsaacLab v2.3.2`, all 9,591 official USD assets |
| Policy Transport | Official `policy.common.transport` HTTP endpoint (`ruabench.policy.v1`, `panda_gripper`, `20 Hz`, `execute_steps=1`) |
| Allowed Observations | `main_rgb` (480×640 uint8), `wrist_rgb` (480×640 uint8), `state` (8D joint + gripper width), `prompt`, timestamps |
| Zero-Privilege Audit | `franka_rsi/rsi/v12_ruabench_live/` has **0** imports of `ruabench.task`, `isaaclab`, `omni`, `pxr`, or USD/ground-truth state |
| Raw Evidence Bundle | [official_5080_results.json](../logs/rsi-v12/ruabench_5080/official_5080_results.json) (73 official episodes, 176 rendered `review.mp4` videos on 5080) |

---

## 2. Track A1: Three-Generation Real-Isaac-Sim RSI (`v0 → v1 → v2`, Real-Time 1×)

Protocol: Dev seeds `0–4` were used for failure capture and diagnosis; held-out seeds `5–9` were **strictly sealed from Codex** during both `v0 → v1` and `v1 → v2` evolution. Every episode ran with official `--difficulty realtime --steps 24000` (120 s max sim horizon, early exit on delivery + 0.30 s dwell) on fresh ephemeral localhost HTTP ports.

### 2.1 Evolution Summary (Diagnosed Strictly from Dev Failures)
- **`v0` (Initial Zero-Privilege Cerebellum)**: Right-handed 3D BEV homography, dark-ink-on-white-halo digit OCR (`1–6`), per-parcel online velocity regression (`vy_est ≈ 0.0219 m/s`), mandatory wrist close-up `HOVER_CHECK`, pick-and-flip `INSPECT_READ` for bottom-labeled (`back`) parcels, collision-safe belt return, and 45°-diagonal basket delivery (tripling cavity clearance for 18 cm mailing tubes).
- **`v1` (Codex Gen-1 RSI from Dev `seed 3` & `seed 4`)**: Discovered shadowed held-parcel stickers measured ~`135/255` against `v0`'s `180` brightness threshold (causing `seed 3` to return target `2` back to belt). Introduced adaptive local exposure + perspective-normalized OCR, exposure-time tracking, continuous measurement down to final descent, secondary inspect pose, and pose-verified basket release (`6.80 ms` CPU mean). See [v0_snapshot.json](../franka_rsi/rsi/v12_ruabench_live/v0_snapshot.json) & [REPLAY.md](../franka_rsi/rsi/v12_ruabench_live/REPLAY.md).
- **`v2` (Codex Gen-2 RSI from Dev `seed 4` only)**: Diagnosed touching/merged tube pairs (59 mm center spacing) blocking both wrist OCR and parallel-jaw clearance. Added row-wise valley splitting, wrist pair-ownership disambiguation (`3` read at `0.882`), guarded open-finger separation maneuver (`SEPARATE_ALIGN → SEPARATE_LOWER → SEPARATE_SWEEP → SEPARATE_RETREAT`), 4-pose cylindrical tube inspection (`primary`, `high`, `q5 ± 0.80 rad`), extended late-arrival intercept (`y ≤ +0.36 m`), and 5 s predicted-path return-slot reservation (`6.805 ms` CPU mean, 58/58 unit tests). See [v1_snapshot.json](../franka_rsi/rsi/v12_ruabench_live/v1_snapshot.json).

### 2.2 Paired Real-Time 1× Scoreboard (`C-TR-01`, Official Isaac Sim 5.1.0)

| Split | Seed | Target # | `v0` Score | `v1` Score | `v2` Score | `v2` Wall Time | `v0 → v2` Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev | 0 | 5 | 100 | 100 | **100** | 83.3 s | 0 |
| Dev | 1 | 1 | 100 | 100 | **100** | 43.1 s | 0 |
| Dev | 2 | 4 | 100 | 100 | **100** | 34.3 s | 0 |
| Dev | 3 | 2 | 50 | **100** | **100** | 90.4 s | **+50** |
| Dev | 4 | 3 | 0 | 0 | 0 | 145.0 s | 0 |
| **Dev Mean (`0–4`)** | — | — | **70.0 (60%)** | **80.0 (80%)** | **80.0 (80%)** | — | **+10.0 (+20 pp)** |
| Held-Out | 5 | 4 | 0 | **100** | **100** | 74.1 s | **+100** |
| Held-Out | 6 | 2 | 100 | 100 | **100** | 102.4 s | 0 |
| Held-Out | 7 | 4 | 0 | 0 | 0 | 142.5 s | 0 |
| Held-Out | 8 | 2 | 0 | 0 | 0 | 145.4 s | 0 |
| Held-Out | 9 | 6 | 0 | 0 | **100** | 55.3 s | **+100** |
| **Held-Out Mean (`5–9`)** | — | — | **20.0 (20%)** | **40.0 (40%)** | **60.0 (60%)** | — | **+40.0 (+40 pp)** |
| **All-10 Mean (`0–9`)** | — | — | **45.0 (40%)** | **60.0 (60%)** | **70.0 (70%)** | — | **+25.0 (+30 pp)** |
| Extra Unseen Pilot | 42 | — | — | — | **100** | 45.0 s | — |
| **All-11 Real-Time (`0–9, 42`)** | — | — | — | — | **72.7 (72.7%, 8/11)** | — | — |

Key observations:
- **Zero regressions** across all 10 paired seeds from `v0 → v1` and `v1 → v2`.
- **Unseen held-out Real-Time SR tripled** (`20% → 40% → 60%`, and `66.7%` including `seed 42`).
- On `seed 4`, `v2` successfully recognized the trailing touching tube `3` (`0.915` confidence) and executed `SEPARATE_ALIGN → SEPARATE_LOWER`, but aborted to `SEPARATE_RETREAT` on slight finger contact (`grip_w = 0.0787`) before completing `SEPARATE_SWEEP` — recorded honestly as an open physical-contact refinement item.

---

## 3. Track A2: Official Four-Mode Timing Curve (`C-TR-01`, `v2`, 20 Episodes)

| Timing Mode | Sim Pacing | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean Score | Success Rate | Mean Wall Time (Successes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Offline`** | Paused | 100 | 100 | 100 | 0 | 0 | **60.0** | **60.0% (`3/5`)** | 63.0 s |
| **`Low` (Slow)** | `0.125×` | 100 | 100 | 100 | 100 | 0 | **80.0** | **80.0% (`4/5`)** | 319.5 s |
| **`Medium`** | `0.25×` | 100 | 100 | 100 | 100 | 0 | **80.0** | **80.0% (`4/5`)** | 172.5 s |
| **`Real-Time`** | `1.0×` | 100 | 100 | 100 | 100 | 0 | **80.0** | **80.0% (`4/5`)** | 62.8 s |

- **Zero real-time timing collapse** across `Low → Medium → Real-Time` (`80.0 → 80.0 → 80.0`), validating the 20 Hz programmatic cerebellum design (`6.81 ms` CPU inference vs `50 ms` frame budget).
- **Honest Anomaly Note (`Offline` on `seed 3` & `seed 42`)**: Both `seed 3` and `seed 42` scored `100/100` in `Low`, `Medium`, and `Real-Time`, yet timed out (`0/100`) in `Offline`. Under `Offline` paused-step scheduling, `image_sim_time_s` / frame-age transitions behave slightly differently from paced clock modes and merit targeted inspection in V13.

---

## 4. Track A3: Official 28-Episode Pilot Baseline (7 Panda Tasks × 4 Modes, `seed 42`)

All 28 official episodes completed cleanly on RTX 5080 with **`0` crashes, `0` rejected HTTP replies, and `0` joint-limit violations** (`C-TR-01` ran full 24,000 steps; the other 6 unseen tasks ran 2,000-step protocol/observation baseline probes since only the `C-TR-01` skill is currently implemented in the skill library).

| Task ID | Family | `Offline` | `Low` | `Medium` | `Real-Time` | Rejected / OOL | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **`C-TR-01`** | Target selection (Pick Parcel) | 0 | **100** | **100** | **100** | `0 / 0` | Unseen `seed 42`: solved in 45.0 s (`Real-Time`) |
| `W-U07` | Motion prediction (Hang Mug) | 0 | 0 | 0 | 0 | `0 / 0` | Skill not yet acquired (safe hold baseline) |
| `W-U17` | Precise execution (Rod & Groove) | 0 | 0 | 0 | 0 | `0 / 0` | Skill not yet acquired (safe hold baseline) |
| `D-LEAK-02` | Reactive control (Stop Leak) | 0 | 0 | 0 | 0 | `0 / 0` | Skill not yet acquired (safe hold baseline) |
| `TRACK-PACK-01` | Long-horizon (Clear & Pack) | 0 | 0 | 0 | 0 | `0 / 0` | Skill not yet acquired (safe hold baseline) |
| `W-U12` | Target selection (Probe Buttons) | 0 | 0 | 0 | 0 | `0 / 0` | Skill not yet acquired (safe hold baseline) |
| `BALL-REFLECT-01` | Motion prediction (Bank Ball) | 0 | 0 | 0 | 0 | `0 / 0` | Skill not yet acquired (safe hold baseline) |

> **Disclosure & Comparability**: This report evaluates a `C-TR-01`-focused skill (`v2`) plus a 28-episode Pilot protocol/baseline run, **not** a full 42-task / 2,520-episode official RUABench leaderboard submission. The 6 non-`C-TR-01` tasks serve as the verified starting baseline and visual/protocol foundation for multi-task skill acquisition in V13.

---

## 5. Verification & Reproducibility

- **Local Unit & Regression Tests**: Full suite (`tests/`, including 58 `test_v12_ruabench_live.py` + 23 `test_v12_meta_rsi.py`) verified green; `ruff check --select E9,F` zero warnings.
- **Remote Video Artifacts on `192.168.1.133`**: 176 rendered `review.mp4` (plus `wrist.mp4`) files stored under `~/rua5080/v12_ctr01_v2_all10_rt/`, `~/rua5080/v12_ctr01_v2_4modes/`, and `~/rua5080/v12_pilot28_v2/`.
