# Franka-GPT Embodied RSI Progress & `K7` (12-Skill) Ledger

> **Updated**: 2027-01-01  
> **Active Immutable Snapshot**: [`skill_library/v15_k7_snapshot/`](../skill_library/v15_k7_snapshot) (`SNAPSHOT_SHA256 = 42c3d84af08fa96ed05005c2659b4d22998828a78b16d8887c35c91bd1b7b804`, `12` atomic Franka Panda skills: `6` `K0` seeds + `6` autonomously acquired unseen official RUABench skills, `synthetic = false`, `TRACK-PACK-01` excluded)  
> **Official Simulation Backend**: NVIDIA RTX 5080 16 GB, Isaac Sim `5.1.0.0`, `RLinf/RUABench` (Real-Time 1×, zero simulator privilege)  
> **Pinned Model & Tier**: `gpt-6.3-astra`, `model_reasoning_effort = "high"`, standard service tier (NO `ultra`, NO `fast`)

---

## 1. End-to-End Autonomous RSI Trajectory (V14 → V15)

| Milestone | Git Tag / Commit | Frozen Engine `FREEZE_SHA256` | Official RT 1× Episodes | Developer Interventions | Core Scientific Result | Report |
|---|---|---|---:|---:|---|---|
| **V14** (L4 Single-Task Acquisition) | `archive/v14` (`03d5c37`) | `bf4f79fa...` | 23+ (sealed) | 0 | Autonomously acquired `BASKET-RECOVER-01` (`K0 → K1`); beat no-feedback control `Exp C` (`30.0` vs `0.0` on sealed `[2,3,4]`), `4/4` legacy pass | [V14 Report](RSI_V14_AUTONOMOUS_ACQUISITION_REPORT.md) |
| **V14.1** (Continuous Inheritance & Rollback) | `archive/v14.1` (`89c6f0e`) | `88c93b57...` | 144 | 0 | Unattended `K1 → K2 → K3 → [W-U01 rollback] → K4`: refined `BASKET-RECOVER-01` (`K2`: `2/3, 86.7`), acquired `BOOK-EXTRACT-01` (`K3`: `2/3, 66.7`) & `CUP-BOUNCE-01` (`K4`: `1/3, 80.0`); exposed PhysX replay variance on tight clearance | [V14.1 Report](RSI_V14_1_CONTINUOUS_ITERATION_REPORT.md) |
| **V15** (Open-Loop Meta-RSI `U0` vs `U1`) | `archive/v15` (`67eb078`) | `716f6d68...` | 293 | 0 | **`U0` scaled `K4 → K7` (`7/12 = 58.33%` unseen sealed SR, `100%` replay retention, `0` legacy regressions)**; open-loop `U1` yielded a **causally diagnosed negative meta-gain `R(B) = -58.33%`** (Blind-Val Freeze + Skill-Card Starvation + No Closed-Loop Meta-Val) | [V15 Report](RSI_V15_META_RSI_REPORT.md) |

**Total Frozen-Developer Live Official RUABench Episodes (V14–V15)**: **460+ Real-Time 1× episodes**, **0 developer interventions post-freeze**, **all 3 archive freeze hashes verified intact**.

---

## 2. Immutable `K7` Skill Library Inventory (12 Atomic Skills)

| # | Task ID | RUABench Axis | Skill ID | Origin / Version | Stage | Module SHA-256 | Unseen Sealed `[8,9,10]` | Distilled Physical Experience Card |
|---:|---|---|---|---|---|---|---:|---|
| 1 | `C-TR-01` | `target_selection` | `C-TR-01` | `k0_seed` | seed | `376528aa` | Legacy `100, 100` | Track belt velocity using image timestamps. Predict intercept at contact; use finger width to confirm grasp. |
| 2 | `W-U12` | `target_selection` | `W-U12` | `k0_seed` | seed | `9dce951c` | Legacy `100, 100` | Measure visual baseline before pressing. Accept stall only near press axis; reobserve after retracting. |
| 3 | `D-LEAK-02` | `reactive_control` | `D-LEAK-02` | `k0_seed` | seed | `b6ae778d` | K0 seed | Localize all stations before arm occlusion. Follow lever's pivot arc with short Cartesian steps. |
| 4 | `W-U17` | `precise_execution` | `W-U17` | `k0_seed` | seed | `7edae363` | K0 seed | Estimate yaw/length on top plane. Update moving goal through descent; keep release axis aligned. |
| 5 | `W-U07` | `motion_prediction` | `W-U07` | `k0_seed` | seed | `dd8bbb2e` | K0 seed | Pinch rigid rim away from insertion path. Compensate grasp-to-handle offset while tracking peg motion. |
| 6 | `BALL-REFLECT-01` | `motion_prediction` | `BALL-REFLECT-01` | `k0_seed` | seed | `b6a90004` | K0 seed | Back-project silhouettes at actual height; account for surface thickness and object radius. |
| 7 | `BASKET-RECOVER-01` | `motion_prediction` | `V14-698070d48b4186a2` | V14.1 `K2` (`refine` rev 2) | `experimental_candidate` | `6d2bfe42` | `2/3` (`86.7`, `K2`) | Keep moving with the ball while the fingers close to avoid kicking it away. |
| 8 | `BOOK-EXTRACT-01` | `precise_execution` | `V14-4816d88fd47f22f9` | V14.1 `K3` (`acquire`) | `experimental_candidate` | `0d776c30` | `2/3` (`66.7`, `K3`) | Guide a leaning book around its planted lower edge before removing its support. |
| 9 | `CUP-BOUNCE-01` | `motion_prediction` | `V14-f8be562465231146` | V14.1 `K4` (`acquire`) | `experimental_candidate` | `2985a795` | `1/3` (`80.0`, `K4`) | Offset the board from the impact line by its half-thickness plus the ball radius. |
| 10 | `CUP-SEARCH-01` | `target_selection` | `V14-ea71398291c4bacf` | V15 `K5` (`acquire`) | **`deployable`** | `9bd25d6d` | **`2/3` (`86.7`, `K7`)** | Aim for the ball's predicted position when the fingers make contact. |
| 11 | `COLD-RETRIEVE-01` | `reactive_control` | `V14-0aa7cb3bf1677710` | V15 `K6` (`acquire`) | **`deployable`** | `c062dc66` | **`3/3` (`100.0`, `K7`)** | Follow the hinge arc while grasping the handle to limit sideways slip. |
| 12 | `W-U08` | `motion_prediction` | `V14-7e4251980d54efae` | V15 `K7` (`acquire`) | **`deployable`** | `95c0a013` | **`2/3` (`66.7`, `K7`)** | Match the sheet velocity through both contact and liftoff to avoid shear. |

---

## 3. Clean Partition of Official Panda Atomic Tasks for V15.1

- **Already Mastered in `K7` (12 tasks)**: `C-TR-01`, `W-U12`, `D-LEAK-02`, `W-U17`, `W-U07`, `BALL-REFLECT-01`, `BASKET-RECOVER-01`, `BOOK-EXTRACT-01`, `CUP-BOUNCE-01`, `CUP-SEARCH-01`, `COLD-RETRIEVE-01`, `W-U08`.
- **Quarantined Composition Tasks (never in atomic skill library)**: `TRACK-PACK-01`, `C-ORDER-CARTON-LAPTOP`, `C-BOWL-SETS`, `C-EXTRACT-TITRATE`, `C-PICKLE-IRON-OXYGEN`, `C-STEAK-SERVICE`, `C-PROP-TOOL-SORT-01`.
- **Historical Rolled-Back Tasks → V15.1 Closed-Loop `Meta-Val` Pool (2 tasks, already public in V14.1/V15)**:
  - `W-U01` (`precise_execution`, rolled back in V14.1)
  - `LID-PROP-01` (`precise_execution`, rolled back in V15 by both `U0` and `U1`)
  *(Ideal for closed-loop empirical Meta-Validation of candidate `U1*` vs `U0` without spending any unseen benchmark task!)*
- **V15.1 Strictly Unseen Blind Paired Test Suite $B'$ (4 tasks across all 4 capability axes — NEVER read or run)**:
  1. `WIND-SHIELD-01` (`precise_execution`)
  2. `DRAWER-DISPATCH-01` (`target_selection`)
  3. `PANCAKE-FLIP-01` (`reactive_control`)
  4. `TRACK-CLEAR-01` (`motion_prediction`)
- **Additional Reserved Unseen Atomic Tasks (for V16+)**: `W-U02`, `W-U03`, `W-U14`, `W-U15`, `C-TR-02`, `W-CUP-RESCUE-01`, `WORD-ASSEMBLY-01`, `F-DEV-01`, `L-CARBONATE-01`, `L-DISTILL-01`, `L-TITRATE-01`, `L-EXTRACT-01`, `R-FOAM-01`, `R-PICKLE-01`, `R-ELECTRORECOVERY-01`, `CARTON-SHIP-01`, `R-IRON-OXYGEN-01`.
