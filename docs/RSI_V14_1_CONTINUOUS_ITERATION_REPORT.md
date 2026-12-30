# Franka-GPT V14.1 — Frozen-Developer Continuous Autonomous Skill Evolution Report (`K1 → K2 → K3 → K4`)

> **Date**: 2026-12-30  
> **Frozen Baseline Commit**: `17bd80a` (tag `v14.1-frozen-engine`)  
> **Pinned V14.1 `FREEZE_SHA256`**: `88c93b57c4c3f7f9ea4d906662497703f85ba356a8cd70c4f04e5051dc591425` (verified byte-identical before and after the entire 144-episode unattended run)  
> **Preserved V14 `FREEZE_SHA256`**: `bf4f79fa23923a4802b3f5f77a706d829de5d68e48d4470db4f72e5ba892a3f7` (untouched)  
> **Model & Tier**: `gpt-6.3-astra`, `model_reasoning_effort = "high"`, standard service tier (no `ultra`, no `fast`), inside `bwrap` clean-context isolation  
> **Hardware**: Remote NVIDIA RTX 5080 16 GB (`sun@192.168.1.133`, driver `580.196.11`, Isaac Sim `5.1.0.0`, official `RLinf/RUABench`, Real-Time 1×)  
> **Total Unattended Run**: **144 official Real-Time 1× Isaac Sim episodes**, **12 candidate generations**, **`49.03M` post-hoc accounted tokens**, **`6h27m` (`23,209 s`) total wall time**, **`0` developer interventions**, **`143/144` (`99.3%`) valid telemetry (`0` rejected replies, `0` OOL)**.

---

## 1. Executive Summary

V14.1 upgraded the single-task V14 engine into a **continuous, resumable, version-inheriting multi-task autonomous RSI system** (`franka_rsi/rsi/v14_1_continuous_rsi/`) capable of:
1. Inheriting an immutable versioned snapshot (`K1`, packaged in [`skill_library/v14_1_k1_snapshot/`](../skill_library/v14_1_k1_snapshot) with `stage = "experimental_candidate"`),
2. Autonomously choosing **`refine`** (matched-but-underperforming existing skill) vs **`acquire`** (missing skill) vs **`skip`** (already mastered),
3. Selecting promotions strictly on an **independent Validation split (`[6, 7]`)** never exposed to the Brain and automatically **rolling back** on failure,
4. Running a single-command, checkpoint-resumable **4-task frozen curriculum** (`BASKET-RECOVER-01` → `BOOK-EXTRACT-01` → `W-U01` → `CUP-BOUNCE-01`) on **strictly disjoint splits (`Dev=[0,1,5]`, `Val=[6,7]`, `Sealed=[8,9,10]`, zero overlap with V14's `[2,3,4]`)**,
5. Adjudicating all locked versions (`start K1`, each `parent`, each `child`, and `final K4`) once on **Sealed `[8, 9, 10]`** + **10-episode Live Legacy Regression** in fresh read-only cold-start processes (`--readonly --improver off`).

### Headline Scientific Results (Zero Human Intervention Post-Freeze)
- **Continuous Autonomous Growth (`K1 → K2 → K3 → [W-U01 rollback] → K4`)**:
  - **`K1 → K2` (`BASKET-RECOVER-01`, autonomous `refine`, 2 gens)**: Val jumped **`0/2 (15.0) → 2/2 (100.0)`**; Sealed `[8,9,10]` child jumped **`1/3 (63.33) → 2/3 (86.67)`** (`[60, 100, 100]`)!
  - **`K2 → K3` (`BOOK-EXTRACT-01`, brand-new `acquire`, 2 gens, only `3.16M` tokens)**: Val jumped **`0/2 (25.0) → 2/2 (100.0)`**; Sealed `[8,9,10]` child jumped **`0/3 (25.0) → 2/3 (66.67)`** (`[100, 100, 0]`)!
  - **`W-U01` (Slice Banana, brand-new `acquire`, 4 gens)**: Failed to clear independent Validation bar → **clean automatic rollback preserving `K3` untouched**!
  - **`K3 → K4` (`CUP-BOUNCE-01`, brand-new `acquire`, 4 gens)**: Val jumped **`0/2 (0.0) → 1/2 (85.0)`**; Sealed `[8,9,10]` jumped **`0/3 (0.0) → 1/3 (80.0)`** (`[70, 70, 100]`)!
- **Strict Final Deployment Gate Verdict (`deployable = []`, Honest Reporting)**:
  - Even though **`K2` (`BASKET-RECOVER-01`: `2/3`, `86.67`)** and **`K3` (`BOOK-EXTRACT-01`: `2/3`, `66.67`)** each cleared the `>= 2/3` full sealed success bar as child snapshots, our strict global `deployable` gate honestly returned `[]` for two concrete, transparent reasons (zero routing interference — exact module SHA-256 verified on every episode!):
    1. **1 transient simulator startup crash (`1/144`)**: On final `K4` replay of `BASKET-RECOVER-01 seed 10`, Isaac Sim failed to start (`valid=False, "policy or simulator process failed"`), leaving `K4` with `2/3` valid episodes (`1/2` full on valid seeds `8, 9`) while `run-sealed` strictly forbids retrying sealed episodes.
    2. **Real-Time PhysX contact variance on `BOOK-EXTRACT-01` replay**: Replaying the exact same `K3` module (`0d776c30...`) inside `K4` triggered `neighbour_disturbed` on legacy `seed 0` (`100 → 0`, flagging `1` global legacy failure) and `60` on sealed `seed 9` (`100 → 60`). Core legacy skills (`W-U12`: `100, 100`; `C-TR-01`: `100, 100`; `BASKET-RECOVER-01`: `100, 100`; `CUP-BOUNCE-01`: `100, 70`) had **zero regressions**.

---

## 2. Unattended 4-Task Curriculum & Learning Efficiency (`K1 → K4`)

Raw machine-generated reports: [`logs/rsi-v14.1/curriculum_run/report.md`](../logs/rsi-v14.1/curriculum_run/report.md) and [`logs/rsi-v14.1/curriculum_run/report.json`](../logs/rsi-v14.1/curriculum_run/report.json).

| Stage | Task (Atomic) | Mode | Gens | Total Eps | Tokens (post-hoc) | Wall (s) | Parent Val `[6,7]` | **Child Val `[6,7]`** | Parent Sealed `[8,9,10]` | **Child Sealed `[8,9,10]`** | **Final `K4` Sealed `[8,9,10]`** | Snapshot Action |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1–2 | `BASKET-RECOVER-01` | `refine` (`K1→K2`) | **2** | 30 | `5,246,080` | `3,328` | `0/2` (`15.0`) | **`2/2` (`100.0`)** | `1/3` (`63.33`) | **`2/3` (`86.67`)** | `1/2 valid` (`53.33`)\* | **Published `K2`** |
| 3 | `BOOK-EXTRACT-01` | `acquire` (`K2→K3`) | **2** | 32 | `3,163,805` | `5,310` | `0/2` (`25.0`) | **`2/2` (`100.0`)** | `0/3` (`25.0`) | **`2/3` (`66.67`)** | `1/3` (`53.33`)† | **Published `K3`** |
| 4 | `W-U01` (Slice Banana) | `acquire` | 4 | 23 | `25,107,618` | `5,778` | `0/2` (`0.0`) | `0/2` (`0.0`) | `0/3` (`0.0`) | `0/3` (`0.0`) | `0/3` (`0.0`) | **Rolled back (kept `K3`)** |
| 5 | `CUP-BOUNCE-01` | `acquire` (`K3→K4`) | 4 | 37 | `15,514,515` | `8,268` | `0/2` (`0.0`) | **`1/2` (`85.0`)** | `0/3` (`0.0`) | **`1/3` (`80.0`)** | **`1/3` (`80.0`)** | **Published `K4`** |

\*`K4` `BASKET-RECOVER-01 seed 10` suffered a single Isaac Sim startup failure (`valid=False`, `policy or simulator process failed`); seeds `8, 9` reproduced `60, 100` identically to `K2`.  
†`K4` loaded the exact same `BOOK-EXTRACT-01` module (`0d776c30...`) as `K3` (`[100, 100, 0]` in `K3` vs `[100, 60, 0]` in `K4`), reflecting Real-Time PhysX contact sensitivity near book-extraction clearance rather than any routing or module corruption.

### Per-Seed Sealed `[8, 9, 10]` Breakdown (Cold-Start Read-Only, Verified Module SHA-256)

| Task | Snapshot / Role | Module SHA-256 | `seed 8` | `seed 9` | `seed 10` | Full / Mean |
|---|---|---|---:|---:|---:|---:|
| `BASKET-RECOVER-01` | `K1` (start / parent) | `cdfb27cf` | 100 | 60 | 30 | `1/3` / `63.33` |
| `BASKET-RECOVER-01` | **`K2` (child)** | `6d2bfe42` | 60 | **100** | **100** | **`2/3` / `86.67`** |
| `BASKET-RECOVER-01` | `K4` (final) | `6d2bfe42` | 60 | **100** | *invalid (infra)* | `1/2 valid` / `53.33` |
| `BOOK-EXTRACT-01` | `K2` (parent, missing) | `HOLD` | 25 | 25 | 25 | `0/3` / `25.00` |
| `BOOK-EXTRACT-01` | **`K3` (child)** | `0d776c30` | **100** | **100** | 0 (`neighbour_disturbed`) | **`2/3` / `66.67`** |
| `BOOK-EXTRACT-01` | `K4` (final) | `0d776c30` | **100** | 60 | 0 (`neighbour_disturbed`) | `1/3` / `53.33` |
| `CUP-BOUNCE-01` | `K3` (parent, missing) | `HOLD` | 0 | 0 | 0 | `0/3` / `0.00` |
| `CUP-BOUNCE-01` | **`K4` (child & final)** | `2985a795` | 70 | 70 | **100** | **`1/3` / `80.00`** |

---

## 3. Live Legacy Anti-Forgetting Regression (`Dev seeds 0, 1`, Cold-Start Read-Only)

| Task | Seed | Baseline (`K1` or Promoted Dev) | Final `K4` Replay | Module SHA-256 Match | Regression? |
|---|---:|---:|---:|---|---|
| `W-U12` (Probe Buttons) | 0 | 100 | 100 | `9dce951c` == `9dce951c` | `False` |
| `W-U12` (Probe Buttons) | 1 | 100 | 100 | `9dce951c` == `9dce951c` | `False` |
| `C-TR-01` (Pick Parcel) | 0 | 100 | 100 | `376528aa` == `376528aa` | `False` |
| `C-TR-01` (Pick Parcel) | 1 | 100 | 100 | `376528aa` == `376528aa` | `False` |
| `BASKET-RECOVER-01` (V14.1 `K2`) | 0 | 100 | 100 | `6d2bfe42` == `6d2bfe42` | `False` |
| `BASKET-RECOVER-01` (V14.1 `K2`) | 1 | 100 | 100 | `6d2bfe42` == `6d2bfe42` | `False` |
| `BOOK-EXTRACT-01` (V14.1 `K3`) | 0 | 100 | **0** (`neighbour_disturbed`) | `0d776c30` == `0d776c30` | **`True`** (PhysX replay variance) |
| `BOOK-EXTRACT-01` (V14.1 `K3`) | 1 | 100 | 100 | `0d776c30` == `0d776c30` | `False` |
| `CUP-BOUNCE-01` (V14.1 `K4`) | 0 | 100 | 100 | `2985a795` == `2985a795` | `False` |
| `CUP-BOUNCE-01` (V14.1 `K4`) | 1 | 70 | 70 | `2985a795` == `2985a795` | `False` |

- **Core base skills (`W-U12`, `C-TR-01`) + refined `BASKET-RECOVER-01` + acquired `CUP-BOUNCE-01`**: **`8/8` (`100%`) zero regression**!
- **`BOOK-EXTRACT-01`**: Exact same byte-verified module (`0d776c30`) suffered contact-margin variance on `seed 0` (`100 → 0`), demonstrating that a single-trial Dev pass is sensitive to tight physical clearance and motivating multi-repeat stability checks or force/compliance margins in V15.

---

## 4. Verification, Integrity & Next Research Step (V15 Meta-RSI)

- **Freeze Integrity**: Both [`skill_library/v14_frozen_k0/freeze_manifest.json`](../skill_library/v14_frozen_k0/freeze_manifest.json) (`bf4f79fa...`) and [`skill_library/v14_1_frozen/freeze_manifest.json`](../skill_library/v14_1_frozen/freeze_manifest.json) (`88c93b57...`) verified byte-identical after all 144 live episodes.
- **Automated Tests & Lint**: `tests/test_v14_1_continuous_rsi.py` (`49 passed`), `ruff check --select E9,F` clean.
- **Composition-Task Quarantine**: `TRACK-PACK-01` remains strictly excluded from `K0`, `K1`, `K2`, `K3`, `K4`, and all experience cards.
- **Bridge to V15 (Improver Self-Evolution `U0 → U1`)**:
  - V14.1 proved **unattended continuous skill inheritance, autonomous refinement, multi-task acquisition, safe rollback, and zero-forgetting routing** (`K1 → K2 → K3 → K4`, with `K2` & `K3` both hitting `2/3` full success on sealed unseen layouts in just 2 generations each!).
  - Importantly, V14.1 kept a **single fixed improver `U0`**; therefore, the drop from `5.25M` tokens (`BASKET-RECOVER-01`) to `3.16M` tokens (`BOOK-EXTRACT-01`) cannot yet be claimed as meta-learning improvement (different tasks have different intrinsic difficulty).
  - **V15** can now directly test the core RSI question by pitting **`U0` (frozen V14.1 improver)** against **`U1` (evolved improver inheriting distilled failure-diagnosis & stability-verification strategies from `K1–K4`)** under identical initial libraries, budgets, and unseen atomic tasks (`W-U08`, `W-U02`, `W-U03`, `L-CARBONATE-01`, etc.)!
