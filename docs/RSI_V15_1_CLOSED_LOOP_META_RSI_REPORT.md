# Franka-GPT V15.1 — Closed-Loop Empirical Meta-Val (`U0 → U1*`) Report

> **Date**: 2027-01-01  
> **Frozen Baseline Commit**: `a2157aa` (tag `v15.1-frozen-engine`)  
> **Pinned V15.1 `FREEZE_SHA256`**: `e2a08f2bc2736daefb55794108b52225f158a9972d7f80f9155d48b736bd11c9` (verified `ok=True` before and after live run)  
> **Preserved Archive Freezes**: V14 (`bf4f79fa...`), V14.1 (`88c93b57...`), V15 (`716f6d68...`), and `K7` (`42c3d84a...`) all verified `ok=True`  
> **Model & Tier**: `gpt-6.3-astra`, `model_reasoning_effort = "high"`, standard service tier (NO `ultra`, NO `fast`)  
> **Hardware**: Remote NVIDIA RTX 5080 16 GB (`sun@192.168.1.133`, Isaac Sim `5.1.0.0`, official `RLinf/RUABench`, Real-Time 1×)  
> **Total Unattended Run**: **81 official Real-Time 1× Isaac Sim episodes** (`48` `arm_u0` + `33` `round_2_arm`) + **3 isolated Codex meta-synthesis attempts**, **`6h55m`** wall time, **`0` developer interventions**, **`0` infrastructure failures**, **`0` legacy regressions**.  
> **Automated Closed-Loop Meta-Promotion Verdict**: **`meta_promoted = False`** (blind test suite $B'$ cleanly preserved untouched for V15.2!).

---

## 1. Executive Summary & Scientific Significance

V15.1 tested whether adding three protocol-level safeguards discovered in V15—(1) a leak-free 1-bit `external_retry` signal, (2) a minimum skill-card retention floor (`>= 3`), and (3) a **live Closed-Loop Empirical Meta-Val Gate** (`LID-PROP-01` + `W-U01` from immutable `K7`, up to 2 rounds)—would produce a strictly superior improver `U1*` before touching the 4 strictly blind tasks $B'$.

### Three Concrete Outcomes (Reported Without Cherry-Picking)

1. **Closed-Loop Meta-Validation Prevented a Regression & Preserved $B'$ Untouched**:
   - In V15 (open-loop), an unvalidated `U1` passed offline checks and then collapsed `-58.33%` across 17 hours of blind testing.
   - In V15.1 (closed-loop), Round 1 failed offline sandbox/capability checks (`2` tries), Round 2 passed the offline Meta-Gate (`9/9` skill cards retained, `271`-line non-frozen rewrite on `external_retry=True`) yet scored **`0/2` promotions / `5.0` Val mean** vs `U0`'s **`2/2` promotions / `87.5` Val mean**.
   - The frozen Meta-Promotion Gate **automatically rejected promotion (`meta_promoted = False`)**, refusing to ship an inferior improver and keeping all 4 unseen blind tasks $B'$ (`WIND-SHIELD-01`, `DRAWER-DISPATCH-01`, `PANCAKE-FLIP-01`, `TRACK-CLEAR-01`) **100% blind and unspent** for V15.2!

2. **Starting from `K7` (12 Skills), Baseline `U0` Cracked BOTH Historically Unsolved Boss Tasks (`LID-PROP-01` & `W-U01`)**:
   - Starting from immutable `K7` (`9–10` prior skill experience cards supplied to the Brain), `arm_u0` solved **BOTH** tasks that had previously failed in V14.1 (`W-U01` from `K3`) and V15 (`LID-PROP-01` from `K4`), in only **3 generations each** with **0 legacy regressions**:
     - **`LID-PROP-01`**: `gen_2` Dev `[100, 100, 100]` / Val `55.0 (1/2)` → `gen_3` Dev `[100, 100, 100]` / **`Val = 100.0 (2/2)`** → promoted (`K8`).
     - **`W-U01` (Slice Banana)**: `gen_1` `[0, 0, 10]` → `gen_2` `[0, 70, 60]` → `gen_3` `[80, 80, 60]` / **`Val = 75.0 (1/2)`** → promoted (`K9`).
   - *(Note: Meta-Val did not evaluate Sealed `[8, 9, 10]`, and single-seed stochasticity cannot be separated from `K7` skill transfer without a controlled `K4` vs `K7` ablation; these two skills are recorded transparently as Meta-Val `K8/K9` experimental snapshots.)*

3. **Core Mechanistic Insight — "Prompt-Bloat Interference" vs. "Structural Heuristic Search"**:
   - Even after fixing skill-card starvation (`9/9` cards kept) and Dev-100 freezing (`271` diff lines on `external_retry=True`), `Round 2` STILL scored `5.0` vs `U0`'s `87.5`.
   - Inspecting `round_2_arm/state.json` reveals the exact reason: `Round 2` injected **`1,274–2,063` characters of generic regex-inferred diagnostic prose** (`compose_brief`) on every generation (e.g., *"Failure cues include timing (3). Incomplete runs last sampled at departure (2)..."*), which **distracted and over-constrained `gpt-6.3-astra (high)`**, whereas `U0` gave `gpt-6.3-astra` a clean, unpolluted workspace to inspect raw frames and traces directly!
   - **Implication for V15.2**: With a strong multimodal coding brain (`gpt-6.3-astra`), **verbal prompt bloating hurts**. Real RUA & Meta-RSI gains must come from **structural evolutionary heuristic search outside the prompt**—specifically:
     1. **ShinkaEvolve (2025)** zero-simulator-cost **AST/code novelty rejection** on retries,
     2. **DGM / MAP-Elites (2025)** **in-task multi-branch Policy Archive** (mutating from the best/diverse archived parent rather than blindly mutating from a broken/regressed `gen_{k-1}`!),
     3. **ReEvo (2024)** **concise paired code-diff contrastive gradients** (showing exact code diff + per-seed delta between best and runner-up/prior candidate instead of 2,000-char generic lectures), and
     4. **EoH-S (2025)** **complementary Improver Archive** (keeping `U0` inside the archive so meta-evolution can never regress below `U0`!).

---

## 2. Exact Closed-Loop Meta-Val Results (`LID-PROP-01` + `W-U01`, Starting from `K7`)

Locked manifest archive: [`skill_library/v15_1_meta_val_result/u1_star_manifest.json`](../skill_library/v15_1_meta_val_result/u1_star_manifest.json) · [`meta_val_comparison.json`](../skill_library/v15_1_meta_val_result/meta_val_comparison.json).

| Arm / Round | Offline Gate | Offline Tries | Promotions (of 2) | Val Full (of 4) | **Val Mean** | Episodes | Tokens | Wall Time (s) | Legacy Failures | Meta-Gate Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`U0` (Baseline from `K7`)** | — | — | **2** (`100%`) | **3** | **87.50** | 48 | 25.03M | 12,355 | **0** | Reference baseline |
| Round 1 (`U1_cand_1`) | Failed (`diagnose_dev` error; forbidden capability) | 2 | — | — | — | 0 | 2.76M (meta) | 1,053 | — | Offline rejected |
| Round 2 (`U1_cand_2`, `690545d8`) | Passed (`9/9` cards, anti-freeze ok) | 1 | 0 (`0%`) | 0 | 5.00 | 33 | 22.49M (+1.24M meta) | 11,024 (+464) | **0** | **Rejected (`5.0 < 87.5`)** |

### Per-Task Generation Trace on Meta-Val

| Task | Arm | `gen_1` Dev `[0,1,5]` | `gen_2` Dev `[0,1,5]` / Val | `gen_3` Dev `[0,1,5]` / Val (`retry`) | Skill Cards Kept | Outcome |
|---|---|---|---|---|---:|---|
| `LID-PROP-01` | **`U0`** | `[10, 10, 10]` | `[100, 100, 100]` / Val `55.0 (1/2)` | `[100, 100, 100]` / **`Val 100.0 (2/2)`** (`retry=True`, `diff=106`) | 9/9 | **Promoted (`K8`)** |
| `LID-PROP-01` | `Round 2` | `[10, 10, 10]` | `[100, 30, 100]` / Val `10.0 (0/2)` | `[100, 100, 100]` / `Val 10.0 (0/2)` (`retry=True`, `diff=271`) | 9/9 | Rolled back |
| `W-U01` | **`U0`** | `[0, 0, 10]` | `[0, 70, 60]` | `[80, 80, 60]` / **`Val 75.0 (1/2)`** (`retry=False`, `diff=275`) | 10/10 | **Promoted (`K9`)** |
| `W-U01` | `Round 2` | `[0, 0, 0]` | sandbox fail (`diff=1340`) | `[60, 0, 0]` / `Val 0.0 (0/2)` (`retry=False`, `diff=283`) | 9/9 | Rolled back |

---

## 3. Freeze Verification & Bridge to V15.2

- All 4 freeze manifests (`V14`, `V14.1`, `V15`, `V15.1`) and `K7` snapshot verified `ok=True` post-run.
- All 4 unseen blind tasks $B'$ (`WIND-SHIELD-01`, `DRAWER-DISPATCH-01`, `PANCAKE-FLIP-01`, `TRACK-CLEAR-01`) remain **100% unspent and blind** for **V15.2 (Heuristic-Search-Enhanced RUA + Meta-RSI: ShinkaEvolve + ReEvo + DGM/EoH-S)**.
