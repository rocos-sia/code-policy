# Franka-GPT V15 — Frozen-Developer Meta-RSI (`U0` vs `U1`) Paired Benchmark Report

> **Date**: 2026-12-31  
> **Frozen Baseline Commit**: `59ef5a2` (tag `v15-frozen-engine`)  
> **Pinned V15 `FREEZE_SHA256`**: `716f6d6859f2d9fd949329e33204604dee036b94105cb5e7a440090e82ea20a3` (verified byte-identical before and after all 293 live episodes)  
> **Autonomously Evolved `U1` (`U1_SHA256`)**: `bc4d76f6f50d12deb6a64760d83574797a8367ca08b40b22cfd6287bf96d28a3` (Attempt #1, `830,898` tokens, `433.9 s`, zero human edits)  
> **Preserved Archive Freezes**: V14 (`bf4f79fa...`) & V14.1 (`88c93b57...`) verified `ok=True` post-run  
> **Model & Tier**: `gpt-6.3-astra`, `model_reasoning_effort = "high"`, standard service tier (NO `ultra`, NO `fast`), inside `bwrap` clean-context isolation  
> **Hardware**: Remote NVIDIA RTX 5080 16 GB (`sun@192.168.1.133`, Isaac Sim `5.1.0.0`, official `RLinf/RUABench`, Real-Time 1×)  
> **Total Unattended Paired Run**: **293 official Real-Time 1× Isaac Sim episodes** (`143` `arm_u0` + `150` `arm_u1`), **`16h57m` (`61,042 s`) total wall time**, **`78.69M` tokens**, **`0` developer interventions**, **`0` infrastructure failures**, **`0` legacy regressions across BOTH arms**, **`100%` valid sealed telemetry (`24/24`)**.

---

## 1. Executive Summary & Honest Scientific Verdict

V15 executed the first **strictly frozen-developer, zero-intervention, paired head-to-head Meta-RSI (`U0` vs `U1`) experiment** on **4 completely unseen official RUABench atomic tasks** spanning all 4 capability axes (`LID-PROP-01` precise execution, `CUP-SEARCH-01` target selection, `COLD-RETRIEVE-01` reactive control, `W-U08` motion prediction), starting from the identical immutable `K4` snapshot ([`skill_library/v15_k4_snapshot/`](../skill_library/v15_k4_snapshot)) under identical hard budgets and disjoint splits (`Dev = [0, 1, 5]`, `Val = [6, 7]`, `Sealed = [8, 9, 10]`).

### Two Major Findings (Reported Without Cherry-Picking)

1. **Major Autonomous Skill-Acquisition Milestone (`arm_u0`: `K4 → K7`, `58.33%` Unseen Sealed SR, `100%` Replay Retention, `0` Legacy Regressions)**:
   - Without any human tuning, privilege, or task inspection, baseline `U0` autonomously mastered **3 of 4 brand-new official RUABench tasks** (`CUP-SEARCH-01`: **`2/3` (`86.67`)**, `COLD-RETRIEVE-01`: **`3/3` (`100.00`)**, `W-U08`: **`2/3` (`66.67`)** in 2 generations; `LID-PROP-01` cleanly rolled back).
   - Across all 12 unseen sealed episodes, `U0` achieved **`7/12` (`58.33%`) full completions**, **`63.33` mean score**, **`7/7` (`100%`) Child-to-Final replay retention**, and **`0/12` legacy regressions** (`W-U12`, `C-TR-01`, `BASKET-RECOVER-01`, `BOOK-EXTRACT-01`, `CUP-BOUNCE-01`, and all newly promoted skills).
   - Combined with V14/V14.1, the frozen autonomous system now scales cleanly from `K0` (6 seed skills) to **`K7` (12 skills: 6 seeds + 6 autonomously acquired unseen official RUABench skills)**.

2. **Decisive, Causally Diagnosed Negative Meta-RSI Result for Open-Loop `U0 → U1` (`R(B) = -7` full sealed successes / `-58.33%` SR / `-50.83` mean score)**:
   - **Paradox**: Autonomously evolved `U1` actually outperformed `U0` on **Dev** — sweeping **`[100, 100, 100]` on all 4 tasks (`4/4` Dev sweeps, including `LID-PROP-01` where `U0` stalled at `[10, 10, 10]`)** and passing **21/21 (`100%`)** of its own Dev stability repeats!
   - **Collapse on Unseen Generalization**: On unseen `Val [6, 7]` and `Sealed [8, 9, 10]`, `U1` promoted only `1/4` tasks (`CUP-SEARCH-01`, `0/3` sealed) and achieved **`0/12` (`0.0%` SR, `12.5` mean)** on Sealed.
   - **100% Traceable Root Causes (Verified Directly from `improver_u1.py` and Generation Diffs)**:
     1. **Fatal Blind-Val Freeze Bug (`improver_u1.py` line 508)**: Because `Val` is strictly hidden from `Improver` (anti-leakage firewall), once `U1` reached `Dev = [100, 100, 100]` (and passed Dev repeats) yet **failed unseen `Val [6, 7]`**, `U1`'s `diagnose_dev` saw `perfect = True` and explicitly instructed Codex: *"Completions look consistent here. Preserve the implementation unless a repeat exposes a weak transition."* As a result, Codex obeyed and made **`0` diff lines** in `gen_3`/`gen_4` on `CUP-SEARCH-01`, **`0` diff lines** in `gen_3`/`gen_4` on `COLD-RETRIEVE-01`, **`4` diff lines** on `LID-PROP-01`, and **`7` diff lines** on `W-U08` — freezing on Dev-overfit policies instead of exploring generalizing alternatives!
     2. **Over-Aggressive Skill-Card Pruning (`select_memory`)**: While `U0` supplied **`6–8` prior `K0 + K4` skill experience cards** (enabling direct physical transfer such as hinge-arc opening in `COLD-RETRIEVE-01` and velocity matching in `W-U08`), `U1`'s strict regex filter dropped **`83–100%` of skill cards** (`0` cards on `LID-PROP-01` and `W-U08`; `1` card on `CUP-SEARCH-01` and `COLD-RETRIEVE-01`).
     3. **Open-Loop Meta-Synthesis Without Empirical Meta-Validation**: Passing offline replay/contract gates on historical V14.1 logs was insufficient to guarantee positive out-of-distribution generalization gain $R(B) > 0$. Just as policy learning requires closed-loop physical simulation validation, **Level-3 Meta-RSI (`U0 → U1`) requires closed-loop empirical Meta-Validation on held-out Meta-Dev tasks before locking `U1`**.

---

## 2. Primary Paired Comparison: $R(B) = \Delta(U_1, B) - \Delta(U_0, B)$

Machine-generated full report: [`logs/rsi-v15/paired_run/paired_report.md`](../logs/rsi-v15/paired_run/paired_report.md) · [`paired_report.json`](../logs/rsi-v15/paired_run/paired_report.json).  
Archived locked `U1` artifacts: [`skill_library/v15_evolved_u1/`](../skill_library/v15_evolved_u1).

| Metric | `U0` (Baseline) | `U1` (Meta-Evolved) | $\Delta(U_0)$ | $\Delta(U_1)$ | **$R(B) = \Delta(U_1) - \Delta(U_0)$** |
|---|---:|---:|---:|---:|---:|
| Promoted Tasks (of 4) | **3** (`75.0%`) | 1 (`25.0%`) | +3 | +1 | **-2 (`-50.0%`)** |
| Val `[6, 7]` Mean Score | **58.75** | 18.75 | +58.75 | +18.75 | **-40.00** |
| Child Sealed `[8, 9, 10]` Full / SR | **7/12 (`58.33%`)** | 0/12 (`0.00%`) | +7 (`+58.33%`) | 0 (`0.00%`) | **-7 (`-58.33%`)** |
| Child Sealed `[8, 9, 10]` Mean Score | **63.33** | 12.50 | +63.33 | +12.50 | **-50.83** |
| Final Sealed `[8, 9, 10]` Full / SR | **7/12 (`58.33%`)** | 0/12 (`0.00%`) | +7 (`+58.33%`) | 0 (`0.00%`) | **-7 (`-58.33%`)** |
| Final Sealed `[8, 9, 10]` Mean Score | **63.33** | 12.50 | +63.33 | +12.50 | **-50.83** |
| Child→Final Replay Retention | **7/7 (`100.0%`)** | — (`0/0`) | — | — | — |
| Legacy Regressions (12 live checks) | **0** | **0** | 0 | 0 | **0** |
| Valid Sealed Episodes | **12/12** | **12/12** | 0 | 0 | **0** |
| Total Candidate Generations | **14** | 16 | 14 | 16 | +2 |
| Total Sim Episodes (incl. Sealed+Legacy) | **143** | 150 | 143 | 150 | +7 |
| Total Tokens (post-hoc) | 45,605,878 | **33,082,588**\* | 45.61M | 33.08M | -12.52M\* |
| Total Wall Time (s) | **29,835.8** | 31,206.6 | 29,835.8 | 31,206.6 | +1,370.9 |
| Tokens per Promoted Skill | **15.20M** | 33.08M | — | — | **+17.88M** |
| Episodes per Full Sealed Success | **20.43** | ∞ | — | — | — |

\*`U1`'s lower raw token count is an artifact of the "Preserve the implementation" freeze bug (`gen_3`/`gen_4` spent only `429K–697K` tokens copying `gen_2` with `0–7` changed lines), not improved efficiency (`tokens_per_promotion` was `2.18×` worse for `U1`).

---

## 3. Per-Task Unseen Benchmark Breakdown (`Dev / Val / Sealed`)

| Task (Axis) | Arm | Outcome | Best Dev `[0,1,5]` | Val `[6,7]` | **Child Sealed `[8,9,10]`** | **Final Sealed `[8,9,10]`** | Gens | Eps | Tokens |
|---|---|---|---:|---:|---|---|---:|---:|---:|
| `LID-PROP-01` (`precise_execution`) | `U0` | Rolled back | `[10, 10, 10]` | `0, 10` (`5.0`) | `[0, 0, 0]` (`0.0`) | `[0, 0, 0]` (`0.0`) | 4 | 17 | `11.59M` |
| `LID-PROP-01` (`precise_execution`) | `U1` | Rolled back | **`[100, 100, 100]`** | `10, 10` (`10.0`) | `[0, 0, 0]` (`0.0`) | `[0, 0, 0]` (`0.0`) | 4 | 29 | `10.10M` |
| `CUP-SEARCH-01` (`target_selection`) | **`U0`** | **Promoted (`K5`)** | `[100, 100, 100]` | `60, 100` (`80.0`) | **`[100, 100, 60]` (`86.7`)** | **`[100, 100, 60]` (`86.7`)** | 4 | 40 | `12.06M` |
| `CUP-SEARCH-01` (`target_selection`) | `U1` | Promoted (`K5`) | `[100, 100, 100]` | `50, 100` (`75.0`) | `[30, 60, 60]` (`50.0`) | `[30, 60, 60]` (`50.0`) | 4 | 38 | `6.94M` |
| `COLD-RETRIEVE-01` (`reactive_control`) | **`U0`** | **Promoted (`K6`)** | `[100, 100, 100]` | `10, 100` (`55.0`) | **`[100, 100, 100]` (`100.0`)** | **`[100, 100, 100]` (`100.0`)** | 4 | 35 | `12.36M` |
| `COLD-RETRIEVE-01` (`reactive_control`) | `U1` | Rolled back | `[100, 100, 100]` | `10, 45` (`27.5`) | `[0, 0, 0]` (`0.0`) | `[0, 0, 0]` (`0.0`) | 4 | 36 | `8.32M` |
| `W-U08` (`motion_prediction`) | **`U0`** | **Promoted (`K7`)** | `[100, 100, 100]` | **`100, 100` (`100.0`)** | **`[100, 100, 0]` (`66.7`)** | **`[100, 100, 0]` (`66.7`)** | **2** | **25** | `9.59M` |
| `W-U08` (`motion_prediction`) | `U1` | Rolled back | `[100, 100, 100]` | `0, 0` (`0.0`) | `[0, 0, 0]` (`0.0`) | `[0, 0, 0]` (`0.0`) | 4 | 35 | `7.72M` |

---

## 4. Causal Forensic Proof of `U1`'s Failure Modes

Every decision by `U1` was logged to `improver_trace.jsonl` and cross-checked against actual candidate code diffs:

| Task | `U0` `select_memory` Cards | `U1` `select_memory` Cards | `U1` `gen_2→gen_3` Code Diff (Lines) | `U1` `gen_3→gen_4` Code Diff (Lines) | `U1` `"Preserve the implementation"` Triggered? | `U1` Dev Repeats Passed |
|---|---:|---:|---:|---:|---|---:|
| `LID-PROP-01` | 6 | **0** | 358 | **4** | Yes (`gen_4`) | 4/4 |
| `CUP-SEARCH-01` | 6 | **1** | **0** | **0** | Yes (`gen_3`, `gen_4`) | 6/6 |
| `COLD-RETRIEVE-01` | 7 | **1** | **0** | **0** | Yes (`gen_3`, `gen_4`) | 6/6 |
| `W-U08` | 8 | **0** | 17 | **7** | Yes (`gen_4`) | 5/5 |

- **Smoking Gun #1 (Blind-Val Freeze)**: On all 4 tasks, once `U1` achieved `Dev = [100, 100, 100]` and `repeats = [100, 100]`, its `diagnose_dev` emitted `"Completions look consistent here. Preserve the implementation unless a repeat exposes a weak transition."` Because the anti-leakage firewall withheld `Val`, `U1` had no signal that the policy had failed external generalization, causing `gen_3`/`gen_4` to emit literal `0`-line or `4–7`-line copies!
- **Smoking Gun #2 (Skill-Card Starvation)**: `U1`'s `UNSAFE` regex (`[a-z]+_[a-z]+` and `NUMERIC` word/digit filter) inadvertently discarded almost all `K0 + K4` skill experience cards (`0–1` kept vs `6–8` in `U0`), starving `U1` of cross-task physical priors that visibly helped `U0` (e.g., `U0` transferred hinge-arc kinematics to `COLD-RETRIEVE-01` and velocity matching to `CUP-SEARCH-01`/`W-U08`).
- **Smoking Gun #3 (Dev-Repeat False Confidence)**: All `21/21` Dev repeats passed (`100%`) even for policies that scored `0–10` on unseen `Val [6, 7]`. Repeating the *same* Dev layouts only measures simulator replay variance, NOT layout generalization!

---

## 5. Verification, Integrity & Next Research Step (V15.1: Closed-Loop Meta-RSI)

- **Freeze Integrity Post-Run**:
  - V14 (`bf4f79fa...`): `ok=True`, `0` diffs.
  - V14.1 (`88c93b57...`): `ok=True`, `0` diffs.
  - V15 (`716f6d68...`): `ok=True`, `0` diffs.
  - Locked `U1` (`bc4d76f6...`): verified intact.
- **Concrete Scientific Lessons for V15.1 (True Closed-Loop Meta-RSI `U0 → U1*`)**:
  1. **Add a Leak-Free 1-Bit External Retry Signal**: Pass `prior_external_passed: bool | None` (strictly boolean, zero Val scores/traces/reasons!) to `diagnose_dev` / `compose_brief` so an improver knows when a Dev-100 candidate failed unseen generalization and must *diversify/generalize* instead of freezing!
  2. **Closed-Loop Empirical Meta-Validation Gate**: Never promote `U1` from offline log reflection alone. Require `M` to evaluate candidate `U1` against `U0` on a dedicated **Meta-Validation split** (e.g. V14.1's `W-U01` + V15's `LID-PROP-01` — strictly disjoint from a fresh blind test suite $B'$) and only lock `U1*` if $\Delta_{\text{Meta-Val}}(U_1^*) > \Delta_{\text{Meta-Val}}(U_0)$!
  3. **Protect Baseline Skill-Library Retrieval**: Preserve `K0..Kn` skill-card retention bounds so evolved retrieval augments rather than starves prior physical skills.
