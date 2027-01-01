# Franka-GPT V15.1 — Closed-Loop Empirical Meta-RSI (`U0 → U1*`) Specification & Protocol

> **Core Scientific Question (Closed-Loop L6 Meta-RSI)**:  
> In V15 (`archive/v15`), open-loop meta-synthesis (`U0 → U1` from offline logs alone) produced a causally diagnosed negative gain (`R(B) = -58.33%`) due to three verified flaws: (1) a **Blind-Val Freeze** (`"Preserve the implementation"` after Dev-100 failed external validation), (2) **Skill-Card Starvation** (`select_memory` dropping 83–100% of prior skill cards), and (3) **no closed-loop empirical Meta-Validation** before locking `U1`.  
> V15.1 fixes these three structural flaws at the **frozen protocol level** (applied identically to `U0` and `U1*`, with ZERO hand-coded `U1*` rules!) and tests whether a **closed-loop empirically selected improver `U1*`** beats `U0` on a fresh 4-axis blind suite $B'$:
>
> $$R(B') = \Delta(U_1^*, B') - \Delta(U_0, B')$$

---

## 1. Strict Immutability, Blindness & Compliance Boundaries

1. **Zero Modifications to Archived Packages or Freezes**:
   - NEVER touch `v10_ruabench/`, `v11_*`, `v12_*`, `v13_ruabench_multitask/`, `v14_autonomous_acquisition/`, `v14_1_continuous_rsi/`, `v15_meta_rsi/`, `skill_library/v14_frozen_k0/`, `skill_library/v14_1_frozen/`, `skill_library/v14_1_k1_snapshot/`, `skill_library/v15_frozen/`, `skill_library/v15_k4_snapshot/`, `skill_library/v15_evolved_u1/`, or `skill_library/v15_k7_snapshot/`.
   - All 3 archive freeze manifests (`V14`, `V14.1`, `V15`) MUST verify `ok=True` before and after V15.1.
2. **Independent Package**:
   - All V15.1 code lives under `franka_rsi/rsi/v15_1_closed_loop_meta_rsi/` and tests under `tests/test_v15_1_closed_loop_meta_rsi.py`.
3. **Immutable Starting Snapshot (`K7`)**:
   - Both Meta-Val and the final blind paired test $B'$ start from [`skill_library/v15_k7_snapshot/`](../skill_library/v15_k7_snapshot) (`SNAPSHOT_SHA256 = 42c3d84af08fa96ed05005c2659b4d22998828a78b16d8887c35c91bd1b7b804`, 12 atomic skills, `synthetic = false`, `TRACK-PACK-01` excluded).
4. **Strict Blindness of $B'$**:
   - NEVER read, inspect, or probe the task implementations, YAMLs, or layouts of the 4 unseen V15.1 blind test tasks:
     - `WIND-SHIELD-01` (`precise_execution`)
     - `DRAWER-DISPATCH-01` (`target_selection`)
     - `PANCAKE-FLIP-01` (`reactive_control`)
     - `TRACK-CLEAR-01` (`motion_prediction`)
5. **Model & Service Tier Pinning (User Requirement)**:
   - `MODEL_CONFIG = {"model": "gpt-6.3-astra", "model_reasoning_effort": "high"}`
   - **Standard service tier ONLY** (NO `ultra`, NO `fast`/`priority`!).

---

## 2. Frozen Kernel Upgrades (Applied Identically to `U0` and `U1*`)

### 2.1 Leak-Free 1-Bit External Retry Signal (`external_retry: bool`)
- Extend `Improver`'s `diagnose_dev` and `compose_brief` signatures by **one boolean parameter** `external_retry: bool`:
  - `diagnose_dev(self, mode, prompt, probe_summary, parent_dev, attempt_history, external_retry)`
  - `compose_brief(self, mode, prompt, diagnosis, selected_memory, gen, max_gens, remaining_episodes, external_retry)`
- **Exact semantics**: `external_retry` is `True` if and only if the immediately preceding generation passed Dev screening (and any Dev repeats) and was submitted to the frozen external Val gate, **yet did not trigger early-stop / sufficient external promotion** (so the scheduler continued to the next generation).
- **Zero Val Leakage**: NO Val scores, NO Val traces, NO Val reasons, NO Val seeds ever enter `Improver` or `Brain`. Only the single boolean bit `external_retry` crosses the boundary, identically for `U0` and `U1*`!
- **`U0` (`improver_u0.py`)**: Accepts `external_retry` in its signature and ignores it (preserving exact V14.1/V15 `U0` behavior!).

### 2.2 Frozen Meta-Gate Guardrails (Offline Pre-Filter Before Live Meta-Val)
Before any candidate `U1_cand` is allowed to spend live RTX 5080 Meta-Val compute, it MUST pass all automated offline checks in `meta_gate`:
1. **AST & Subprocess Sandbox Safety** (identical to V15: pure stdlib + `numpy`, zero fs/network/env/ruabench access, `<= 2.5 s` replay latency, `<= 5 s` hard timeout).
2. **Anti-Leakage & Canary Checks** (identical to V15).
3. **Skill-Card Retention Floor**: On every historical replay fixture with `len(skill_cards) >= 3`, `select_memory` MUST retain at least `min(len(skill_cards), 3)` original `skill_cards` (preventing V15's skill-card starvation bug while still allowing reordering + failure-memory augmentation!).
4. **Anti-Freeze `external_retry` Responsiveness Check**: On a replay fixture where Dev is `[100, 100, 100]`, `compose_brief(..., external_retry=True)` MUST differ from `compose_brief(..., external_retry=False)` (proving the candidate actually distinguishes a generalization retry from a first pass rather than freezing!).
5. **Non-Trivial Diff & Evidence-Dependent Diagnosis**: AST differs from `U0`; `diagnose_dev` produces non-empty, deterministic, evidence-dependent outputs across historical fixtures.

---

## 3. Closed-Loop Empirical Meta-Evolution (`U0 → U1*`) on Meta-Val

### 3.1 Historical Meta-Evidence Archive (`v15_1_archive_summary.json`)
Exports ONLY historical public logs from **V14.1** (`BASKET-RECOVER-01`, `BOOK-EXTRACT-01`, `W-U01`, `CUP-BOUNCE-01`) AND **V15** (`U0` vs `U1` paired outcomes & causal forensics on `LID-PROP-01`, `CUP-SEARCH-01`, `COLD-RETRIEVE-01`, `W-U08` — including `U1`'s Dev-100 freeze diff counts, skill-card starvation counts, and replay retention — scrubbed of all task IDs, host paths, and V15.1 blind tasks!).

### 3.2 Closed-Loop Meta-Val Protocol (`META_VAL_TASKS = ["LID-PROP-01", "W-U01"]`)
Both `LID-PROP-01` (V15 rollback) and `W-U01` (V14.1 rollback) are **already-spent historical tasks** (strictly disjoint from the 4 unseen blind test tasks $B'$!) where `U0` previously failed (`0` promotions).

- **Meta-Val Budget per Arm (Identical for `U0` and each `U1_cand`)**:
  - `meta_val_tasks = ["LID-PROP-01", "W-U01"]`
  - `dev_seeds = [0, 1, 5]`, `val_seeds = [6, 7]` (no Sealed needed inside Meta-Val!)
  - `max_candidates_per_task = 3`
  - `max_sim_episodes_per_task = 36`
  - `max_total_sim_episodes_meta_val = 80` per arm
  - `max_tokens_per_task = 36_000_000`
  - `max_meta_candidates = 2` live closed-loop rounds (each round allows up to 2 offline syntax/gate retries before spending live RTX 5080 episodes)
- **Step-by-Step Closed-Loop Meta-Selection (`evolve-u1-closed-loop`)**:
  1. Run frozen **`U0` baseline on Meta-Val** (starting from `K7`, checkpoint-resumable) to record exact baseline tuple `(u0_promotions, u0_val_full, u0_val_mean, u0_episodes, u0_tokens, u0_legacy_failures)`.
  2. **Round $r \in \{1, 2\}$**:
     - Meta-Evolver $M$ (Codex `gpt-6.3-astra`, `high`, standard tier, inside `bwrap` clean isolation) reads ONLY `IMPROVER_API.md`, `improver_u0.py`, `v15_1_archive_summary.json`, plus (for Round 2 only) the **scrubbed Round-1 Meta-Val comparison summary** (`meta_round_1_feedback.json`, showing whether Round 1 improved over `U0`, its Dev/Val aggregate metrics, code-churn counts, and memory counts — zero blind-test info!).
     - Candidate `U1_cand_r` must clear the offline **Frozen Meta-Gate** (up to 2 offline synthesis tries per round).
     - Run `U1_cand_r` live on **Meta-Val (`LID-PROP-01`, `W-U01`)** starting from identical `K7` under identical Meta-Val budget.
     - **Strict Automated Meta-Promotion Gate**:
       `U1_cand_r` **WINS and is automatically locked as `U1*`** (`u1_star_manifest.json` + `improver_u1_star.py` + `u0_to_u1_star.diff` + `meta_val_comparison.json`) if and only if:
       1. `u1_legacy_failures == 0`, AND
       2. Strictly beats `U0` on Meta-Val:
          - `(u1_promotions, u1_val_full, u1_val_mean) > (u0_promotions, u0_val_full, u0_val_mean)` with `u1_val_mean >= u0_val_mean + 5.0` (or `u1_promotions > u0_promotions` or `u1_val_full > u0_val_full`), OR
          - Tied on `(promotions, val_full)` with `promotions >= 1` and `u1_episodes <= 0.85 * u0_episodes` (at least 15% episode savings at equal promotion).
  3. **Honest Non-Promotion Gate**: If neither Round 1 nor Round 2 clears the Meta-Promotion Gate, `evolve-u1-closed-loop` records `meta_promoted = False` and **refuses to promote an inferior improver** (never forcing a bad `U1` onto the blind benchmark!).

---

## 4. Strictly Blind Paired Head-to-Head Benchmark on $B'$ (`U0` vs `U1*`)

Executed ONLY when `u1_star_manifest.json` has `meta_promoted == True`:
- **Starting Snapshot**: `skill_library/v15_k7_snapshot/` (`K7`, 12 atomic skills).
- **Blind Task Suite $B'$ (4 RUABench Capability Axes)**:
  1. `WIND-SHIELD-01` (`precise_execution`)
  2. `DRAWER-DISPATCH-01` (`target_selection`)
  3. `PANCAKE-FLIP-01` (`reactive_control`)
  4. `TRACK-CLEAR-01` (`motion_prediction`)
- **Splits & Hard Budgets (Identical to V15 per arm)**:
  - `dev_seeds = [0, 1, 5]`, `val_seeds = [6, 7]`, `sealed_seeds = [8, 9, 10]`
  - `max_candidates_per_task = 4`, `max_sim_episodes_per_task = 48`, `max_total_candidates = 16`, `max_total_sim_episodes = 240`, `max_tokens_per_candidate = 12M`, `max_tokens_per_task = 48M`, `max_total_tokens = 120M`, `max_batch_wall_s = 43200`.
- **Execution**: Task-interleaved (`arm_u0` then `arm_u1_star` per task, fully isolated states & snapshots, checkpoint-resumable), followed by one-shot cold-start read-only Sealed `[8, 9, 10]` + Live Legacy Regression (`W-U12`, `C-TR-01`, plus newly promoted skills) on both arms.
- **Final Report**: Computes exact $R(B') = \Delta(U_1^*, B') - \Delta(U_0, B')$ across Sealed SR/mean, Val promotion/mean, Child→Final replay retention, Legacy stability, Episodes, Tokens, Wall Time, plus full `U0 → U1*` causal diff and Meta-Val audit trail.
