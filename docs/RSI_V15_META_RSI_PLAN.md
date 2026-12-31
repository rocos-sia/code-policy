# Franka-GPT V15 — Frozen-Developer Meta-RSI (`U0 → U1`) Specification & Experimental Protocol

> **Core Scientific Question (L6 Meta-RSI)**:  
> Starting from an identical skill library (`K4`), identical model (`gpt-6.3-astra`, `reasoning=high`, standard service tier), identical hard resource budgets, and a strictly blind suite of 4 unseen official RUABench atomic tasks $B$, does an improver **`U1` autonomously meta-evolved from past V14.1 experience (`K1 → K4`)** outperform the baseline V14.1 improver **`U0`**?
>
> $$R(B) = \Delta(U_1, B) - \Delta(U_0, B)$$

---

## 1. Strict Immutability & Compliance Boundaries

1. **Zero Modifications to Archived Code/Data**:
   - NEVER touch `franka_rsi/rsi/v10_ruabench/`, `v11_*`, `v12_*`, `v13_ruabench_multitask/`, `v14_autonomous_acquisition/`, `v14_1_continuous_rsi/`, `skill_library/v14_frozen_k0/`, `skill_library/v14_1_frozen/`, or `skill_library/v14_1_k1_snapshot/`.
   - Both V14 (`bf4f79fa...`) and V14.1 (`88c93b57...`) `FREEZE_SHA256` digests MUST remain byte-identical.
2. **Independent Package**:
   - All V15 code lives under `franka_rsi/rsi/v15_meta_rsi/` and tests under `tests/test_v15_meta_rsi.py`.
3. **RUABench Compliance & Blindness**:
   - `TRACK-PACK-01` remains strictly excluded from `K4`, `K5..K8`, prompts, experience cards, and failure memory.
   - NEVER read or inspect the task configs, Python sources, or layouts of the 4 unseen V15 test tasks (`LID-PROP-01`, `CUP-SEARCH-01`, `COLD-RETRIEVE-01`, `W-U08`) during development or meta-evolution.
4. **Model & Service Tier Pinning (User Requirement)**:
   - `MODEL_CONFIG = {"model": "gpt-6.3-astra", "model_reasoning_effort": "high"}`
   - **Standard/ordinary service tier ONLY** (NO `ultra`, NO `fast`/`priority`!).

---

## 2. Immutable Starting Snapshot (`K4`)

Package V14.1's verified final snapshot (`logs/rsi-v14.1/curriculum_run/snapshots/K4/`, SHA-256 `4f492c2d20c05e07c3591e1113913e55cebd4701c54d4117d9907ccb9286579c`) into a Git-tracked immutable snapshot:
- Path: `skill_library/v15_k4_snapshot/`
- Contains all 6 atomic `K0` seeds (`C-TR-01`, `W-U12`, `D-LEAK-02`, `W-U17`, `W-U07`, `BALL-REFLECT-01`) + V14.1's 3 autonomously promoted skills (`BASKET-RECOVER-01` rev 2 `6d2bfe42...`, `BOOK-EXTRACT-01` rev 1 `0d776c30...`, `CUP-BOUNCE-01` rev 1 `2985a795...`), with `stage = "experimental_candidate"` (honestly reflecting V14.1's strict global deployable verdict) and `synthetic = false`.
- Both `U0` and `U1` start from this **exact same byte-verified `K4` snapshot**.

---

## 3. Evolvable `Improver` Program Interface (`U0` vs `U1`)

Instead of hand-coding improvements into the V15 engine, the V15 engine cleanly separates the **Frozen Kernel** from the **Evolvable `Improver` Program** (`improver.py`, class `Improver`).

### 3.1 Frozen Kernel (Immutable — Untouchable by `M`, `U0`, and `U1`)
- Official Isaac Sim 5.1.0 remote evaluator (`RemoteIsaacRunner` + startup-crash classification: if a simulator process dies with `0` policy steps before tick 0 and no policy error, classify as `infrastructure_error` identically for both `U0` and `U1`).
- Disjoint splits: **`Dev = [0, 1, 5]`**, **`Val = [6, 7]`**, **`Sealed = [8, 9, 10]`** (never overlapping V14 `[2, 3, 4]`).
- Strict anti-leakage firewall: `Val` and `Sealed` observations, traces, scores, and task IDs NEVER enter `U`'s diagnosis, memory selection, or Brain brief.
- Identical hard budgets per arm (single source of truth in `freeze.py`):
  - `max_candidates_per_task = 4`
  - `max_sim_episodes_per_task = 44` (gives room for Dev + optional Dev stability repeats + Val + legacy checks, strictly capped identically for BOTH arms)
  - `max_total_candidates = 16` per arm
  - `max_total_sim_episodes = 220` per arm
  - `max_candidate_wall_s = 1200`
  - `max_task_wall_s = 28800`
  - `max_batch_wall_s = 43200`
  - `max_tokens_per_candidate = 12_000_000`
  - `max_tokens_per_task = 48_000_000`
  - `max_total_tokens = 120_000_000` per arm
  - `max_consecutive_infra_failures = 3`
  - `max_mean_cpu_ms = 15.0`
- Identical frozen Val promotion gate (`strict_validation_order = ["full", "mean"]`, `val_min_full = 1`, `require_non_decreasing_dev_mean = True`, `max_new_legacy_failures = 0`) and identical cold-start read-only Sealed adjudicator (`--readonly --improver off`).
- Identical AST + subprocess sandboxing for both generated **Policy** code and evolvable **Improver** code (`improver_sandbox.py`).

### 3.2 Evolvable `Improver` API (Mutable by Meta-Evolver `M`, Sandboxed)
Every `Improver` (`U0` and `U1`) is a standalone pure-Python file implementing `class Improver` (using only Python stdlib + `numpy` + `json` + `math` + `re` + `statistics`, zero filesystem/network/env/ruabench access, executed in an isolated subprocess with timeout):

1. `select_memory(self, prompt: str, skill_cards: list[dict], failure_memory: list[dict], max_items: int) -> list[dict]`
   - Selects and prioritizes relevant skill experience cards and cross-task failure/process lessons to place in `EXPERIENCE_CARDS.json`.
2. `diagnose_dev(self, mode: str, prompt: str, probe_summary: dict | None, parent_dev: list[dict] | None, attempt_history: list[dict]) -> dict`
   - Analyzes ONLY Dev-split trace summaries, scores, status/reasons, metrics, and cross-generation deltas (`attempt_history` holds prior Dev summaries + brief summaries of previous attempts in the same task, zero Val/Sealed data!) to produce a structured diagnostic report (`dict`, serialized JSON <= 16 KB) passed to the Brain as `observations/diagnosis.json`.
3. `compose_brief(self, mode: str, prompt: str, diagnosis: dict, selected_memory: list[dict], gen: int, max_gens: int, remaining_episodes: int) -> str`
   - Produces the additional diagnostic/strategy section (`str`, <= 4,000 chars, scrubbed of secrets/paths/privilege tokens) appended to the frozen base policy-generation instructions.
4. `plan_dev_verification(self, gen: int, dev_rows: list[dict], parent_dev_metrics: dict, remaining_episodes: int) -> dict`
   - Returns `{"repeat_seeds": list[int], "validate_now": bool, "reject_reason": str}` where `repeat_seeds` is a subset of `dev_seeds` (at most 2 extra repeat checks, paid out of the arm's SAME `max_sim_episodes_per_task` budget!). Allows an evolved improver to probe contact/replay stability on Dev before burning Val/promotion, or reject flaky candidates and feed instability back to `gen + 1`.
5. `rank_for_validation(self, trials: list[dict], parent_dev_metrics: dict) -> list[str]`
   - Returns ordered trial keys to prioritize for the frozen Val gate (if fallback validation is triggered).
6. `distill_outcome(self, outcome: str, mode: str, prompt: str, dev_history: list[dict], final_code: str | None, existing_memory: list[dict]) -> list[dict]`
   - Distills reusable physical/control/debugging lessons from BOTH promoted skills AND rolled-back failures into the arm's cross-task `failure_memory` (strictly scrubbed of task IDs, seeds, paths, and numeric scores; bounded size).

### 3.3 Baseline `U0` (`improver_u0.py`)
`U0` reproduces V14.1's exact learning behavior through the `Improver` API:
- `select_memory`: returns V14.1's default `skill_cards` (ignores `failure_memory`).
- `diagnose_dev`: returns `{}` (no structured trace forensics).
- `compose_brief`: returns `""` (exact V14.1 prompt template).
- `plan_dev_verification`: returns `{"repeat_seeds": [], "validate_now": True, "reject_reason": ""}` (single-trial Dev check, exact V14.1 behavior).
- `rank_for_validation`: ranks by `(full, mean)` (exact V14.1 order).
- `distill_outcome`: returns `existing_memory` unchanged (no failure-memory accumulation on rollbacks).

---

## 4. Frozen Autonomous Meta-Evolver `M` (`U0 → U1`)

After `V15 FREEZE_SHA256` is locked (BEFORE `U1` exists and BEFORE touching any of the 4 unseen tasks):

1. **Archive Export (`meta_archive.py`)**:
   - Reads ONLY V14.1's historical archive (`logs/rsi-v14.1/curriculum_run/report.json`, `state.json`, and anonymized Dev/rollback/variance summaries of `BASKET-RECOVER-01`, `BOOK-EXTRACT-01`, `W-U01`, `CUP-BOUNCE-01`).
   - Packages a read-only `meta_evidence/` workspace containing:
     - `IMPROVER_API.md` (contract, limits, sandbox rules)
     - `improver_u0.py` (exact baseline `U0`)
     - `v14_1_archive_summary.json` (historical job outcomes, failure modes, replay variance, token/episode costs, and scrubbed Dev trace excerpts from V14.1 — **ZERO bytes from any V15 task!**).
2. **Autonomous Meta-Synthesis (`meta_evolver.py`)**:
   - Invokes Codex (`gpt-6.3-astra`, `reasoning=high`, standard tier) inside `bwrap` clean-context isolation (zero access to repo or V15 tasks!).
   - Brainstorms and writes `candidate_improver.py` + `meta_rationale.md`.
   - Up to `max_meta_candidates = 3` attempts ONLY if a candidate fails the automated **Frozen Meta-Gate**:
     1. **AST & Sandbox Contract Check**: No forbidden imports/builtins, executes inside isolated subprocess, implements all 6 `Improver` methods cleanly.
     2. **Anti-Leakage & Canary Check**: Verifies no secrets/paths/task-IDs/scores leak in outputs, and confirms deterministic bounded outputs.
     3. **Offline V14.1 Replay Forensics Check**: Runs candidate `U1` against real archived V14.1 Dev traces (`BASKET-RECOVER-01`, `BOOK-EXTRACT-01`, `W-U01`, `CUP-BOUNCE-01`) and verifies non-empty structured diagnostics, non-trivial diff from `U0`, bounded latency (`< 500 ms` per call), and schema compliance.
   - First candidate passing the Frozen Meta-Gate (or highest-scoring contract/replay score if multiple run) is **automatically locked as `U1`** with its immutable SHA-256 (`u1_manifest.json`) + exact unified diff `u0_to_u1.diff`. **ZERO human editing or cherry-picking of `U1`!**

---

## 5. Paired Blind Head-to-Head Experiment (`U0` vs `U1`)

### 5.1 Strictly Unseen Atomic Task Suite $B$ (4 RUABench Capability Axes)
1. **`LID-PROP-01`** (`precise_execution`)
2. **`CUP-SEARCH-01`** (`target_selection`)
3. **`COLD-RETRIEVE-01`** (`reactive_control`)
4. **`W-U08`** (`motion_prediction`)

*(None of these 4 tasks have ever been run, tuned, or inspected in V10–V14.1.)*

### 5.2 Paired Execution Protocol (`paired.py`)
- Both arms (`arm_u0` and `arm_u1`) start from `skill_library/v15_k4_snapshot/`.
- Each arm maintains its own completely isolated directory (`arm_u0/` vs `arm_u1/`), snapshots (`K4 → K5..`), `failure_memory.json`, `state.json`, and `audit_chain.jsonl`.
- Task execution is **paired per task** (`for task in B: run arm_u0 on task; run arm_u1 on task`) so environmental/network conditions are tightly matched and paired progress is observable checkpoint-by-checkpoint.
- After all 4 tasks finish in both arms, run **one-shot cold-start read-only Sealed `[8, 9, 10]` adjudication + Live Legacy Regression (`Dev seeds 0, 1` on `W-U12`, `C-TR-01`, and promoted skills)** identically on both arms.

### 5.3 Primary & Secondary Recursive Gain Metrics $R(B) = \Delta(U_1, B) - \Delta(U_0, B)$
1. **Primary Effectiveness Gain**:
   - Sealed `[8, 9, 10]` Full Success Count & Mean Score across all 4 unseen tasks (12 sealed episodes per arm) — both per-task child snapshot AND final arm snapshot.
   - Independent Val `[6, 7]` Promotion Rate & Mean Score.
2. **Stability & Anti-Forgetting Gain**:
   - Legacy Regression Failures (`0` target).
   - Child-to-Final Sealed Replay Retention (measuring whether `U1` mitigates contact replay variance!).
3. **Sample & Compute Efficiency Gain**:
   - Generations, Sim Episodes, Tokens, and Wall Time per promoted task (and per full sealed success).
4. **Causal Traceability**:
   - Exact unified diff `U0 → U1`, per-task `U1` diagnostic & stability-repeat logs, and cross-task `failure_memory` evolution trace.
5. **Brutal Honesty**:
   - If $R(B) > 0$, report exact effect size and causal diff; if $R(B) \approx 0$ or $R(B) < 0$, report the negative result verbatim with full diagnostic breakdown!
