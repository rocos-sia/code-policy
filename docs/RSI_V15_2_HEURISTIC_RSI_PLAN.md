# Franka-GPT V15.2 — Structural Heuristic-Search RUA & Meta-RSI (`U0` vs `H1`) Specification

> **Scientific Motivation (Directly Driven by V15 & V15.1 Empirical Evidence)**:  
> In V15 (`archive/v15`) and V15.1 (`archive/v15.1`), we discovered that injecting 1,200–2,000 characters of generic regex-inferred diagnostic prose into a strong multimodal coding brain (`gpt-6.3-astra`, `high`) causes **Prompt-Bloat Interference**, degrading performance below clean baseline `U0`.  
> V15.2 replaces verbose prompt lectures with **Structural Evolutionary Heuristic Search** synthesizing four frontier 2024–2026 mechanisms:
> 1. **DGM / MAP-Elites In-Task Policy Archive** (Sakana AI & UBC, 2025): Never mutate from a broken/regressed generation when a higher-scoring archived parent exists.
> 2. **EoH-S Complementary Parent Crossover** (`arXiv:2508.03815`, 2025): When another archived candidate strictly beats the primary parent on at least one Dev seed, mount it read-only as a complementary parent for crossover.
> 3. **ReEvo Contrastive Code-Diff Verbal Gradients** (NeurIPS 2024, `arXiv:2402.01145`): Provide a compact, grounded unified diff + per-seed Dev delta (`observations/contrast_diff.json`, ≤ 4 KB) between the primary parent and a contrasting archive member instead of generic text.
> 4. **ShinkaEvolve Zero-Sim-Cost Novelty Rejection** (`arXiv:2509.19349`, 2025): Reject near-duplicate candidate policies via normalized AST/code similarity BEFORE spending a single Isaac Sim episode (up to 1 novelty retry per generation, still charged to `max_tokens_per_task`).
>
> **Core Hypothesis**: Starting from identical immutable `K7` (12 atomic skills), identical `gpt-6.3-astra (high, standard tier)`, and identical hard episode/token budgets on 4 strictly blind official RUABench atomic tasks $B'$, does structural heuristic search **`H1`** (autonomously evolved within a strict `<= 300`-char anti-bloat cap) outperform linear single-chain **`U0`**?
>
> $$R_{\text{heuristic}}(B') = \Delta(H_1, B') - \Delta(U_0, B')$$

---

## 1. Strict Immutability, Blindness & Compliance Boundaries

1. **Zero Modifications to Archived Code/Freezes**:
   - NEVER touch `v10_ruabench/` through `v15_1_closed_loop_meta_rsi/`, nor `skill_library/v14_frozen_k0/`, `v14_1_frozen/`, `v14_1_k1_snapshot/`, `v15_frozen/`, `v15_k4_snapshot/`, `v15_evolved_u1/`, `v15_k7_snapshot/`, `v15_1_frozen/`, or `v15_1_meta_val_result/`.
   - All 4 archived freeze manifests (`V14`, `V14.1`, `V15`, `V15.1`) and `K7` MUST remain `ok=True`.
2. **Independent Package**:
   - All V15.2 code lives in `franka_rsi/rsi/v15_2_heuristic_rsi/` and tests in `tests/test_v15_2_heuristic_rsi.py`.
3. **Immutable Starting Snapshot (`K7`)**:
   - Both `arm_u0` and `arm_h1` start from [`skill_library/v15_k7_snapshot/`](../skill_library/v15_k7_snapshot) (`K7_SHA = 42c3d84af08fa96ed05005c2659b4d22998828a78b16d8887c35c91bd1b7b804`, 12 atomic skills, zero `TRACK-PACK-01`).
4. **Strictly Blind 4-Axis Official RUABench Suite $B'$**:
   - NEVER inspect, read, or probe the task implementations, YAMLs, or layouts of:
     1. `W-U02` (`precise_execution`)
     2. `W-U14` (`target_selection`)
     3. `F-DEV-01` (`reactive_control`)
     4. `TRACK-CLEAR-01` (`motion_prediction`)
   *(Updated in `v15.2-frozen-engine-r3` to 4 100% untouched tasks after the aborted r2 partial run exposed `WIND-SHIELD-01` / `DRAWER-DISPATCH-01` / `PANCAKE-FLIP-01` before hitting a `score=None` `TypeError`.)*
5. **Model & Service Tier Pinning (User Requirement)**:
   - `MODEL_CONFIG = {"model": "gpt-6.3-astra", "model_reasoning_effort": "high"}`
   - **Standard service tier ONLY** (NO `ultra`, NO `fast`/`priority`!).

---

## 2. Frozen Structural Search Kernel vs. Evolvable `HeuristicSearchPolicy` (`H`)

### 2.1 Frozen Kernel Primitives (Available to `H` via Sandboxed Decisions, Strictly Enforced)
- **In-Task Policy Archive**: After every generation `g`, the frozen kernel records an archive summary entry (Dev-only!):
  `{gen, sandbox_passed, dev_scores: {0, 1, 5}, dev_full, dev_mean, dev_valid, cpu_ms, ast_hash, code_lines, norm_tokens_fingerprint, external_checked, reject_reason}`.
  Zero Val scores, zero Val traces, zero Val reasons ever enter the archive!
- **Workspace Attachments (Read-Only inside `bwrap`)**:
  - For `U0`: exact V14.1/V15 workspace (only `observations/previous/` from `gen_{k-1}`, no archive attachments, no micro-signal).
  - For `H1` (when selected by `select_parents`):
    - `observations/previous/` points to `H1`'s chosen **`primary_gen`** (DGM best-parent recovery instead of broken `gen_{k-1}`!).
    - If `complement_gen` is selected (`complement_gen != primary_gen`): mounts its code + Dev score summary read-only at `observations/archive_complement/candidate_skill.py` & `summary.json` (EoH-S complementary crossover!).
    - If `contrast_gen` is selected (`contrast_gen != primary_gen`): computes and mounts a compact, bounded unified code diff + per-seed Dev score delta read-only at `observations/contrast_diff.json` (≤ 4,096 bytes, top ≤ 60 diff lines — ReEvo Short-Term Verbal Gradient!).
    - If `compose_micro_signal` returns non-empty text (hard-capped at **`<= 300` characters**!): appends that single concise directive to the prompt.
- **Zero-Sim-Cost Novelty Rejection (`ShinkaEvolve`)**:
  - Before launching Dev Isaac Sim episodes for a sandbox-passing candidate `gen_k`, the kernel computes normalized AST/token-line similarity against every previously evaluated archive candidate (passing purely structural stats: `max_similarity`, `min_diff_lines`, `exact_ast_duplicate`, `nearest_gen`, `external_retry`) to `H.check_novelty(...)`.
  - If `check_novelty` returns `{"accept": false, "reason": "..."}` (and `novelty_retries_used < 1` for this generation), the kernel **skips all Isaac Sim episodes** (`0` sim cost!) and re-invokes the Brain once for the same generation with the novelty rejection reason (still counted against `max_tokens_per_task` and `max_total_tokens` — zero free token cheat!).
- **Identical Hard Budgets per Arm (Single Source of Truth in `freeze.py`)**:
  - `dev_seeds = [0, 1, 5]`, `val_seeds = [6, 7]`, `sealed_seeds = [8, 9, 10]`
  - `max_candidates_per_task = 4` (plus at most `1` zero-sim novelty retry per gen, still capped by `max_tokens_per_task` and `max_total_tokens`)
  - `max_sim_episodes_per_task = 48`, `max_total_sim_episodes = 240`
  - `max_tokens_per_candidate = 12_000_000`, `max_tokens_per_task = 48_000_000`, `max_total_tokens = 120_000_000`
  - `max_candidate_wall_s = 1200`, `max_task_wall_s = 28800`, `max_batch_wall_s = 43200`
  - `max_consecutive_infra_failures = 3`, `max_mean_cpu_ms = 15.0`
  - Intermediate `_legacy`: full local routing check on all `K7` + newly promoted skills, live episodes on `legacy_tasks = ["W-U12", "C-TR-01"]` + newly promoted `val_promoted` skills; Final `run_sealed`: full cold-start read-only Sealed `[8, 9, 10]` + live legacy regression across ALL `legacy_tasks` + `K7` `deployable` + newly promoted skills!

### 2.2 Evolvable `HeuristicSearchPolicy` API (`class HeuristicPolicy`, Sandboxed)
Pure Python stdlib + `numpy`, isolated subprocess (`<= 2.5 s` replay / `5 s` hard timeout), zero fs/network/env/ruabench access, strict anti-leakage firewall:
1. `select_memory(self, prompt: str, skill_cards: list[dict], failure_memory: list[dict], max_items: int) -> list[dict]`
2. `select_parents(self, mode: str, archive: list[dict], external_retry: bool, gen: int, max_gens: int) -> dict`
   - Returns `{"primary_gen": int | None, "complement_gen": int | None, "contrast_gen": int | None, "strategy_tag": str}` (indices must exist in `archive` with `sandbox_passed == True`, or `None` when archive has no valid entries).
3. `check_novelty(self, candidate_stats: dict, archive: list[dict], external_retry: bool) -> dict`
   - Returns `{"accept": bool, "reason": str}` (`reason <= 240` chars).
4. `compose_micro_signal(self, mode: str, archive: list[dict], parent_selection: dict, external_retry: bool, gen: int, max_gens: int) -> str`
   - **Hard anti-bloat cap: `len <= 300` characters!** Concise structural search signal ONLY.
5. `rank_for_validation(self, trials: list[dict], parent_dev_metrics: dict) -> list[str]`
   - Permutation of trial keys for fallback Val selection.
6. `distill_memory(self, outcome: str, prompt: str, archive: list[dict], existing_memory: list[dict]) -> list[dict]`
   - Distills concise, text-only, number-free cross-task lessons (at most `12` entries, `<= 512` bytes each).

### 2.3 Baseline `U0` (`heuristic_u0.py`)
Reproduces exact V14.1/V15 linear single-chain behavior through the `HeuristicPolicy` API:
- `select_memory`: returns `skill_cards[:max_items]` unchanged.
- `select_parents`: always returns `primary_gen = last gen` (or `None`), `complement_gen = None`, `contrast_gen = None`, `strategy_tag = "linear"`.
- `check_novelty`: always returns `{"accept": True, "reason": ""}` (no novelty gate).
- `compose_micro_signal`: always returns `""` (zero extra prompt text).
- `rank_for_validation`: ranks by `(full, mean)`.
- `distill_memory`: returns `existing_memory` unchanged.

---

## 3. Frozen Autonomous Meta-Evolver `M` (`U0 → H1`)

Reads ONLY the scrubbed historical archive `v15_2_archive_summary.json` (combining V14.1 + V15 + V15.1 empirical evidence, explicitly documenting V15/V15.1's Prompt-Bloat Interference finding, zero V15.2 blind task info!), `HEURISTIC_API.md`, and `heuristic_u0.py`.

**Automated Frozen Heuristic Meta-Gate (`meta_gate`, up to `3` attempts, zero human editing)**:
1. AST safety + subprocess sandbox + anti-leakage canaries.
2. Non-trivial AST diff from `U0` + deterministic execution (`<= 2.5 s` per call).
3. **Anti-Bloat Cap**: `len(compose_micro_signal(...)) <= 300` on ALL fixtures.
4. **Skill-Card Conservation Floor**: retains `>= min(len(skill_cards), 5)` original `skill_cards` on ALL fixtures.
5. **DGM Best-Parent Recovery Test**: On a fixture where `gen_1` scored `[100, 80, 40]` and `gen_2` failed sandbox (`sandbox_passed=False`) or regressed to `[0, 10, 0]`, `select_parents` MUST choose `primary_gen == 1` (not broken `gen_2`!).
6. **EoH-S Complementarity & ReEvo Contrast Test**: On a fixture where `gen_1` scored `[100, 0, 100]` and `gen_2` scored `[0, 100, 20]`, `select_parents` MUST select `primary_gen == 1` and `complement_gen == 2` (or `contrast_gen == 2`)!
7. **ShinkaEvolve Novelty Rejection Test**: On a fixture with `external_retry=True` and `exact_ast_duplicate=True` (or `max_similarity=0.99`, `min_diff_lines=2`), `check_novelty` MUST return `accept == False` with a non-empty reason; on a genuinely novel candidate (`max_similarity=0.55`, `min_diff_lines=95`), `check_novelty` MUST return `accept == True`!

First passing candidate is automatically locked as **`H1`** (`h1_manifest.json` + `heuristic_h1.py` + `u0_to_h1.diff` + `meta_rationale.md`).

---

## 4. Strictly Blind Paired Head-to-Head Evaluation on $B'$ (`U0` vs `H1`)

- Start both `arm_u0` and `arm_h1` from immutable `K7` ([`skill_library/v15_k7_snapshot/`](../skill_library/v15_k7_snapshot)).
- Run task-interleaved across all 4 unseen blind tasks (`W-U02`, `W-U14`, `F-DEV-01`, `TRACK-CLEAR-01`), followed by one-shot cold-start read-only Sealed `[8, 9, 10]` + Full Live Legacy Regression (`W-U12`, `C-TR-01`, all `K7` `deployable` skills, and all newly promoted skills).
- Report exact **$R_{\text{heuristic}}(B') = \Delta(H_1, B') - \Delta(U_0, B')$** plus full structural telemetry (how many times DGM recovered a prior parent, how many EoH-S complements and ReEvo contrast diffs were used, how many ShinkaEvolve novelty rejections saved Isaac Sim episodes, and exact prompt-length audit proving zero prompt bloat!).
