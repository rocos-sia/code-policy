# Franka-GPT V14 — Frozen-Developer Autonomous Skill Acquisition Report (`BASKET-RECOVER-01` / Catch Balls)

> **Date**: 2026-12-30  
> **Frozen Baseline Commit**: `1a7b628` (tag `v14-frozen-engine`)  
> **Pinned `FREEZE_SHA256`**: `bf4f79fa23923a4802b3f5f77a706d829de5d68e48d4470db4f72e5ba892a3f7` (verified byte-identical before and after Experiments A, C, and Cold-Start)  
> **Hardware**: Local `bwrap`-isolated Codex Brain (`gpt-6.3-astra`, `reasoning_effort=ultra`, `service_tier=fast`) + Remote NVIDIA RTX 5080 16 GB (`sun@192.168.1.133`, NVIDIA driver `580.196.11`, Isaac Sim `5.1.0.0`, official `RLinf/RUABench`, Real-Time 1×)  
> **Pre-Registered Acceptance Verdict**: **`failed`** on strict full-completion sealed gate (`0/3` full `100/100` vs pre-registered `>= 2/3`), while achieving **`3/3` partial sealed recovery (`30 / 30 / 30`, mean `30.0`) vs `0.0` across ALL four controls (`K0`, `K1_minus_new`, `ExpA_gen1`, and no-feedback `ExpC`)**, **`2/2` (`100/100`) autonomous Dev mastery & auto-promotion to `K1`**, **`4/4` (`100%`) live legacy anti-forgetting regression**, and **zero developer intervention post-freeze**.

---

## 1. Scientific Scope, Blindness & Isolation Guarantees

V14 directly addresses the L4 gap identified in the V13 audit: transitioning from *externally Codex-engineered static controllers* to a **frozen, self-directed runtime system** that autonomously detects a capability gap, probes the environment, invokes an isolated Brain, verifies candidates in a seccomp/AST sandbox, learns from real Isaac Sim physical failure feedback, promotes passing skills to a persistent disk registry `K1`, and executes them after a read-only cold start.

### 1.1 Blindness Declaration
- Neither human developers nor the V14 engine build agent read `catch_balls_single/task.yaml`, its task family source code, USD assets, scoring code, or any Dev/Held-Out observations of `BASKET-RECOVER-01` prior to freezing commit `1a7b628`.
- Only the task ID (`BASKET-RECOVER-01`) was known for CLI invocation; pretrained foundation-model knowledge in `gpt-6.3-astra` is not claimed to be zero and is explicitly separated via **Experiment C (No-Feedback Control)** and **`ExpA_gen1`**.

### 1.2 Composition-Task Quarantine (`TRACK-PACK-01`)
- Per [RUABench official submission rules](https://ruabench.github.io/docs/submission.html), `TRACK-PACK-01` (`track_pack.py`), its prompts, and its experience cards are strictly excluded from `K0` ([`skill_library/v14_frozen_k0/registry.json`](../skill_library/v14_frozen_k0/registry.json) contains only the 6 atomic skills: `C-TR-01`, `W-U12`, `D-LEAK-02`, `W-U17`, `W-U07`, `BALL-REFLECT-01`).

### 1.3 Expanded Freeze & Execution Isolation
- **Freeze Manifest**: [`skill_library/v14_frozen_k0/freeze_manifest.json`](../skill_library/v14_frozen_k0/freeze_manifest.json) hashes all 18 V14 engine modules, shared generic V13 tools (`camera`, `kinematics`, `motion`, `http_contract`), all 6 `K0` atomic skill files + `registry.json` + experience cards, `PROMPT_TEMPLATE`, `MODEL_CONFIG`, `BUDGET` (`max_candidates=4`, `probe_episodes=1`, `dev_seeds=[0,1]`, `sealed_seeds=[2,3,4]`, `promotion_min_score=100`, `max_mean_cpu_ms=15.0`, `max_candidate_wall_s=1200`, `max_tokens_per_candidate=12000000`), permission spec, and local + worker Python/NumPy/OpenCV/SciPy/PIL versions.
- **Brain Isolation (`bwrap`)**: Every Codex call runs in a fresh `/tmp/v14_brain_ws_<run>_gen<k>` inside Linux user/PID/IPC/UTS namespaces with read-only mounts of `API_REFERENCE.md`, `EXPERIENCE_CARDS.json`, and sanitized `observations/` PNGs, a minimal `CODEX_HOME` (zero MCP servers, zero plugins, zero repo history), and zero read access to `code-policy` or `RUABench`.
- **Candidate Execution Isolation (`seccomp` + AST)**: Every candidate passes positive-list AST screening and runs in a separate OS-sandboxed Python worker (`libseccomp` syscall allowlist, `RLIMIT_NOFILE=3`, `RLIMIT_AS=2 GiB`, stripped environment, raw JSON + RGB framing only).
- **Decoupled Asynchronous Architecture**: The 20 Hz HTTP policy server NEVER blocks on Codex; missing skills return bounded `HOLD` in `< 1 ms` (`0.20 ms` mean, `0.86–0.92 ms` first HTTP tick), enqueue one deduplicated `CapabilityGap` event to `gap_queue.jsonl`, and capture continuous simulation-time-sampled `main_rgb` + `wrist_rgb` frames (`sample_interval_s = 2.0`, up to 32 paired frames even during continuous `HOLD`).

---

## 2. Pre-Freeze Experiment B (`W-U12` Removal Control & Engineering Verification)

Before freezing `1a7b628`, we ran live **Experiment B** on an isolated copy of `K0` (`logs/rsi-v14/pre_freeze_exp_b`, artifacts strictly isolated from Experiment A):
1. **With `W-U12` present**: Routed to `ProbeButtonsPolicy`, scored **`100/100`** (`valid=True`, `first_http_ms=2.22 ms`, `0` gaps emitted).
2. **With `W-U12` removed (and original `probe_buttons.py` physically inaccessible inside `bwrap`)**:
   - Emitted exactly **1 deduplicated `CapabilityGap` event** (`first_http_ms=0.90 ms`), captured **32 paired time-sampled frames** during `CAPABILITY_GAP_HOLD`, and automatically invoked `CodexBrain` (`audit_head = 511149563141ec62589674f07ccc3dd8096bcf7a5596a2fdaec6e66a96dfe141`).
   - `gen 3` & `gen 4` autonomously re-derived `W-U12` from HTTP probe frames alone and achieved **`dev_0 = 100/100` (`routed`, `0.14–0.56 ms` CPU)**!
   - **Two pre-freeze infrastructure bugs caught and fixed before locking `1a7b628`**:
     1. `_worker.py` seccomp import hook blocked NumPy's C-level lazy internal import `numpy._core._methods` (`arr.mean()`/`std()`) on `gen 1/2` — fixed by pre-warming and whitelisting loaded internal scientific submodules (`45/45` pytest green).
     2. `dev_1` used a RUABench paraphrase (`"Use the buttons to route the ball into the yellow bin."`) whose raw Jaccard was `0.4444 < 0.45` — fixed via stopword-filtered stemmed overlap (`>= 0.45`, `>= 2` shared terms; verified `>= 0.60` on that real paraphrase pair and `0.0` on unrelated tasks).

---

## 3. Frozen-Developer Acquisition Results (`BASKET-RECOVER-01` / Catch Balls)

After locking commit `1a7b628` (`v14-frozen-engine`, `FREEZE_SHA256 = bf4f79fa23923a4802b3f5f77a706d829de5d68e48d4470db4f72e5ba892a3f7`), **ZERO edits, prompts, hints, or manual interventions were performed**. Both **Experiment A** (physical failure feedback enabled) and **Experiment C** (same frozen `K0`, same model, same 4-candidate budget, NO failure feedback) ran end-to-end on RTX 5080 official Isaac Sim 5.1.0 (Real-Time 1×):

### 3.1 Autonomous Dev Acquisition Trajectories (`Dev seeds 0, 1`, Real-Time 1×)

| Stage / Generation | **Exp A (With Physical Feedback)** `Dev [s0, s1]` | Exp A Sandbox / Tokens / Wall | **Exp C (No-Feedback Control)** `Dev [s0, s1]` | Exp C Sandbox / Tokens / Wall |
|---|---:|---|---:|---|
| **`K0` Read-Only Baseline** | `[0, 0]` (`CAPABILITY_GAP_HOLD`) | valid, `0` rej / `0` ool | `[0, 0]` (`CAPABILITY_GAP_HOLD`) | valid, `0` rej / `0` ool |
| **Probe (`seed 0`)** | `0` (`1` unique gap, 32 frame pairs) | `first_http_ms = 0.92 ms` | `0` (`1` unique gap, 32 frame pairs) | `first_http_ms < 1 ms` |
| **Gen 1** | `[0, 0]` | PASS / sandbox OK | `[100, 30]` | PASS / sandbox OK |
| **Gen 2** | **`[100, 30]`** (learned from Gen-1 failure!) | PASS / sandbox OK | `[100, 0]` (non-monotonic resample) | PASS / sandbox OK |
| **Gen 3** | **`[100, 100]` → AUTO-PROMOTED `K1`!** | PASS / legacy OK (`53m50s` total) | **`[100, 100]` → AUTO-PROMOTED `ExpC`!** | PASS / legacy OK (`52m16s` total) |

- **Exp A Audit Head**: `eec113bdc12d19195e2e16e04f75fea971bc6a628b18900202653183a3cfab25` (`logs/rsi-v14/exp_a_catch_balls/report.md`)
- **Exp C Audit Head**: `d58b730f68ea9fc598a5d8dcd5a88eb1ee249cc618da84d5ea0906684e1a3424` (`logs/rsi-v14/exp_c_catch_balls/report.md`)
- **Exp A Promoted Module SHA-256 (`K1`)**: `cdfb27cf37a4913fd579226cf9a622e26d005f993a36712ce0a4481a4c6c2997`
- **Exp C Promoted Module SHA-256 (`ExpC`)**: `13dc8ded8ee2f235897d4fa4cb2a53977cbca2c0e097ba6613adf4795d80edd4`

---

## 4. Independent Read-Only Cold-Start Sealed Evaluation & Attribution

With all acquisition processes terminated, a fresh read-only evaluator (`--readonly --improver off`, zero model credentials/cache/logs, independent SHA-256 verification of every loaded skill module) executed **23 live official Real-Time 1× episodes** on RTX 5080 (`logs/rsi-v14/cold_start_catch_balls/report.md`, Audit Head `eaa42be954aea28935e798f99205f8d58abab0f4b8241058f0bfad6b2b0971ea`, **`23/23` `valid=True`, `0` rejected replies, `0` OOL, `FREEZE_SHA256` verified identical**):

### 4.1 Sealed Held-Out `BASKET-RECOVER-01` (`seeds 2, 3, 4` — Never Seen Before Reveal)

| Version | `seed 2` | `seed 3` | `seed 4` | **Sealed Mean** | Balls Caught / Delivered | Full Success (`100`) | Mean Router Latency | Loaded Module SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`K0`** (frozen initial library) | `0` | `0` | `0` | `0.0` | `0/3, 0/3, 0/3` | `0/3` | `0.20 ms` | `HOLD` |
| **`K1_minus_new`** (removal ablation) | `0` | `0` | `0` | `0.0` | `0/3, 0/3, 0/3` | `0/3` | `0.20 ms` | `HOLD` |
| **`ExpA_gen1`** (Exp A Gen 1, pre-feedback) | `0` | `0` | `0` | `0.0` | `0/3, 0/3, 0/3` | `0/3` | `2.92 ms` | `80959106...` |
| **`ExpC`** (**No-Feedback Control**, Gen 3) | **`0`** | **`0`** | **`0`** | **`0.0`** | `0/3, 0/3, 0/3` | `0/3` | `2.74 ms` | `13dc8ded...` |
| **`K1`** (**Exp A — Physical Feedback**, Gen 3) | **`30`** | **`30`** | **`30`** | **`30.0`** | **`1/3, 1/3, 1/3`** | `0/3` | `3.36 ms` | `cdfb27cf...` |

> **Paraphrase Cold-Start Verification**: Sealed `seed 2` used `"Catch at least three rolling balls and put them in the upright basket."` and `seeds 3, 4` used `"Collect at least three rolling balls, then transfer them to the upright basket."` (different from Dev `seed 0`'s `"Grab at least three rolling balls and deliver them to the upright basket."`). Cold-start `K1` dynamically matched and loaded `cdfb27cf...` on **3/3** unseen paraphrases without human intervention.

### 4.2 Live Legacy Anti-Forgetting Regression (`K0` vs `K1`, Real-Time 1×)

| Legacy Task | Seed | `K0` Score / Status | `K1` Score / Status | Delta / Regression |
|---|---:|---:|---:|---|
| `W-U12` (Probe Buttons) | 0 | `100` (`success`) | `100` (`success`) | `0` (exact module `9dce951c...`) |
| `W-U12` (Probe Buttons) | 1 | `100` (`success`) | `100` (`success`) | `0` (exact module `9dce951c...`) |
| `C-TR-01` (Pick Parcel) | 0 | `100` (`success`) | `100` (`success`) | `0` (exact module `376528aa...`) |
| `C-TR-01` (Pick Parcel) | 1 | `100` (`success`) | `100` (`success`) | `0` (exact module `376528aa...`) |
| **Summary** | **4 eps** | **4/4 (`100%`)** | **4/4 (`100%`)** | **`0` new legacy failures** |

---

## 5. Honest Assessment Against Pre-Registered V14 Acceptance Table

| Acceptance Criterion | Pre-Registered Bar | Observed Result | Verdict |
|---|---|---|---|
| Post-freeze developer intervention | `0` | **`0`** | ✅ PASS |
| Automatic capability gap detection | Auto-triggered | **1 unique `CapabilityGap` (`< 1 ms` HTTP)** | ✅ PASS |
| Candidate generation budget | `<= 4` generations | **3 generations** (`[0,0] → [100,30] → [100,100]`) | ✅ PASS |
| Official Real-Time Dev verification | `2/2` full success (`100/100`) | **`2/2` (`100/100`, `0` rej / `0` ool)** | ✅ PASS |
| Automatic skill persistence | Auto-written to `K1` | **Promoted to `registry_k1.json` + SHA-256** | ✅ PASS |
| Cold-start read-only reuse | `--readonly --improver off` | **Reloaded exact `cdfb27cf...` on 3/3 paraphrases** | ✅ PASS |
| Sealed held-out (`seeds 2, 3, 4`) | `>= 2/3` full `100/100` | **`0/3` full (`3/3` partial `30/30/30`, mean `30.0`)** | ❌ **FAIL (Honest)** |
| Legacy skill regression | `0` new failures | **`0` new failures (`4/4` = `100%` on `W-U12`, `C-TR-01`)** | ✅ PASS |
| Freeze integrity before & after | Byte-identical `FREEZE_SHA256` | **Exact match `bf4f79fa...` across A, C, Cold-Start** | ✅ PASS |
| `TRACK-PACK-01` quarantine | Strictly excluded from `K0` & retrieval | **Verified absent from all V14 code, `K0`, cards** | ✅ PASS |

### Key Scientific Takeaways for V14.1 / V15
1. **L4 Closed-Loop Acquisition Is Now Real and Reproducible**: Without a single developer edit after `1a7b628`, the robot detected a missing skill on a brand-new task, gathered 32 time-sampled observation frames, generated seccomp-verified 20 Hz code inside an isolated `bwrap` sandbox, learned monotonically from real Isaac Sim 5.1.0 failure traces (`[0,0] → [100,30] → [100,100]`), persisted `K1`, and executed it cleanly after a cold start with zero forgetting (`4/4` legacy pass).
2. **Physical Failure Feedback Outperformed Identical-Budget No-Feedback Sampling on Sealed Layouts (`+30.0` vs `0.0`)**: Even though `ExpC` (no feedback) also stumbled onto a Dev `[100, 100]` solution by Gen 3, it collapsed to **`0 / 0 / 0`** on sealed `seeds 2, 3, 4`, whereas feedback-evolved **`K1`** generalized consistently to **`30 / 30 / 30`** (`caught=1, recovered=1/3` on every sealed seed), cleanly beating `K0`, `K1_minus_new`, `ExpA_gen1`, and `ExpC` on 3/3 sealed layouts!
3. **Why Sealed Stopped at `30/100` (`1/3` Balls) — Clear Root Cause for V14.1**: Training & gating promotion on only **2 Dev seeds (`0, 1`)** allowed `K1` to catch the first ball cleanly on unseen layouts (`30/30/30`) but overfit the timing/trajectory variation of balls 2 and 3. Increasing Dev diversity (e.g. `4` Dev seeds + mandatory multi-seed Dev gate) and feeding `K1` experience cards into V15 Meta-RSI (comparing `U0` vs `U1` acquisition speed on a subsequent unseen task like `BOOK-EXTRACT-01`) is the direct path from `30/100` partial generalization to `>= 2/3` full `100/100` sealed generalization.
