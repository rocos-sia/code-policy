# V12 Meta-RSI on simulated Panda rail tasks

**The registered U2 comparison passed both improvement thresholds and the legacy gate.** Across 120 blind configurations, the five final incumbents averaged 47.33% strict success against 26.67% for U0. The paired difference was **+20.67 percentage points** (95% CI **+14.00 to +27.67**). U2 saved **2,152.66 billed steps** per configuration (95% CI **1,513.56 to 2,835.64**). Legacy dispatch had **zero regressions**. U2 still triggered a safety stop on **162/600** runs.

[Design](../logs/rsi-v12/local/manifest.json) · [Lineage](../logs/rsi-v12/local/lineage.json) · [Paired results](../logs/rsi-v12/local/sealed_results.csv) · [Full precision estimates](../logs/rsi-v12/local/effects.csv) · [Tool matrix](../logs/rsi-v12/local/tool_selection_matrix.csv) · [Legacy evidence](../logs/rsi-v12/local/old_skill_regression.json)

## One sealed evaluation

| Method | Strict | Unsafe | Mean billed | R_strict, pp [95% CI] | R_steps [95% CI] |
|---|---:|---:|---:|---:|---:|
| Frozen, no learning | 2/120 (1.67%) | 1/120 (0.83%) | 17,784.35 | −25.00 [−30.83, −19.17] | −2,360.28 [−2,808.90, −1,873.52] |
| Hand selector | 41/120 (34.17%) | 54/120 (45.00%) | 15,495.48 | +7.50 [+0.83, +14.17] | −71.42 [−592.61, +455.07] |
| U0 | 32/120 (26.67%) | 51/120 (42.50%) | 15,424.07 | 0 | 0 |
| U1 | 223/600 (37.17%) | 223/600 (37.17%) | 14,328.84 | +10.50 [+6.67, +14.50] | +1,095.23 [747.29, 1,473.01] |
| U2 | 284/600 (47.33%) | 162/600 (27.00%) | 13,271.41 | +20.67 [+14.00, +27.67] | +2,152.66 [1,513.56, 2,835.64] |

Each configuration shared the same scene, MuJoCo 3.3.6 engine, initial policy, knowledge, tools, noise streams and 18,000-step ceiling across 13 arms. Strict success required the initial or candidate policy and two validations of that policy to pass. Each required 61 consecutive steps with absolute error below 4 mm, speed below 5 mm/s and total contact force below 0.01 N. Validation used separate sensor noise and an additional 0.6 and 1.2 mm of travel. Any unsafe episode stopped the configuration. U2 recorded 161 force stops and one bounds stop. The 15 N stop threshold allowed sampled peaks up to 25.21 N in U2.

Failures cost the full budget. Successes cost all physics steps including probes, demonstrations and validations. Mean actual usage fell only from 10,598.02 to 10,502.91 steps. Most billed savings came from fewer failures. The [ledger](../logs/rsi-v12/local/budget.json) counts 21,168 episodes across 2,400 decisions, 22,289,256 physics steps including 520 teacher steps, plus 356,895 legacy steps.

R_strict subtracts U0 success from each arm's success. R_steps subtracts each arm's bill from U0's. The [bootstrap](../franka_rsi/rsi/v12_meta_rsi/statistics_v12.py) averaged the five incumbents per configuration, then resampled 30 configurations with replacement within each of four strata using the same multiplicities across all arms. The 10,000 draws used NumPy 2.2.6, seed 12012 and percentile limits at 2.5% and 97.5%. The intervals condition on these trained chains and strata. The 600 outcomes per generation represent 120 independent configurations.

## Where the gain came from

| Unseen combination | U0 strict /30 | U1 strict /150 | U2 strict /150 | U2 unsafe /150 | U2 first candidate I / R / E / none |
|---|---:|---:|---:|---:|---:|
| Offset slot and delay | 4 | 29 | 52 | 78 | 83 / 43 / 24 / 0 |
| Approach obstacle and friction peaks | 1 | 43 | 67 | 25 | 0 / 150 / 0 / 0 |
| Approach obstacle, slot, delay and spring | 2 | 23 | 35 | 53 | 31 / 106 / 8 / 5 |
| Delay and spring | 25 | 128 | 130 | 6 | 140 / 0 / 0 / 10 |

I denotes identification, R recovery and E residual evolution. Across matched chain–configuration pairs, U2 gained 135 strict solves and lost 11 against U0, including 10 losses on the delayed slot. U2 tried the positive vertical offset first in all 447 searches that reached recovery. U0 tried the first horizontal offset in all 95. In 149 of U2's 284 solves, multiple tools contributed retained improvements or the final solve. These are associations. The study did not isolate the causal effect of each change.

## What evolved

The [learner](../franka_rsi/rsi/v12_meta_rsi/learner.py) receives public telemetry and a bounded evaluation verdict. Only the host handles scenes, labels and generator seeds. A nine-feature Gaussian kernel weights progress, lag, drag, force peak, retreats, contact rank, final error, overshoot and sustained contact. Smoothed per-attempt wins, safety penalties, positive score changes leading to later strict wins and ordered tool pairs guide selection. The selector also learns recovery direction and lead-correction preferences. The residual exploration scale stayed effectively 1.7. The largest U2 validation margin was 0.182 N, applied only near observed Dev force violations.

U0 uses fixed priorities with attempt caps of 2/3/7/4/2 for code, identification, recovery, residual and teacher fits. Evolved selectors redistribute 18 slots with floors of 2/3/3/3/2. These are opportunities subject to the shared step ceiling, safety stops and teacher eligibility. All methods share the reset and retry rules. V12 uses the archived rail, policy grammar and tool primitives. Its U0 and blind combinations differ from V11, so absolute rates across studies are not directly comparable.

Each chain used 36 fresh Dev and 24 paired Promo configurations per round. Only Dev trajectories updated proposals. As in the archived V11 gate, promotion required no increase in unsafe count and either more strict solves or fewer billed steps at equal success. Rejected proposals retained the incumbent.

| Round–chain | Dev /36 | Promo strict /24 | Unsafe /24 | Promo billed steps | Decision | F3 strict, unsafe /120 |
|---|---:|---:|---:|---:|---|---:|
| 1–1 | 23 | 15→20 | 7→2 | 278446→198289 | Promote | 54, 44 |
| 1–2 | 24 | 13→16 | 6→4 | 314506→251523 | Promote | 56, 34 |
| 1–3 | 23 | 17→17 | 4→5 | 272336→255725 | Retain U0 | 32, 51 |
| 1–4 | 31 | 17→16 | 7→6 | 278188→280855 | Retain U0 | 32, 51 |
| 1–5 | 25 | 17→19 | 5→5 | 260849→211946 | Promote | 49, 43 |
| 2–1 | 27 | 18→19 | 4→2 | 214670→206689 | Promote | 60, 28 |
| 2–2 | 26 | 20→20 | 2→2 | 205289→205289 | Retain U1 | 56, 34 |
| 2–3 | 25 | 16→19 | 4→4 | 277091→217331 | Promote | 50, 40 |
| 2–4 | 20 | 17→20 | 5→4 | 272410→208279 | Promote | 60, 29 |
| 2–5 | 28 | 16→20 | 8→4 | 248125→212017 | Promote | 58, 31 |

Only chains 1 and 5 promoted twice. Their second updates added 6 and 9 net strict solves. Chains 3 and 4 first promoted in round two and contributed the other 46 of 61 net gains over U1. The secondary U2–U1 contrast was +10.17 pp [7.00, 13.50] and 1,057.43 billed steps saved [742.48, 1,391.39] using the same paired resamples. This supports improvement of a bounded search procedure on new combinations of familiar physics. It does not establish open-ended self-improvement or hardware safety.

## Freeze and independent checks

The [source freeze](../logs/rsi-v12/local/system_freeze.json) covered all nine V12 Python files before Dev. Its SHA-256 was `56d3be06974c10a1f2dce3c74b30cf5c8b4cb9c066c8b5843ba9c150f66ca204`. The host checked it around decisions, stages, unsealing and audit. The exclusive [global lock](../skill_library/v12/sealed_lock.json) bound pre-test ledgers, lineage and selectors before the random F3 seed draw. F3 ran once. The freeze relies on local checkpoints and Python interfaces, without external attestation or process isolation. The legacy gate passed 88/88 dispatch checks across eight distinct prior configurations and 11 deployments. It tests the retained slide, lever, drawer and interlock routes.

The audit, standalone recount and [2,694 checksums](../logs/rsi-v12/local/SHA256SUMS) passed. All 15 in-memory tamper cases were rejected. All 955 tests passed, including 23 V12 tests. Ruff E9/F passed and the tracked diff against `8703cdf` was empty. The following commands read the saved evidence and leave the seal intact.

```bash
export PATH="$HOME/miniconda3/envs/franka-gpt/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m franka_rsi.rsi.v12_meta_rsi audit
(cd logs/rsi-v12/local && sha256sum --quiet -c SHA256SUMS && python recount.py && python negative_controls.py)
git diff --exit-code 8703cdf
```
