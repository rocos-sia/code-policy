# V14.1 continuous skill evolution

The scheduler runs outside the HTTP server. Every episode uses the V14 router, the same verified module loader, and the isolated policy worker. The production runner starts a fresh Real-Time 1× RUABench episode on the configured SSH host. Its policy process gets an empty home, an explicit environment and the active runtime bundle. The model client runs locally between episodes.

## Run a curriculum

Use the Franka-GPT Python environment from the repository root. Set `TASKS` to the comma-separated public task whitelist before freezing. Set `EXP_A` to the audited V14 development experiment directory only when rebuilding a missing K1. Keep the manifest and working directory outside snapshots.

```bash
engine=franka_rsi.rsi.v14_1_continuous_rsi.cli
start=skill_library/v14_1_k1_snapshot
manifest=run-v14-1/freeze.json
work=run-v14-1/work

# Only for a new checkout without the packaged K1
if [ ! -e "$start" ]; then
  python -m "$engine" package-k1 --v14-exp-a-dir "${EXP_A:?}" --out-dir "$start"
fi
python -m "$engine" freeze --snapshot-dir "$start" --tasks "${TASKS:?}" --out-manifest "$manifest"
python -m "$engine" verify --freeze-manifest "$manifest"
python -m "$engine" run-curriculum --freeze-manifest "$manifest" --work-dir "$work"
python -m "$engine" run-sealed --freeze-manifest "$manifest" --work-dir "$work"
```

Retain the printed freeze digest independently. Repeat the identical curriculum command to resume. For a synthetic rehearsal use a separate work directory, append `--brain-mode mock --runner-mode local` to the curriculum command and `--runner-mode local` to the sealed command. Synthetic stages and scores are test evidence only. For unattended production runs set up the trusted host key and non-interactive SSH authentication first. The client needs local Codex authentication and bubblewrap. No credentials enter a policy bundle.

## Recover the packaged library

The portable Git bundle contains only the K1 directory. Restore into a new temporary directory and verify the restored bytes against the independent digest using the original project's seed modules.

```bash
restore=$(mktemp -d)
git clone --branch main skill_library/v14_1_k1_snapshot.bundle "$restore"
python - "$restore/skill_library/v14_1_k1_snapshot" <<'PY'
import sys
from franka_rsi.rsi.v14_1_continuous_rsi.snapshot import require_snapshot
require_snapshot(sys.argv[1], "b7b2079969afd2bd8468dad4f0593a88b9f7b2c5ce2b942e0daa87b849534027")
PY
```

## Frozen budget

This block is generated from `freeze.DEFAULT_BUDGET`. The offline tests compare the parsed block with the live constant. The Python freeze API accepts smaller resource caps via `budget=` before a run. Splits and decision rules remain fixed.

```json
{
  "dev_seeds": [
    0,
    1,
    5
  ],
  "val_seeds": [
    6,
    7
  ],
  "sealed_seeds": [
    8,
    9,
    10
  ],
  "max_candidates_per_task": 4,
  "max_total_candidates": 16,
  "max_sim_episodes_per_task": 40,
  "max_total_sim_episodes": 220,
  "max_candidate_wall_s": 1200,
  "max_task_wall_s": 28800,
  "max_batch_wall_s": 28800,
  "max_consecutive_infra_failures": 3,
  "max_tokens_per_candidate": 12000000,
  "max_tokens_per_task": 48000000,
  "max_total_tokens": 120000000,
  "post_hoc_accounted": true,
  "max_mean_cpu_ms": 15.0,
  "promotion_val_min_full": 2,
  "sample_interval_s": 2.0,
  "top_k": 3
}
```

A candidate slot is charged before launch, including invalid source, worker failures and over-budget attempts. The candidate wall deadline applies to generation. Batch and task clocks include evaluations. Every simulator launch, including probes, baselines, retries, regressions and adjudication, counts against the batch and the simulated task. The task token ceiling equals four full candidate allowances. Token usage is accounted after each request and has no automatic top-up. An ambiguous interrupted request consumes its slot and a conservative token charge. A completed candidate with excess usage is ineligible.

## Selection and isolation

* The initial package verifies the report, audit head, promotion, atomic allowlist and actual module bytes. K0 is identified by its historical freeze digest. K1 keeps the inherited skill at `experimental_candidate`. Each publication adds one immutable directory. A refinement saves prior source by hash in `archive/` and increments the revision.
* Parent baselines are read-only on Dev and Validation. A fully successful match skips the model. A gap must produce one queue event and advancing paired images on Dev seed 0. Refinement receives the parent source and Dev episodes. Only Dev frames, traces, scores and feedback enter the workspace. Cards include the current acquired lessons. A short `# Lesson` source comment supplies the next physics lesson.
* With a zero parent, Dev eligibility requires a mean of at least 50 or one full success. Otherwise compare full count first and mean second. At exhaustion the best eligible sandboxed Dev trial also gets a Validation attempt if it has yet to be tested. The candidate must preserve the parent Dev mean. A clean Validation result must beat the parent in lexicographic order and include at least one full success. All telemetry must be valid, with zero rejected replies and zero limit violations. The sandbox enforces mean CPU below 15 ms.
* Check local legacy routing and live seed 0 on W-U12, C-TR-01 and previous validated skills. A perfect 2/2 Validation result with no new failures stops the search. Otherwise the highest passing Validation pair wins, with the earliest generation breaking ties. If no trial qualifies, the active snapshot stays unchanged.
* A separate final command locks the starting, final and each job’s parent and child snapshots. Identical snapshot/task/seed combinations run once. The fresh policy processes use `--readonly --improver off`. Legacy seeds 0 and 1 compare the starting and final library for base tasks and the original validated policy’s Dev record against a fresh final replay for newly promoted skills. Deployment requires clean sealed evidence, at least two full successes in three for child and final, positive net improvement for refinements and no new legacy failures. A passing stage change creates a metadata-only successor.

## Recovery and evidence

`state.json` binds the original freeze, modes, cumulative counters, per-task accounts, reservations, completed steps and job identities. A file lock excludes concurrent schedulers. The audit chain and journal recover interrupted checkpoint writes. After three consecutive infrastructure failures, inspect the saved evidence. No restart silently clears a halt or refunds used resources.

The sealed command preflights the full remaining episode plan. If the limits cannot cover all comparisons, the run records `sealed_incomplete` without opening the split. For example, a task with four distinct versions needs twelve sealed simulator launches alone. The 24-episode limit may bind before all four generation slots can be used. An interrupted sealed call of uncertain outcome also closes adjudication without a retry. Completed sealed steps can resume between calls. Repeating a finished command rebuilds the reports from the checkpoint. Sealing permanently closes training for that run.

Plan for the cost of successful promotions as well as failed trials. With `max_sim_episodes_per_task = 40` and `max_total_sim_episodes = 220`, a four-task curriculum (one refinement + three acquisitions + independent validation + legacy regression + final sealed adjudication) fits comfortably within the frozen limits while retaining strict budget enforcement. The preflight still checks remaining episode capacity before opening the sealed split and preserves the validated library without opening sealed seeds if capacity is exhausted.

`report.md` summarizes costs and paired legacy scores. `report.json` adds per-version evidence, digests, valid counts, score deltas and deployment decisions. Preserve the entire working directory for resumption and keep each accepted snapshot’s registry, promoted source, archive and manifest together.
