# V15 frozen developer experiment

Both arms start at the same verified K4. Only the six methods in
`improver_u0.py` can evolve. The kernel pins the model to `gpt-6.3-astra`
with high reasoning effort and standard service. It inherits V14.1’s gate,
policy sandbox, snapshot publisher and one-shot evaluator.

## Offline verification

Run from the repository root in the Franka-GPT Python environment on Linux
with libseccomp and the original V14.1 curriculum archive available.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_v15_meta_rsi.py
ruff check --select E9,F franka_rsi/rsi/v15_meta_rsi tests/test_v15_meta_rsi.py
```

Tests use toy prompts, synthetic scoring and temporary manifests. The paired
fixture runs InMemoryRunner’s synthetic transport in process with a hold policy.
No model account, GPU or benchmark installation is needed for the tests.

## Protocol

The packaged `skill_library/v15_k4_snapshot` preserves all nine policy digests.
Its three acquired entries are experimental. The new registry changes the
snapshot digest. The manifest records the verified original digest and K0–K3
ancestry. To regenerate only when the package is absent, use
`python -m franka_rsi.rsi.v15_meta_rsi package-k4`.

Use a fresh experiment directory. The freeze command creates the historical
archive alongside its manifest. Retain the printed digests independently.
The archive contains sampled Dev traces and anonymized outcomes, costs and
aggregate replay changes. Only Dev projections enter the replay hooks.

```bash
engine=franka_rsi.rsi.v15_meta_rsi
run=logs/rsi-v15
freeze=$run/freeze_manifest.json
python -m "$engine" freeze --out-manifest "$freeze"
python -m "$engine" verify-freeze --freeze-manifest "$freeze"
```

The next commands use live services. Evolution requires bubblewrap and
authenticated local Codex. The paired experiment also requires V14’s trusted
SSH simulator setup. Evolution locks the first candidate that passes the
sandbox, canaries, deterministic replay and behavioral difference checks.
Three attempts are available across restarts. Keep the U1 directory intact.

```bash
python -m "$engine" evolve-u1 --freeze-manifest "$freeze" --out-dir "$run/u1"
args=(--freeze-manifest "$freeze" --u1-manifest "$run/u1/u1_manifest.json" --work-dir "$run/pair")
python -m "$engine" run-paired "${args[@]}"
python -m "$engine" run-sealed "${args[@]}"
python -m "$engine" report "${args[@]}"
```

Repeat `run-paired` to resume. It alternates U0 then U1 on each frozen task,
then adjudicates both arms automatically. The separate `run-sealed` command
resumes adjudication after both curricula finish. The report command rebuilds
completed reports without launching episodes. Pass `--offline` consistently
to all three commands for a synthetic rehearsal in a separate work directory.

## Accounting and interpretation

`freeze.DEFAULT_BUDGET` is the source of truth. The budget below includes
every simulator launch, including legacy checks, probes and Dev repeats.
Token accounting is post-hoc. Excess usage makes a candidate ineligible.
The two-full-success threshold stops search early. Promotion requires one
full Val success, a strict improvement in full count then mean, preserved
Dev mean, clean telemetry and no new legacy failure.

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
  "max_sim_episodes_per_task": 44,
  "max_total_sim_episodes": 220,
  "max_candidate_wall_s": 1200,
  "max_task_wall_s": 28800,
  "max_batch_wall_s": 43200,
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

A repeat with invalid telemetry, changed route or lower score disqualifies
that trial. Its evidence enters the next Dev history. Each arm journals the
hook input digest and decision, maintains its own failure memory and never
sends held-out scores to the developer. A zero-tick startup failure consumes
a launch. Completed policy trials are kept. Ambiguous Sealed episodes close
adjudication without a reroll.

`paired_report.json` and `paired_report.md` show signed U1 minus U0 gains.
Child scores use the parent as baseline, final scores use K4, and Val mean
uses the selected child minus its parent across all tasks. A rollback retains
the parent. Retention counts child successes replayed successfully on the same
seed in the final library, divided by child successes. Lower cost and fewer
regressions are better. Undefined ratios and incomplete paired gains are null.
The report includes the unified diff, rationale and per-arm decision evidence.
