# V15.2 structural heuristic search

U0 and H1 start from the same immutable K7. The frozen kernel owns screening,
simulation, promotion and adjudication. A heuristic sees anonymous cards,
Dev summaries and the preceding external-check bit. A novelty rejection
allows one more model call in the same generation. Both calls consume tokens.
The second screened draft proceeds without another retry.

Run from the project root with the Franka environment. Use new output
directories outside the snapshots. The evolution and paired commands below
use live services. The latter includes final adjudication.

```sh
franka_heuristic() { python -B -m franka_rsi.rsi.v15_2_heuristic_rsi "$@"; }
franka_heuristic freeze --out-manifest frozen/freeze_manifest.json
franka_heuristic verify-freeze --freeze-manifest frozen/freeze_manifest.json
franka_heuristic evolve-h1 --freeze-manifest frozen/freeze_manifest.json --out-dir evolved
franka_heuristic run-paired --freeze-manifest frozen/freeze_manifest.json --h1-manifest evolved/h1_manifest.json --work-dir pair
```

Repeat run-paired with identical arguments to resume. With those same arguments,
run-sealed requires both curricula complete and report reads adjudicated evidence.
Use --offline on paired commands for synthetic controls. Synthetic H1 locks
cannot enter a live pair. Each arm maintains its own journal, snapshots,
heuristic_trace.jsonl and memory. The paired JSON and Markdown reports give
H1 minus U0 gains against K7 and per-task parents.

## Per-arm budget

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
  "max_sim_episodes_per_task": 48,
  "max_total_sim_episodes": 240,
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
