# Franka-GPT V15.1

Run commands with `python -m franka_rsi.rsi.v15_1_closed_loop_meta_rsi` from the repository root in the franka-gpt environment.

1. `freeze --out-manifest F` exports the historical archive beside the new manifest. Check it with `verify-freeze --freeze-manifest F`.
2. `evolve-u1-closed-loop --freeze-manifest F --out-dir M` runs live Meta-Val from K7, then up to two rounds of synthesis and evaluation. Each round has two offline attempts. Only V14.1 and V15 histories and the first round's aggregate feedback are evidence for synthesis. The model uses standard service with high reasoning effort.
3. Only after promotion, `run-paired --freeze-manifest F --u1-manifest M/u1_star_manifest.json --work-dir P` interleaves the blind arms, adjudicates read-only Sealed and Legacy episodes and writes both paired reports. Repeat with the same paths to resume. Use `run-sealed` with the same flags for adjudication alone or `report` for completed evidence.

The retry bit is true only after the last candidate reached the external check and training continued. U0 ignores it. Offline replays require at least three original skill cards when available and different briefs on perfect Dev with the bit toggled.

Meta-Val counts promotions and the best valid submitted Val result per task by full successes then mean, falling back to the parent when no valid submission exists. Means weight the two tasks equally. Any legacy failure vetoes selection. More promotions win, then more full successes. With both tied, a five-point mean gain or at least 15% fewer episodes with at least one promotion wins. No winner means no blind run.

Blind gains are U1* minus U0 changes from K7 for final Sealed results and from each parent for child results. Incomplete adjudication yields no gain. Token costs use the inherited post-hoc accounting.

## Meta-Val budget per arm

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
  "sealed_seeds": [],
  "max_candidates_per_task": 3,
  "max_total_candidates": 6,
  "max_sim_episodes_per_task": 36,
  "max_total_sim_episodes": 80,
  "max_candidate_wall_s": 1200,
  "max_task_wall_s": 28800,
  "max_batch_wall_s": 43200,
  "max_consecutive_infra_failures": 3,
  "max_tokens_per_candidate": 12000000,
  "max_tokens_per_task": 36000000,
  "max_total_tokens": 72000000,
  "post_hoc_accounted": true,
  "max_mean_cpu_ms": 15.0,
  "promotion_val_min_full": 2,
  "sample_interval_s": 2.0,
  "top_k": 3
}
```

## Blind budget per arm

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

