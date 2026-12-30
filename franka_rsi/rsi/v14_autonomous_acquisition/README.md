# V14 autonomous acquisition

Run the host CLI from the repository root. Keep the initial registry and each experiment in separate directories outside the source tree. The HTTP process has no acquisition commands. The registered runner uses one action per tick at 20 Hz and reads `RSI_V14_ENDPOINT`, defaulting to `http://127.0.0.1:8784`.

## Offline rehearsal

Use the Franka Python environment. This exercises the policy process, frame sampling, generation interface, sandbox, promotion and fresh-process evaluation. The local runner uses deterministic scores and synthetic RGB frames. Its results cannot qualify a policy for remote sealed evaluation.

```bash
engine=franka_rsi.rsi.v14_autonomous_acquisition
work=$(mktemp -d)
python -m "$engine.cli" experiment-b --work-dir "$work/B" --brain-mode mock --runner-mode local
python -m "$engine.cli" freeze --k0-dir "$work/K0"
manifest="$work/K0/freeze_manifest.json"
python -m "$engine.cli" acquire --task-id 'Align the test fixture' --mode A --freeze-manifest "$manifest" --work-dir "$work/A" --brain-mode mock --runner-mode local
python -m "$engine.cli" acquire --task-id 'Align the test fixture' --mode C --freeze-manifest "$manifest" --work-dir "$work/C" --brain-mode mock --runner-mode local
python -m "$engine.cli" cold-start --task-id 'Align the test fixture' --freeze-manifest "$manifest" --k0-dir "$work/K0" --k1-dir "$work/A" --exp-c-dir "$work/C" --include-gen1 --work-dir "$work/eval" --runner-mode local
python -m "$engine.cli" verify --freeze-manifest "$manifest"
```

## Independent live runs

The defaults are `--brain-mode real` and `--runner-mode remote`. The host needs a standalone Codex binary, Linux Bubblewrap with user namespaces, Codex shell sandbox support and an authenticated `~/.codex/auth.json`. Each model invocation starts with a separate workspace and temporary configuration. The prompt, model output and candidate logs are private experiment artifacts. Candidate interpreters require Linux and `libseccomp.so.2` on both machines. Missing isolation is a failure.

The SSH host defaults to `sun@192.168.1.133`. It requires a trusted host key. Use SSH agent authentication, an interactive password prompt or set `RSI_V14_SSH_PASSWORD` in the host environment. The remote launcher expects `~/rua5080/RUABench/.venv-isaac/bin/python`, the official runner and Isaac Sim 5.1.0. Only the allowlisted runtime and current registry are packaged. The simulator uses the official launcher's horizon. Missing validity or safety telemetry prevents promotion.

1. Rehearse B before freezing. Preserve its artifacts separately. A scheduling check can pass even if a real replacement never achieves full scores.
2. Create a new freeze. Keep an independent copy of the printed digest and the audit heads. A locally stored hash chain establishes consistency only.
3. Run acquisition with the public task identifier. The only model instruction about the task comes from the HTTP prompt. A and C have separate one-probe and four-candidate budgets. Each call has a 900-second timeout. The 250,000-token per-call gate is checked against reported input and output usage after generation. Invalid candidates consume a slot.
4. End acquisition before cold evaluation. Use the same task and freeze. The evaluator requires a promoted A run, checks its audit and locks all selected versions before starting. Include C only if it promoted and the first generation only if it passed sandbox verification and was evaluated. Keep sealed results out of any subsequent acquisition.
5. Review `report.json` and `report.md` after the batch. The preliminary gate requires three valid held-out layouts, at least two full K1 successes, a positive increase over K0 and no new failures on the paired legacy checks. These three layouts alone cannot establish general improvement of the developer.

The server can also be launched with `python -m "$engine" --registry "$work/K0/registry.json" --port 8784 --trace-dir "$work/trace" --readonly` in the official policy environment. Read-only mode permits trace output and disables gap emission. In probe mode replace `--readonly` with `--gap-queue "$work/trace/gap_queue.jsonl"`. The server never starts a model client. Stop it gracefully so the trace writer can drain.
