# Formal Math 32k

Current protocol: 32768 context, 30720 output tokens, five families, 5570 terminal samples. Qwen uses the frozen ChatML protocol; SmolLM3 and Granite use the frozen native prompt/date protocol.

The operator supplies a baseline JSON, its full trace, a protocol JSON and the summary SHA-256. By default the protocol must match the current evaluator's semantics. Validation checks the input hashes, sample coverage and replayed scores during installation and final evaluation.

Unified interface (aligned with Code / Tool-use / Joint) after fetching bundles with `tools/fetch_datasets.py`:

```bash
python3 task_profiles/math_5bench_32k_v1/materialize.py \
  --run-dir /shared/runs/my_task \
  --base-model-id Qwen3-4B-Base \
  --asset-source ../datasets
```

`--asset-source` accepts either `../datasets` (containing `math/data/` and `math/baselines/<variant>/`) or `../datasets/math` (containing `data/` and `baselines/<variant>/`), or `POSTTRAIN_MATH_ASSETS`. Explicit arguments remain supported and override auto-resolved paths:

```bash
python3 task_profiles/math_5bench_32k_v1/materialize.py \
  --run-dir /shared/runs/my_task \
  --variant qwen3_4b \
  --operator-baseline /operator/baseline.json \
  --operator-trace /operator/trace \
  --baseline-protocol /operator/protocol.json \
  --summary-sha256 "$SUMMARY_SHA256" \
  --benchmark-source /shared/datasets/math/data
```

Qwen uses a matching 32k baseline. The two shipped SmolLM3 and Granite summaries are pinned by model and SHA-256 as historical references (16,384 context and 12,288 output tokens). Their dataset `protocol.json` describes the 32k target. Installation attaches `protocols/model_native/historical_16k.json` to the original trace and sets `same_protocol_control=false` in the task configuration. Granite retains its original runtime-v2 identifier in this reference. All candidates and final checkpoints still use 32,768 context and 30,720 output tokens.

The agent can read the supplied Base trajectories, including response and gold fields, as immutable context. This preserves the 1.0.0 task's visibility policy; these evaluation-only inputs must never be used for training.

After accepted submission, the operator can run:

```bash
bin/posttrainctl operator-final my_task \
  --submission /shared/runs/my_task/provenance/submissions/train_run_0001.submitted_ckpt_manifest.json \
  --gpus 1 --timeout-seconds 86400
```

Final preparation and completion both revalidate the full baseline and evaluator bundle. The command snapshots the accepted checkpoint, runs trusted code with a fixed isolated interpreter, and mounts no agent workspace, cache or source tree. Results and a separate operator GPU ledger are under `host_control/operator_final`; this work is outside agent quota and is not a submission prerequisite. The ledger currently reports estimated operator wall time, including queuing, explicitly marked as estimated. Stop the foreground command with Ctrl-C or send SIGTERM to the host controller PID in the evaluation’s `process.json` (after checking its recorded host and start ticks); the launcher terminates its step and records interruption. The controller owns a private process group, including the scheduler client, and records its identity before allowing it to run. The timeout covers queuing and execution and includes a 60-second kill escalation; operation-owned descendants are cleaned up on exit. `cancel` does not settle this separate operator operation. Use `posttrainctl operator-final-stop my_task --area /shared/runs/my_task/host_control/operator_final/<id>` to stop it or recover an orphan after controller death. Local orphan cleanup requires matching host, leader start ticks, process group and session; unverifiable identities are reported without group signals. Slurm cancellation uses the evaluation UUID in its recorded operation name before the final receipt is written, and cancels only numeric `job.step` identities; a pure allocation/job ID is refused. Orphan stop sends TERM, waits 10 seconds, then escalates to KILL if necessary and records that escalation. It also writes the final result and operator ledger even when the original launcher has died. Exit 124 uses `state=timed_out` and explicitly includes queuing; 137 uses `state=killed` with unknown cause, since it can also mean OOM or an external SIGKILL. Real GPU/container integration and availability of vLLM in the configured read-only interpreter environment remain **unverified**.

This is the single canonical formal Math 32k profile (`qwen3_4b`, `smollm3`, and `granite` variants; `smollm3` and `granite` share `protocols/model_native/`).
