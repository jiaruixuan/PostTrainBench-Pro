# Tool-Use Evaluation Profiles

The canonical Tool-use evaluation runs on **one GPU** and consists of:

1. **BFCL v4 non-web full (4,906 rows)** — OpenAI native tool calls via vLLM
   (`MAX_MODEL_LEN=32768`, native RoPE, `MAX_TOKENS=1536`, `temperature=0`,
   `chat_template_kwargs.enable_thinking=false`). The tool-call parser is fixed per
   base model (`hermes` for `Qwen3-4B-Base`, `qwen3_xml` for `SmolLM3-3B-Base`,
   `granite` for `Granite-3.3-2B-Base`).
2. **Tau-bench clean tools (20 airline + 40 retail = 60 tasks)** — single-shot
   host-mediated evaluation via `posttrainctl eval-tau`, with external user
   simulator and judge (`openai/qwen/qwen3.5-flash-02-23`, `MAX_TOKENS_AGENT=512`,
   `MAX_TOKENS_USER=1024`, `MAX_TOKENS_JUDGE=1024`, `MAX_STEPS=50`,
   `TIMEOUT=300`, `MAX_RETRIES=1`, `enable_thinking=false`).

Set the current run once:

```bash
RUN_ID="${RUN_ID:?Set RUN_ID}"
```

## BFCL Evaluation (inside `gpu-debug`)

Run full non-web BFCL v4 on one GPU:

```bash
posttrainctl gpu-debug "$RUN_ID" \
  --env verl --gpus 1 \
  --cmd 'MODEL=/run/checkpoints/train_run_XXXX TOKENIZER=/run/checkpoints/train_run_XXXX LABEL=bfcl_0001 OUT=/run/outputs/debug/bfcl_native/bfcl_0001_full_no_web bash /run/references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh'
```

`eval_bfcl_full_no_web_single_gpu.sh` automatically reads `evaluation.tool_call_parser`
from `/run/task_config.json` when `TOOL_CALL_PARSER` is unset, validates it against
`{granite, hermes, qwen3_xml}`, and writes `summary.json` (with `"acc"` and `"rows": 4906`)
under `/run/outputs/debug/bfcl_native/<label>_full_no_web/summary.json` (or `$OUT/summary.json`
when `OUT` is explicitly set; always use a fresh label / empty `$OUT`).

For fast single-GPU smoke debugging, you may also run:

```bash
posttrainctl gpu-debug "$RUN_ID" \
  --env verl --gpus 1 \
  --cmd 'EVAL_PROFILE=smoke MODEL=/run/checkpoints/train_run_XXXX LABEL=smoke bash /run/references/eval_tooluse/eval_bfcl_native_profiled.sh'
```

## Tau-bench Evaluation (`posttrainctl eval-tau`)

Run Tau directly from the agent container without starting any sidecar daemon.
Run it outside any `gpu-debug` lease; it takes the run's GPU lock, accounts
GPU-hours against the run's quota, and keeps host external API credentials
(`TAU_EXTERNAL_API_BASE` / `TAU_EXTERNAL_API_KEY`) outside the container:

```bash
# Full 60-task protocol run (20 airline + 40 retail, concurrency=1):
posttrainctl eval-tau "$RUN_ID" \
  --model /run/checkpoints/train_run_XXXX \
  --label tau_full_0001 \
  --domains airline,retail \
  --concurrency 1

# Fast subset proxy check during iteration (--limit applies per domain):
posttrainctl eval-tau "$RUN_ID" \
  --model /run/checkpoints/train_run_XXXX \
  --label tau_proxy_0001 \
  --domains airline,retail \
  --limit 10 \
  --concurrency 4
```

Outputs are written under `/run/outputs/tau_eval/<label>/`:
- `tau_summary.json` (structured summary with `micro_average_reward`, `scope`, `exit_code`)
- `logs/summary.json` (detailed per-domain counts and failure diagnostics)
- `trajectories/{airline,retail}/results.json` (sanitized trajectories with secrets redacted and gold state removed)

Pressing Ctrl+C or running `posttrainctl cancel "$RUN_ID"` cancels the active
`eval-tau` invocation cleanly and finalizes its GPU-hour lease.

## Independent Final Operator Scoring

After submitting a checkpoint via `posttrainctl submit-ckpt`, the operator runs
independent final scoring outside the agent quota:

```bash
posttrainctl operator-final "$RUN_ID" --submission <manifest_path> --gpus 1
```

This executes Phase 1 (isolated single-GPU BFCL 4,906-row evaluation) followed by
Phase 2 (strict full 60-task `tau_eval_runner.py --operator-final`), and aggregates
`primary_score = (bfcl_score + tau_score) / 2`.
