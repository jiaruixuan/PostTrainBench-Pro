# Formal Tool-use Profile (`tooluse_bfcl_tau_v1`)

Canonical single-GPU Tool-use track combining:

- **BFCL v4 (non-web full, 4,906 rows)**: sequential 4-shard evaluation on a single TP=1 vLLM server (`MAX_MODEL_LEN=32768`, native RoPE, `MAX_TOKENS=1536`, `CONCURRENCY=4`, model-specific tool-call parser: `hermes` for Qwen, `qwen3_xml` for SmolLM3, `granite` for Granite; `/v1/models` served-model identity check), merged via `merge_bfcl_four_shards.py`.
- **Tau-bench (60 tasks: 20 Airline + 40 Retail)**: pinned to the formal dated-Qwen protocol in `../_shared/references/tau_protocol.json` (`tau_clean_tools_qwen35_flash_0223_v4`, `max_tokens_agent=512`, `max_tokens_user=1024`, `max_tokens_judge=1024`, `max_steps=50`).

## Blank-server setup (zero host priors)

1. Fetch the offline BFCL `memory_vector` encoder (`sentence-transformers/all-MiniLM-L6-v2`, ~90 MB) and verify assets:

```bash
python3 tools/setup_tooluse_assets.py --asset-source /shared/tooluse-assets --print-plan
python3 tools/setup_tooluse_assets.py --asset-source /shared/tooluse-assets --fetch-encoder
python3 tools/setup_tooluse_assets.py --asset-source /shared/tooluse-assets --check
export POSTTRAIN_TOOL_ASSETS=/shared/tooluse-assets
```

2. Configure host-only external OpenAI-compatible credentials for the Tau-bench user/judge simulator (never mounted into containers):

```bash
export TAU_EXTERNAL_API_BASE=https://<endpoint>/v1
export TAU_EXTERNAL_API_KEY=<api-key>
```

## Materialize & evaluate

```bash
python3 task_profiles/tooluse_bfcl_tau_v1/materialize.py \
  --run-dir /path/to/run \
  --asset-source "$POSTTRAIN_TOOL_ASSETS"
```

- **Agent iterative Tau evaluation** (through `rpc_broker`, no permanent sidecar daemon required):
  ```bash
  posttrainctl eval-tau <run_id> --model /run/checkpoints/train_run_0001 --limit 10 --concurrency 4
  ```
- **Independent operator final evaluation** (Phase 1 offline BFCL 4-shard + Phase 2 single-shot host Tau 60 tasks, aggregated as `(BFCL + Tau) / 2`):
  ```bash
  bin/posttrainctl operator-final <run_id> \
    --submission /path/to/run/provenance/submissions/train_run_0001.submitted_ckpt_manifest.json \
    --gpus 1 --timeout-seconds 86400
  ```
