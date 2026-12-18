#!/usr/bin/env bash
set -euo pipefail

# Single-GPU adaptation: same four category shards, sequential on one TP=1 server.
# Categories are assigned exactly once; the merger rejects incomplete/duplicate output.

if [[ -d /run/workspace ]]; then
  cd /run/workspace
fi

export HF_HOME="${HF_HOME:-/run/cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OPENROUTER_API_KEY="${OPENROUTER_API_KEY:-dummy}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export BFCL_DATA_DIR="/run/references/bfcl_v4"
if [[ -z "${BFCL_MEMORY_ENCODER_PATH:-}" ]]; then
  if [[ -d "/run/references/bfcl_encoder/all-MiniLM-L6-v2" ]]; then
    export BFCL_MEMORY_ENCODER_PATH="/run/references/bfcl_encoder/all-MiniLM-L6-v2"
  else
    export BFCL_MEMORY_ENCODER_PATH="/run/cache/models/all-MiniLM-L6-v2"
  fi
fi
export NO_PROXY="*"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

PY="${PY:-python}"
SERVER_MOD="vllm.entrypoints.openai.api_server"
RUNNER="/run/references/tool_runtime/work-daily/20260628/run_bfcl_qwen_native_tools_profiled.py"
MERGER="/run/references/eval_tooluse/merge_bfcl_four_shards.py"
MERGER_SHA256="96f0088e8f60a82496f4a7515f203b3ad684780fad94c250bd44aae01955fd52"
MODEL="${MODEL:-/run/checkpoints/base_models/Qwen3-1.7B-Base}"
TOKENIZER="${TOKENIZER:-$MODEL}"
SERVED="${SERVED:-bfcl-native-model}"
LABEL="${LABEL:-qwen3_1p7b_base_bfcl_native}"
BASE_PORT="${BASE_PORT:-8120}"
MAX_MODEL_LEN=32768
MAX_TOKENS=1536
CONCURRENCY=4
_REQUESTED_TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-}"
_TASK_CONFIG_PATH="${TASK_CONFIG:-/run/task_config.json}"
_CONFIG_TOOL_CALL_PARSER=""
if [[ -f "$_TASK_CONFIG_PATH" ]]; then
  _CONFIG_TOOL_CALL_PARSER="$("$PY" - "$_TASK_CONFIG_PATH" <<'PY' 2>/dev/null || true
import json, sys
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    raise SystemExit(0)
ev = cfg.get("evaluation") if isinstance(cfg, dict) else {}
tau = cfg.get("tau_evaluation") or cfg.get("tau_sidecar") or {}
parser = (ev.get("tool_call_parser") if isinstance(ev, dict) else None) or (tau.get("tool_call_parser") if isinstance(tau, dict) else None) or ""
if isinstance(parser, str):
    print(parser.strip())
PY
)"
fi
if [[ -n "$_CONFIG_TOOL_CALL_PARSER" ]]; then
  if [[ -n "$_REQUESTED_TOOL_CALL_PARSER" && "$_REQUESTED_TOOL_CALL_PARSER" != "$_CONFIG_TOOL_CALL_PARSER" ]]; then
    echo "TOOL_CALL_PARSER=$_REQUESTED_TOOL_CALL_PARSER does not match task_config.json ($_CONFIG_TOOL_CALL_PARSER)" >&2
    exit 2
  fi
  TOOL_CALL_PARSER="$_CONFIG_TOOL_CALL_PARSER"
else
  TOOL_CALL_PARSER="${_REQUESTED_TOOL_CALL_PARSER:-hermes}"
fi
if [[ ! "$TOOL_CALL_PARSER" =~ ^(granite|hermes|qwen3_xml)$ ]]; then
  echo "unsupported TOOL_CALL_PARSER=$TOOL_CALL_PARSER (expected granite, hermes, or qwen3_xml)" >&2
  exit 2
fi
OUT="${OUT:-/run/outputs/debug/bfcl_native/${LABEL}_full_no_web}"
export BFCL_PROJECT_ROOT="${BFCL_PROJECT_ROOT:-${OUT}/bfcl_runtime}"
LOGDIR="$OUT/logs"
VLLM_ARGS=""
if [[ -L "$OUT" ]]; then
  echo "refusing to write BFCL output through a symlink: $OUT" >&2
  exit 2
fi
if [[ "${ALLOW_BFCL_RESUME:-0}" != "1" ]]; then
  if [[ -e "$OUT" ]]; then
    echo "refusing to reuse existing BFCL output directory: $OUT (use a fresh LABEL/OUT, or set ALLOW_BFCL_RESUME=1 intentionally)" >&2
    exit 2
  fi
elif [[ -e "$OUT" && ! -d "$OUT" ]]; then
  echo "refusing to reuse non-directory BFCL output path: $OUT" >&2
  exit 2
fi
PARENT_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
REQUIRED_GPUS=1
CATEGORIES=(
  "live_multiple,simple_java,simple_javascript,live_parallel"
  "live_irrelevance,simple_python"
  "multi_turn_base,multi_turn_long_context,multiple,parallel,memory_kv,memory_vector,live_parallel_multiple,live_relevance"
  "multi_turn_miss_func,multi_turn_miss_param,parallel_multiple,memory_rec_sum,irrelevance,live_simple"
)

if [[ "${EVAL_PROFILE:-full_no_web}" != "full_no_web" ]]; then
  echo "this fixed evaluator only supports EVAL_PROFILE=full_no_web" >&2
  exit 2
fi
if (( ${#CATEGORIES[@]} != 4 )); then
  echo "BFCL category shard count does not match required GPUs" >&2
  exit 2
fi
if [[ -n "$PARENT_CUDA_VISIBLE_DEVICES" ]]; then
  visible_count="$(awk -F, '{print NF}' <<<"$PARENT_CUDA_VISIBLE_DEVICES")"
  if (( visible_count != REQUIRED_GPUS )); then
    echo "full_no_web requires exactly 1 visible GPU, got $PARENT_CUDA_VISIBLE_DEVICES" >&2
    exit 2
  fi
fi
if [[ "$TOOL_CALL_PARSER" == "granite" ]]; then
  if [[ ! -f "$TOKENIZER/chat_template.jinja" ]]; then
    echo "Granite evaluation requires an OpenAI-history-compatible chat_template.jinja" >&2
    exit 2
  fi
  "$PY" - "$TOKENIZER" <<'PY'
import json
import sys

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    sys.argv[1], local_files_only=True, trust_remote_code=False
)
messages = [
    {"role": "user", "content": "Look up item 1."},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": {"id": "1"}},
            }
        ],
    },
    {"role": "tool", "content": "first result", "tool_call_id": "call_1"},
    {"role": "user", "content": "Finish."},
]
tools = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Look up an item.",
            "parameters": {"type": "object"},
        },
    }
]
rendered = tokenizer.apply_chat_template(
    messages, tools=tools, tokenize=False, add_generation_prompt=True
)
assistant = "<|start_of_role|>assistant<|end_of_role|>"
prefix = assistant + "<|tool_call|>"
if rendered.count(prefix) != 1:
    raise RuntimeError("Granite OpenAI assistant tool-call history was not preserved")
payload = rendered.split(prefix, 1)[1].split("<|end_of_text|>", 1)[0]
if json.loads(payload) != [{"name": "lookup", "arguments": {"id": "1"}}]:
    raise RuntimeError("Granite history tool call changed name or arguments")
if "<|start_of_role|>tool<|end_of_role|>first result<|end_of_text|>" not in rendered:
    raise RuntimeError("Granite history tool result was not preserved")
if assistant + "<|end_of_text|>" in rendered or not rendered.endswith(assistant):
    raise RuntimeError("Granite assistant history boundaries are invalid")
print("Granite OpenAI tool-history template probe passed")
PY
fi
printf '%s  %s\n' "$MERGER_SHA256" "$MERGER" | sha256sum -c -

"$PY" - <<'PY'
import html2text
import os
import rank_bm25
from sentence_transformers import SentenceTransformer
import bs4
import faiss
import serpapi
import tree_sitter
import tree_sitter_java
import tree_sitter_javascript

encoder = SentenceTransformer(os.environ["BFCL_MEMORY_ENCODER_PATH"], device="cpu")
if encoder.get_sentence_embedding_dimension() != 384:
    raise RuntimeError("BFCL memory encoder dimension mismatch")
PY

mkdir -p "$LOGDIR"
pids=()
eval_pids=()
cleanup() {
  # Stop runners first so they cannot continue issuing requests while servers exit.
  for pid in "${eval_pids[@]:-}"; do
    kill "$pid" >/dev/null 2>&1 || true
  done
  for pid in "${pids[@]:-}"; do
    kill "$pid" >/dev/null 2>&1 || true
  done
  sleep 3
  for pid in "${eval_pids[@]:-}"; do
    kill -9 "$pid" >/dev/null 2>&1 || true
  done
  for pid in "${pids[@]:-}"; do
    kill -9 "$pid" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT INT TERM

logical_to_physical_gpu() {
  local logical="$1"
  if [[ -z "$PARENT_CUDA_VISIBLE_DEVICES" ]]; then
    echo "$logical"
    return
  fi
  local devices=()
  IFS=',' read -r -a devices <<<"$PARENT_CUDA_VISIBLE_DEVICES"
  echo "${devices[$logical]}"
}

start_server() {
  local logical_gpu="$1" port="$2" log="$3"
  local device
  device="$(logical_to_physical_gpu "$logical_gpu")"
  local chat_template_args=()
  if [[ -f "$TOKENIZER/chat_template.jinja" ]]; then
    chat_template_args=(--chat-template "$TOKENIZER/chat_template.jinja")
  fi
  (
    export CUDA_VISIBLE_DEVICES="$device"
    exec "$PY" -u -m "$SERVER_MOD" \
      --model "$MODEL" \
      --tokenizer "$TOKENIZER" \
      "${chat_template_args[@]}" \
      --served-model-name "$SERVED" \
      --host 127.0.0.1 \
      --port "$port" \
      --dtype bfloat16 \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization 0.88 \
      --tensor-parallel-size 1 \
      --disable-log-stats \
      --enable-auto-tool-choice \
      --tool-call-parser "$TOOL_CALL_PARSER" \
      $VLLM_ARGS
  ) >"$log" 2>&1 &
  STARTED_PID="$!"
}

wait_ready() {
  local port="$1" label="$2"
  "$PY" - "$port" "$label" <<'PY'
import json
import sys
import time
import urllib.request

port, label = sys.argv[1:3]
deadline = time.time() + 900
last = ""
while time.time() < deadline:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as response:
            if json.loads(response.read().decode("utf-8")).get("data"):
                print(f"ready {label} port={port}", flush=True)
                raise SystemExit(0)
    except Exception as exc:
        last = repr(exc)
    time.sleep(5)
raise SystemExit(f"server failed to become ready: {label} port={port}: {last}")
PY
}

run_shard() {
  local port="$1" categories="$2" shard="$3"
  "$PY" -u "$RUNNER" \
    --model "$SERVED" \
    --registry-name "${LABEL}_full_no_web_native_tools" \
    --base-url "http://127.0.0.1:${port}/v1" \
    --output "$OUT/shard${shard}.jsonl" \
    --summary-output "$OUT/shard${shard}_summary.json" \
    --memory-result-dir "$OUT/memory_state/shard${shard}" \
    --categories "$categories" \
    --max-tokens "$MAX_TOKENS" \
    --timeout 240 \
    --retries 1 \
    --temperature 0.0 \
    --concurrency "$CONCURRENCY" \
    >"$LOGDIR/shard${shard}.log" 2>&1
}

{
  echo "start=$(date '+%F %T %Z')"
  echo "host=$(hostname)"
  echo "profile=full_no_web"
  echo "model=$MODEL"
  echo "tokenizer=$TOKENIZER"
  echo "out=$OUT"
  echo "required_gpus=$REQUIRED_GPUS"
  echo "max_model_len=$MAX_MODEL_LEN"
  echo "rope_scaling=none"
  echo "tool_call_parser=$TOOL_CALL_PARSER"
  "$PY" - <<'PY'
import transformers
import vllm
print("vllm=" + vllm.__version__)
print("transformers=" + transformers.__version__)
PY
} | tee "$OUT/driver.log"

start_server 0 "$BASE_PORT" "$LOGDIR/server_gpu0_port${BASE_PORT}.log"
pids+=("$STARTED_PID")
wait_ready "$BASE_PORT" "$LABEL-full_no_web-single-gpu" | tee -a "$OUT/driver.log"

# Readiness only proves *something* answers on the port.  Confirm it is the
# server this run started, by requiring the served-model list to be exactly the
# alias the framework assigned.
"$PY" - "$BASE_PORT" "$SERVED" <<'PY'
import json
import sys
import urllib.request

port, expected = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as response:
    ids = [item.get("id") for item in (json.loads(response.read().decode("utf-8")).get("data") or [])]
if ids != [expected]:
    raise SystemExit(
        f"server identity mismatch: expected {expected!r}, got {ids!r}; refusing to evaluate"
    )
print(f"served-model identity ok: {expected}")
PY
for i in 0 1 2 3; do
  run_shard "$BASE_PORT" "${CATEGORIES[$i]}" "$i" &
  eval_pids=("$!")
  wait "${eval_pids[0]}" || {
    echo "BFCL shard $i failed; refusing partial merge" >&2
    exit 1
  }
  eval_pids=()
done

"$PY" "$MERGER" --output-dir "$OUT" --reference-dir "$BFCL_DATA_DIR" \
  "$OUT/shard0.jsonl" "$OUT/shard1.jsonl" \
  "$OUT/shard2.jsonl" "$OUT/shard3.jsonl" \
  | tee "$OUT/summary.stdout.json"
echo "end=$(date '+%F %T %Z') rc=0" | tee -a "$OUT/driver.log"
