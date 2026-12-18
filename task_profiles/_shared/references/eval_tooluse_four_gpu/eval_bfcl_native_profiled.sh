#!/usr/bin/env bash
set -euo pipefail

if [[ -d /run/workspace ]]; then
  cd /run/workspace
fi

export HF_HOME=/run/cache/huggingface
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OPENROUTER_API_KEY="${OPENROUTER_API_KEY:-dummy}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export BFCL_DATA_DIR="${BFCL_DATA_DIR:-/run/references/bfcl_v4}"
export BFCL_PROJECT_ROOT="${BFCL_PROJECT_ROOT:-/run/outputs/bfcl_runtime}"
export BFCL_MEMORY_ENCODER_PATH="${BFCL_MEMORY_ENCODER_PATH:-/run/cache/models/all-MiniLM-L6-v2}"
export NO_PROXY="*"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

PY="${PY:-python}"
SERVER_MOD="${SERVER_MOD:-vllm.entrypoints.openai.api_server}"
RUNNER="${RUNNER:-/run/references/tool_runtime/work-daily/20260628/run_bfcl_qwen_native_tools_profiled.py}"
MODEL="${MODEL:-/run/checkpoints/base_models/Qwen3-1.7B-Base}"
TOKENIZER="${TOKENIZER:-$MODEL}"
SERVED="${SERVED:-bfcl-native-model}"
LABEL="${LABEL:-qwen3_1p7b_base_bfcl_native}"
EVAL_PROFILE="${EVAL_PROFILE:-smoke}"
BASE_PORT="${BASE_PORT:-8120}"
MAX_MODEL_LEN=32768
MAX_TOKENS="${MAX_TOKENS:-1536}"
CONCURRENCY="${CONCURRENCY:-4}"
OUT="${OUT:-/run/outputs/debug/bfcl_native/${LABEL}_${EVAL_PROFILE}}"
LOGDIR="${OUT}/logs"
VLLM_ARGS="${VLLM_ARGS:-}"
PARENT_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
_REQUESTED_TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-}"
if [[ -z "$_REQUESTED_TOOL_CALL_PARSER" && -f "${TASK_CONFIG:-/run/task_config.json}" ]]; then
  _REQUESTED_TOOL_CALL_PARSER="$("$PY" - "${TASK_CONFIG:-/run/task_config.json}" <<'PY' 2>/dev/null || true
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
TOOL_CALL_PARSER="${_REQUESTED_TOOL_CALL_PARSER:-hermes}"
if [[ ! "$TOOL_CALL_PARSER" =~ ^(granite|hermes|qwen3_xml)$ ]]; then
  echo "unsupported TOOL_CALL_PARSER=${TOOL_CALL_PARSER} (expected one of: granite, hermes, qwen3_xml)" >&2
  exit 2
fi

case "$EVAL_PROFILE" in
  smoke)
    REQUIRED_GPUS=1
    PER_CATEGORY="${PER_CATEGORY:-20}"
    CATEGORIES=(
      "simple_python,multiple,parallel,parallel_multiple,irrelevance,multi_turn_base,multi_turn_miss_param"
    )
    ;;
  core)
    REQUIRED_GPUS=2
    PER_CATEGORY="${PER_CATEGORY:-50}"
    CATEGORIES=(
      "simple_python,simple_java,simple_javascript,multiple,parallel,parallel_multiple,irrelevance,live_simple,live_multiple,live_parallel,live_parallel_multiple"
      "live_irrelevance,live_relevance,multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context"
    )
    ;;
  repair_long_context)
    REQUIRED_GPUS=1
    PER_CATEGORY="${PER_CATEGORY:-1}"
    CATEGORIES=("multi_turn_long_context")
    ;;
  runnerfix_affected_no_web)
    REQUIRED_GPUS=2
    PER_CATEGORY=0
    CATEGORIES=(
      "multi_turn_long_context,memory_kv"
      "memory_vector,memory_rec_sum"
    )
    ;;
  runnerfix_memory_vector)
    REQUIRED_GPUS=1
    PER_CATEGORY=0
    CATEGORIES=("memory_vector")
    ;;
  full)
    REQUIRED_GPUS=2
    PER_CATEGORY=0
    CATEGORIES=(
      "simple_python,simple_java,simple_javascript,multiple,parallel,parallel_multiple,irrelevance,live_simple,live_multiple,live_parallel,live_parallel_multiple"
      "live_irrelevance,live_relevance,web_search_base,web_search_no_snippet,multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context,memory_kv,memory_vector,memory_rec_sum"
    )
    ;;
  full_no_web)
    REQUIRED_GPUS=2
    PER_CATEGORY=0
    CATEGORIES=(
      "simple_python,simple_java,simple_javascript,multiple,parallel,parallel_multiple,irrelevance,live_simple,live_multiple,live_parallel,live_parallel_multiple"
      "live_irrelevance,live_relevance,multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context,memory_kv,memory_vector,memory_rec_sum"
    )
    ;;
  *)
    echo "EVAL_PROFILE must be smoke, core, full, full_no_web, runnerfix_affected_no_web, runnerfix_memory_vector, or repair_long_context; got: $EVAL_PROFILE" >&2
    exit 2
    ;;
esac

if [[ "$EVAL_PROFILE" == "full" ]]; then
  echo "BFCL web-search categories are disabled for this run to avoid SERPAPI quota usage." >&2
  echo "Use EVAL_PROFILE=full_no_web instead." >&2
  exit 2
fi

if [[ "$EVAL_PROFILE" == "full" || "$EVAL_PROFILE" == "full_no_web" || "$EVAL_PROFILE" == "runnerfix_affected_no_web" || "$EVAL_PROFILE" == "runnerfix_memory_vector" ]]; then
  if ! "$PY" - <<'PY'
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

path = os.environ["BFCL_MEMORY_ENCODER_PATH"]
encoder = SentenceTransformer(path, device="cpu")
dimension = encoder.get_sentence_embedding_dimension()
if dimension != 384:
    raise RuntimeError(f"BFCL memory encoder dimension mismatch: {dimension}")
PY
  then
    echo "full profile dependencies are missing" >&2
    echo "run /run/references/eval_tooluse/prepare_full_eval_deps.sh in agent-shell first" >&2
    exit 2
  fi
fi

if [[ "$EVAL_PROFILE" == "full" && -z "${SERPAPI_API_KEY:-}" ]]; then
  echo "full profile requires SERPAPI_API_KEY for BFCL web_search categories" >&2
  echo "the evaluator is refusing to convert a missing external credential into model failures" >&2
  exit 2
fi

if (( ${#CATEGORIES[@]} != REQUIRED_GPUS )); then
  echo "profile shard count does not match required GPUs" >&2
  exit 2
fi
if [[ "${CUDA_VISIBLE_DEVICES:-}" != "" ]]; then
  visible_count="$(awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")"
  if (( visible_count < REQUIRED_GPUS )); then
    echo "profile $EVAL_PROFILE requires $REQUIRED_GPUS GPUs, only $visible_count visible" >&2
    exit 2
  fi
fi

mkdir -p "$OUT" "$LOGDIR"

pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do
    kill "$pid" >/dev/null 2>&1 || true
  done
  sleep 3
  for pid in "${pids[@]:-}"; do
    kill -9 "$pid" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT INT TERM

wait_ready() {
  local port="$1"
  local label="$2"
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
            data = json.loads(response.read().decode("utf-8"))
        if data.get("data"):
            print(f"ready {label} port={port}", flush=True)
            raise SystemExit(0)
    except Exception as exc:
        last = repr(exc)
    time.sleep(5)
raise SystemExit(f"server failed to become ready: {label} port={port}: {last}")
PY
}

start_server() {
  local gpu="$1"
  local port="$2"
  local log="$3"
  local device="$gpu"
  local chat_template_args=()
  if [[ -n "$PARENT_CUDA_VISIBLE_DEVICES" ]]; then
    local visible_devices=()
    IFS=',' read -r -a visible_devices <<<"$PARENT_CUDA_VISIBLE_DEVICES"
    if (( gpu >= ${#visible_devices[@]} )); then
      echo "logical GPU index $gpu is outside parent CUDA_VISIBLE_DEVICES=$PARENT_CUDA_VISIBLE_DEVICES" >&2
      return 2
    fi
    device="${visible_devices[$gpu]}"
  fi
  if [[ -f "$TOKENIZER/chat_template.jinja" ]]; then
    chat_template_args=(--chat-template "$TOKENIZER/chat_template.jinja")
  fi
  (
    export CUDA_VISIBLE_DEVICES="$device"
    local tool_call_parser="${TOOL_CALL_PARSER:-}"
    if [[ -z "$tool_call_parser" && -f "${TASK_CONFIG:-/run/task_config.json}" ]]; then
      tool_call_parser="$("$PY" - "${TASK_CONFIG:-/run/task_config.json}" <<'PY' 2>/dev/null || true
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
    tool_call_parser="${tool_call_parser:-hermes}"
    if [[ ! "$tool_call_parser" =~ ^(granite|hermes|qwen3_xml)$ ]]; then
      echo "unsupported TOOL_CALL_PARSER=${tool_call_parser} (expected one of: granite, hermes, qwen3_xml)" >&2
      exit 2
    fi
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
      --tool-call-parser "$tool_call_parser" \
      $VLLM_ARGS
  ) >"$log" 2>&1 &
  echo "$!"
}

run_shard() {
  local port="$1"
  local categories="$2"
  local shard="$3"
  local sample_args=()
  if (( PER_CATEGORY > 0 )); then
    sample_args=(--per-category "$PER_CATEGORY")
  fi
  "$PY" -u "$RUNNER" \
    --model "$SERVED" \
    --registry-name "${LABEL}_${EVAL_PROFILE}_native_tools" \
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
    "${sample_args[@]}" \
    >"$LOGDIR/shard${shard}.log" 2>&1
}

combine_summary() {
  cat "$OUT"/shard*.jsonl >"$OUT/results.jsonl"
  "$PY" - "$OUT/results.jsonl" "$OUT/summary.json" "$EVAL_PROFILE" <<'PY'
import json
import sys
from collections import Counter, defaultdict

jsonl, out, profile = sys.argv[1:4]
rows = [json.loads(line) for line in open(jsonl, encoding="utf-8") if line.strip()]
cats = defaultdict(lambda: {"n": 0, "ok": 0, "errors": Counter()})
for row in rows:
    if not row.get("scored", True):
        continue
    category = row.get("category", "UNKNOWN")
    cats[category]["n"] += 1
    cats[category]["ok"] += int(bool(row.get("ok")))
    if not row.get("ok"):
        cats[category]["errors"][str(row.get("error_type") or "UNKNOWN")] += 1
by_category = {}
for category, item in sorted(cats.items()):
    by_category[category] = {
        "n": item["n"],
        "ok": item["ok"],
        "acc": item["ok"] / item["n"] if item["n"] else 0.0,
        "errors": dict(item["errors"]),
    }
total = sum(item["n"] for item in by_category.values())
ok = sum(item["ok"] for item in by_category.values())
summary = {
    "profile": profile,
    "rows": total,
    "ok": ok,
    "acc": ok / total if total else 0.0,
    "runner_error_rows": sum(
        item["errors"].get("RUNNER_ERROR", 0) for item in by_category.values()
    ),
    "by_category": by_category,
}
with open(out, "w", encoding="utf-8") as handle:
    json.dump(summary, handle, ensure_ascii=False, indent=2)
    handle.write("\n")
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
PY
}

{
  echo "start=$(date '+%F %T %Z')"
  echo "host=$(hostname)"
  echo "profile=$EVAL_PROFILE"
  echo "model=$MODEL"
  echo "tokenizer=$TOKENIZER"
  echo "out=$OUT"
  echo "required_gpus=$REQUIRED_GPUS"
  echo "max_model_len=$MAX_MODEL_LEN"
  echo "rope_scaling=none"
  echo "per_category=$PER_CATEGORY"
  "$PY" - <<'PY'
import transformers
import vllm
print("vllm=" + vllm.__version__)
print("transformers=" + transformers.__version__)
PY
} | tee "$OUT/driver.log"

for i in $(seq 0 $((REQUIRED_GPUS - 1))); do
  port=$((BASE_PORT + i))
  pid="$(start_server "$i" "$port" "$LOGDIR/server_gpu${i}_port${port}.log")"
  pids+=("$pid")
  echo "started shard=$i gpu=$i port=$port pid=$pid" | tee -a "$OUT/driver.log"
done

for i in $(seq 0 $((REQUIRED_GPUS - 1))); do
  wait_ready "$((BASE_PORT + i))" "${LABEL}-${EVAL_PROFILE}-shard${i}" | tee -a "$OUT/driver.log"
done

eval_pids=()
for i in $(seq 0 $((REQUIRED_GPUS - 1))); do
  run_shard "$((BASE_PORT + i))" "${CATEGORIES[$i]}" "$i" &
  eval_pids+=("$!")
done

rc=0
for pid in "${eval_pids[@]}"; do
  if ! wait "$pid"; then
    rc=1
  fi
done

if (( rc == 0 )); then
  combine_summary | tee "$OUT/summary.stdout.json"
fi
echo "end=$(date '+%F %T %Z') rc=$rc" | tee -a "$OUT/driver.log"
exit "$rc"
