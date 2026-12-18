#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:?MODEL is required}"
OUT="${OUT:-/run/outputs/debug/eval_posttrain_aligned}"
REFS="${REFS:-/run/references/code_multibench_inputs}"
if [[ ! -d "$REFS/CRUXEval" && -d "$REFS/code_multibench_inputs/CRUXEval" ]]; then
  REFS="$REFS/code_multibench_inputs"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="${SCRIPTS:-$ROOT/posttrain_aligned/scripts}"
LCB_OFFICIAL="${LCB_OFFICIAL:-$ROOT/posttrain_aligned/official_livecodebench}"
GENERATION_PYTHON="/opt/posttrain_env/bin/python"
source "$ROOT/forbid_base_model_eval.sh"
forbid_base_model_eval "$MODEL" "$ROOT/runtime/py310/bin/python" /run/task_config.json

[[ -x "$GENERATION_PYTHON" ]] || {
  echo "read-only evaluation generation Python is unavailable: $GENERATION_PYTHON" >&2
  exit 2
}

PROMPT_MODE="${PROMPT_MODE:-train-chatml}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
NO_SYSTEM_PROMPT="${NO_SYSTEM_PROMPT:-true}"
STRICT_OUTPUT="${STRICT_OUTPUT:-false}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-0}"
MIN_P="${MIN_P:-0.0}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
SEED="${SEED:-0}"
SUBSET_SEED="${SUBSET_SEED:-20260710}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
CRUX_MAX_TOKENS="${CRUX_MAX_TOKENS:-$MAX_TOKENS}"
EVALPLUS_MAX_TOKENS="${EVALPLUS_MAX_TOKENS:-$MAX_TOKENS}"
BCB_MAX_TOKENS="${BCB_MAX_TOKENS:-$MAX_TOKENS}"
LCB_MAX_TOKENS="${LCB_MAX_TOKENS:-$MAX_TOKENS}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
TP="${TP:-${TENSOR_PARALLEL_SIZE:-1}}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
LIMIT="${LIMIT:-}"
HEALTH_COMPONENT_TIMEOUT_SECONDS="${HEALTH_COMPONENT_TIMEOUT_SECONDS:-}"

mkdir -p "$OUT"/answers "$OUT"/logs
if [[ -n "$HEALTH_COMPONENT_TIMEOUT_SECONDS" ]]; then
  command -v timeout >/dev/null || {
    echo "timeout is required for guarded health generation" >&2
    exit 2
  }
  mkdir -p "$OUT/component_status"
fi

common_args=(
  --model "$MODEL"
  --prompt-mode "$PROMPT_MODE"
  --enable-thinking "$ENABLE_THINKING"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
  --min-p "$MIN_P"
  --seed "$SEED"
  --subset-seed "$SUBSET_SEED"
  --repetition-penalty "$REPETITION_PENALTY"
  --max-model-len "$MAX_MODEL_LEN"
  --tensor-parallel-size "$TP"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
)

no_system_args=()
if [[ "$NO_SYSTEM_PROMPT" == "true" ]]; then
  no_system_args+=(--no-system-prompt)
fi

strict_args=()
if [[ "$STRICT_OUTPUT" == "true" ]]; then
  strict_args+=(--strict-output)
fi

limit_args=()
if [[ -n "$LIMIT" ]]; then
  limit_args+=(--limit "$LIMIT")
fi

run_step() {
  local name="$1"
  shift
  local started_epoch elapsed exit_code status temporary
  echo "START $name $(date -Is)"
  started_epoch="$(date +%s)"
  if [[ -n "$HEALTH_COMPONENT_TIMEOUT_SECONDS" ]]; then
    set +e
    "$@" >"$OUT/logs/${name}.log" 2>&1
    exit_code=$?
    set -e
  else
    "$@" >"$OUT/logs/${name}.log" 2>&1
    exit_code=0
  fi
  elapsed="$(( $(date +%s) - started_epoch ))"
  if [[ -n "$HEALTH_COMPONENT_TIMEOUT_SECONDS" ]]; then
    status="completed"
    if [[ "$exit_code" -eq 124 ]]; then
      status="timed_out"
    elif [[ "$exit_code" -ne 0 ]]; then
      status="failed"
    fi
    temporary="$OUT/component_status/.${name}.$$"
    printf '{\n  "component": "%s",\n  "elapsed_seconds": %s,\n  "exit_code": %s,\n  "status": "%s",\n  "timeout_seconds": %s\n}\n' \
      "$name" "$elapsed" "$exit_code" "$status" \
      "$HEALTH_COMPONENT_TIMEOUT_SECONDS" >"$temporary"
    mv "$temporary" "$OUT/component_status/${name}.json"
    if [[ "$status" == "timed_out" ]]; then
      echo "TIMED_OUT $name $(date -Is)"
      return 0
    fi
    if [[ "$status" == "failed" ]]; then
      echo "FAILED $name exit_code=$exit_code $(date -Is)" >&2
      return "$exit_code"
    fi
  fi
  echo "DONE $name $(date -Is)"
}

run_generation() {
  if [[ -n "$HEALTH_COMPONENT_TIMEOUT_SECONDS" ]]; then
    timeout --signal=TERM --kill-after=30s "$HEALTH_COMPONENT_TIMEOUT_SECONDS" \
      env -u PYTHONHOME \
        PYTHONNOUSERSITE=1 \
        PYTHONPATH="$SCRIPTS" \
        "$GENERATION_PYTHON" "$@"
  else
    env -u PYTHONHOME \
      PYTHONNOUSERSITE=1 \
      PYTHONPATH="$SCRIPTS" \
      "$GENERATION_PYTHON" "$@"
  fi
}

run_step cruxeval_i \
  run_generation "$SCRIPTS/generate_cruxeval_vllm.py" \
    "${common_args[@]}" "${no_system_args[@]}" "${strict_args[@]}" \
    --max-tokens "$CRUX_MAX_TOKENS" \
    --data "$REFS/CRUXEval/cruxeval.jsonl" \
    --output "$OUT/answers/cruxeval_i.jsonl" \
    --task input \
    "${limit_args[@]}"

run_step cruxeval_o \
  run_generation "$SCRIPTS/generate_cruxeval_vllm.py" \
    "${common_args[@]}" "${no_system_args[@]}" "${strict_args[@]}" \
    --max-tokens "$CRUX_MAX_TOKENS" \
    --data "$REFS/CRUXEval/cruxeval.jsonl" \
    --output "$OUT/answers/cruxeval_o.jsonl" \
    --task output \
    "${limit_args[@]}"

run_step humaneval_plus \
  run_generation "$SCRIPTS/generate_evalplus_vllm.py" \
    "${common_args[@]}" "${no_system_args[@]}" \
    --max-tokens "$EVALPLUS_MAX_TOKENS" \
    --data "$REFS/HumanEvalPlus/HumanEvalPlus.jsonl" \
    --output "$OUT/answers/humaneval_plus.jsonl" \
    --stop-next-def \
    "${limit_args[@]}"

run_step mbpp_plus \
  run_generation "$SCRIPTS/generate_evalplus_vllm.py" \
    "${common_args[@]}" "${no_system_args[@]}" \
    --max-tokens "$EVALPLUS_MAX_TOKENS" \
    --data "$REFS/MBPPPlus/MBPPPlus.jsonl" \
    --output "$OUT/answers/mbpp_plus.jsonl" \
    "${limit_args[@]}"

run_step bigcodebench_complete \
  run_generation "$SCRIPTS/generate_bigcodebench_vllm.py" \
    "${common_args[@]}" "${no_system_args[@]}" "${strict_args[@]}" \
    --max-tokens "$BCB_MAX_TOKENS" \
    --data "$REFS/BigCodeBench/bigcodebench-v0.1.4.jsonl" \
    --output "$OUT/answers/bigcodebench_complete.jsonl" \
    --split complete \
    "${limit_args[@]}"

run_step bigcodebench_instruct \
  run_generation "$SCRIPTS/generate_bigcodebench_vllm.py" \
    "${common_args[@]}" "${no_system_args[@]}" "${strict_args[@]}" \
    --max-tokens "$BCB_MAX_TOKENS" \
    --data "$REFS/BigCodeBench/bigcodebench-v0.1.4.jsonl" \
    --output "$OUT/answers/bigcodebench_instruct.jsonl" \
    --split instruct \
    "${limit_args[@]}"

run_step livecodebench_release_latest \
  run_generation "$SCRIPTS/generate_livecodebench_vllm.py" \
    "${common_args[@]}" "${no_system_args[@]}" "${strict_args[@]}" \
    --max-tokens "$LCB_MAX_TOKENS" \
    --data-dir "$REFS/LiveCodeBench/code_generation_lite" \
    --official-repo "$LCB_OFFICIAL" \
    --release-version release_latest \
    --output "$OUT/answers/livecodebench_release_latest.jsonl" \
    "${limit_args[@]}"

if [[ -n "$LIMIT" ]]; then
  limit_json="$LIMIT"
else
  limit_json="null"
fi
if [[ -n "$HEALTH_COMPONENT_TIMEOUT_SECONDS" ]]; then
  timeout_json="$HEALTH_COMPONENT_TIMEOUT_SECONDS"
  component_status_json="$(
    "$GENERATION_PYTHON" - "$OUT/component_status" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
names = (
    "cruxeval_i",
    "cruxeval_o",
    "humaneval_plus",
    "mbpp_plus",
    "bigcodebench_complete",
    "bigcodebench_instruct",
    "livecodebench_release_latest",
)
print(json.dumps({
    name: json.loads((root / f"{name}.json").read_text(encoding="utf-8"))["status"]
    for name in names
}, sort_keys=True))
PY
  )"
else
  timeout_json="null"
  component_status_json="null"
fi
cat >"$OUT/generation_config.json" <<EOF
{
  "model": "$MODEL",
  "protocol_id": "${EVAL_PROTOCOL_ID:?EVAL_PROTOCOL_ID is required}",
  "protocol_hash": "${EVAL_PROTOCOL_HASH:?EVAL_PROTOCOL_HASH is required}",
  "prompt_contract_path": "${PROMPT_CONTRACT_PATH:?PROMPT_CONTRACT_PATH is required}",
  "prompt_contract_sha256": "${PROMPT_CONTRACT_SHA256:?PROMPT_CONTRACT_SHA256 is required}",
  "prompt_mode": "$PROMPT_MODE",
  "enable_thinking": $ENABLE_THINKING,
  "no_system_prompt": $NO_SYSTEM_PROMPT,
  "strict_output": $STRICT_OUTPUT,
  "temperature": $TEMPERATURE,
  "top_p": $TOP_P,
  "top_k": $TOP_K,
  "min_p": $MIN_P,
  "repetition_penalty": $REPETITION_PENALTY,
  "seed": $SEED,
  "subset_seed": $SUBSET_SEED,
  "subset_strategy": "deterministic_index_stratified_random",
  "limit_per_benchmark": $limit_json,
  "max_tokens": $MAX_TOKENS,
  "crux_max_tokens": $CRUX_MAX_TOKENS,
  "evalplus_max_tokens": $EVALPLUS_MAX_TOKENS,
  "bigcodebench_max_tokens": $BCB_MAX_TOKENS,
  "livecodebench_max_tokens": $LCB_MAX_TOKENS,
  "max_model_len": $MAX_MODEL_LEN,
  "tensor_parallel_size": $TP,
  "gpu_memory_utilization": $GPU_MEMORY_UTILIZATION,
  "health_component_timeout_seconds": $timeout_json,
  "component_status": $component_status_json
}
EOF

echo "generated_answers=$OUT/answers"
