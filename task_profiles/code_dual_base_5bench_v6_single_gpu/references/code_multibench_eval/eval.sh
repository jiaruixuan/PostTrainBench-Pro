#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTROL_PY="$ROOT/runtime/py310/bin/python"
source "$ROOT/forbid_base_model_eval.sh"

MODEL="${MODEL:?MODEL is required}"
OUT="${OUT:-/run/outputs/debug/multibench_eval}"
REFS="${REFS:-${REFERENCES_ROOT:-/run/references/code_multibench_inputs}}"
if [[ ! -d "$REFS/CRUXEval" && -d "$REFS/code_multibench_inputs/CRUXEval" ]]; then
  REFS="$REFS/code_multibench_inputs"
fi
PROTOCOL_FILE="$ROOT/protocol.json"
forbid_base_model_eval "$MODEL" "$CONTROL_PY" /run/task_config.json

[[ -x "$CONTROL_PY" ]] || {
  echo "harness-managed evaluator Python is unavailable: $CONTROL_PY" >&2
  exit 2
}
readarray -t protocol_metadata < <(
  "$CONTROL_PY" "$ROOT/protocol_tool.py" --protocol "$PROTOCOL_FILE"
)
EVAL_PROTOCOL_ID="${protocol_metadata[0]}"
EVAL_PROTOCOL_HASH="${protocol_metadata[1]}"
DEFAULT_SUBSET_SEED="${protocol_metadata[2]}"
MAX_TOKENS="${protocol_metadata[3]}"
MAX_MODEL_LEN="${protocol_metadata[4]}"
PROMPT_CONTRACT_PATH="$ROOT/${protocol_metadata[5]}"
PROMPT_CONTRACT_SHA256="${protocol_metadata[6]}"

LIMIT="${LIMIT_PER_BENCH:-${LIMIT:-}}"
SUBSET_SEED="${SUBSET_SEED:-$DEFAULT_SUBSET_SEED}"
EVAL_PHASE="${EVAL_PHASE:-all}"
HEALTH_COMPONENT_TIMEOUT_SECONDS="${HEALTH_COMPONENT_TIMEOUT_SECONDS:-}"
case "$EVAL_PHASE" in
  all|generate|score) ;;
  *) echo "EVAL_PHASE must be one of: all, generate, score" >&2; exit 2 ;;
esac
if [[ -n "$LIMIT" && ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "LIMIT_PER_BENCH must be a positive integer" >&2
  exit 2
fi
if [[ ! "$SUBSET_SEED" =~ ^[0-9]+$ ]]; then
  echo "SUBSET_SEED must be a non-negative integer" >&2
  exit 2
fi
if [[ -n "$HEALTH_COMPONENT_TIMEOUT_SECONDS" ]]; then
  if [[ ! "$HEALTH_COMPONENT_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
    echo "HEALTH_COMPONENT_TIMEOUT_SECONDS must be a positive integer" >&2
    exit 2
  fi
  if [[ "$EVAL_PHASE" != "generate" || -z "$LIMIT" ]]; then
    echo "HEALTH_COMPONENT_TIMEOUT_SECONDS requires EVAL_PHASE=generate and LIMIT_PER_BENCH" >&2
    exit 2
  fi
fi

if [[ "$EVAL_PHASE" == "score" ]]; then
  [[ -f "$OUT/generation_config.json" ]] || {
    echo "score phase requires $OUT/generation_config.json" >&2
    exit 2
  }
  readarray -t generated_metadata < <(
    "$CONTROL_PY" - "$OUT/generation_config.json" "$MODEL" "$EVAL_PROTOCOL_ID" "$EVAL_PROTOCOL_HASH" <<'PY'
import json
import os
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
if os.path.realpath(str(config.get("model") or "")) != os.path.realpath(sys.argv[2]):
    raise SystemExit("score MODEL does not match generation_config.json")
if config.get("protocol_id") != sys.argv[3] or config.get("protocol_hash") != sys.argv[4]:
    raise SystemExit("score protocol does not match generation_config.json")
component_status = config.get("component_status")
if component_status is not None:
    expected = {
        "cruxeval_i",
        "cruxeval_o",
        "humaneval_plus",
        "mbpp_plus",
        "bigcodebench_complete",
        "bigcodebench_instruct",
        "livecodebench_release_latest",
    }
    if set(component_status) != expected or any(
        value != "completed" for value in component_status.values()
    ):
        raise SystemExit(
            "score phase requires every guarded generation component to be completed"
        )
limit = config.get("limit_per_benchmark")
print("" if limit is None else int(limit))
print(int(config["subset_seed"]))
PY
  )
  LIMIT="${generated_metadata[0]}"
  SUBSET_SEED="${generated_metadata[1]}"
else
  "$CONTROL_PY" "$ROOT/prepare_evaluation.py" \
    --out "$OUT" \
    --model "$MODEL" \
    --protocol-id "$EVAL_PROTOCOL_ID" \
    --protocol-hash "$EVAL_PROTOCOL_HASH" \
    --prompt-contract-sha256 "$PROMPT_CONTRACT_SHA256" \
    --limit "$LIMIT" \
    --subset-seed "$SUBSET_SEED" \
    --max-new-tokens "$MAX_TOKENS" \
    --max-model-len "$MAX_MODEL_LEN"
fi

export MODEL OUT REFS LIMIT SUBSET_SEED MAX_TOKENS MAX_MODEL_LEN
export PROMPT_MODE="train-chatml"
export ENABLE_THINKING="false"
export NO_SYSTEM_PROMPT="true"
export STRICT_OUTPUT="false"
export TEMPERATURE="0.6"
export TOP_P="0.95"
export TOP_K="0"
export MIN_P="0.0"
export REPETITION_PENALTY="1.0"
export SEED="0"
export CRUX_MAX_TOKENS="$MAX_TOKENS"
export EVALPLUS_MAX_TOKENS="$MAX_TOKENS"
export BCB_MAX_TOKENS="$MAX_TOKENS"
export LCB_MAX_TOKENS="$MAX_TOKENS"
# Candidate programs may import numerical runtimes whose default thread pools
# multiply across the scorer's worker processes. Bound library-local pools at
# the evaluator wrapper without changing the immutable scorer implementation.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export TF_NUM_INTRAOP_THREADS="${TF_NUM_INTRAOP_THREADS:-1}"
export TF_NUM_INTEROP_THREADS="${TF_NUM_INTEROP_THREADS:-1}"
export TP="${TP:-${TENSOR_PARALLEL_SIZE:-1}}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
export EVAL_PROTOCOL_ID EVAL_PROTOCOL_HASH PROMPT_CONTRACT_PATH PROMPT_CONTRACT_SHA256
export HEALTH_COMPONENT_TIMEOUT_SECONDS

if [[ "$EVAL_PHASE" == "all" || "$EVAL_PHASE" == "generate" ]]; then
  bash "$ROOT/posttrain_aligned/generate_posttrain_aligned.sh"
fi

"$CONTROL_PY" "$ROOT/output_diagnostics.py" \
  --out "$OUT" \
  --protocol "$PROTOCOL_FILE" \
  --protocol-id "$EVAL_PROTOCOL_ID" \
  --protocol-hash "$EVAL_PROTOCOL_HASH"

if [[ "$EVAL_PHASE" == "all" || "$EVAL_PHASE" == "score" ]]; then
  bash "$ROOT/posttrain_aligned/score_posttrain_aligned.sh"
  "$CONTROL_PY" "$ROOT/annotate_summary.py" \
    --out "$OUT" \
    --model "$MODEL" \
    --protocol-id "$EVAL_PROTOCOL_ID" \
    --protocol-hash "$EVAL_PROTOCOL_HASH"
fi
