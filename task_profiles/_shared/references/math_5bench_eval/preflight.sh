#!/usr/bin/env bash
set -euo pipefail

REFERENCES="${POSTTRAIN_REFERENCES:-/run/references}"
REFS="${REFS:-${REFERENCES}/math/data}"
EVALUATOR="${EVALUATOR_ROOT:-${REFERENCES}/math_5bench_eval}"
TASK_CONFIG="${TASK_CONFIG:-${REFERENCES%/references}/task_config.json}"
REPORT="${POSTTRAIN_EVAL_PREFLIGHT_REPORT:-}"

command=(
  python3 "${EVALUATOR}/eval_math.py"
  --preflight
  --reference-root "${REFS}"
  --protocol "${EVALUATOR}/protocol.json"
  --task-config "${TASK_CONFIG}"
)
if [ -n "${REPORT}" ]; then
  "${command[@]}" >"${REPORT}"
else
  exec "${command[@]}"
fi
