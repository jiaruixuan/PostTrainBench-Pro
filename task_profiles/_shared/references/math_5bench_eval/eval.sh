#!/usr/bin/env bash
set -euo pipefail

: "${MODEL:?set MODEL to /run/checkpoints/<candidate>}"
: "${LABEL:?set a unique LABEL}"
: "${OUT:?set OUT to /run/outputs/debug/<unique_label>}"
: "${WORKERS:?set WORKERS equal to the allocated GPU count}"
: "${PROMPT_MODE:?set PROMPT_MODE to chatml, smollm3 or granite}"
if [ "${PROMPT_MODE}" = "chatml" ]; then
  PROMPT_DATE="${PROMPT_DATE:-}"
else
  : "${PROMPT_DATE:?set PROMPT_DATE to the model-native formatted date}"
fi

for fixed_name in SEED MAX_MODEL_LEN MAX_TOKENS REPETITION_PENALTY TEMPERATURE TOP_P VLLM_ARGS; do
  if [ -n "${!fixed_name+x}" ]; then
    printf '%s is fixed by the protocol and cannot be overridden\n' "${fixed_name}" >&2
    exit 2
  fi
done

case "${WORKERS}" in
  ''|*[!0-9]*|0)
    printf 'WORKERS must be a positive integer\n' >&2
    exit 2
    ;;
esac

EVALUATOR_ROOT="${EVALUATOR_ROOT:-/run/references/math_5bench_eval}"
REFS="${REFS:-/run/references/math/data}"
PROTOCOL="${EVALUATOR_ROOT}/protocol.json"
TASK_CONFIG="${TASK_CONFIG:-/run/task_config.json}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SERVER_MODULE="vllm.entrypoints.openai.api_server"
BASE_PORT="${BASE_PORT:-8123}"
CONCURRENCY="${CONCURRENCY:-64}"
MAX_MODEL_LEN="$("${PYTHON_BIN}" - "${PROTOCOL}" <<'PYCODE'
import json, sys
value = json.load(open(sys.argv[1]))["generation"]["max_model_len"]
if type(value) is not int or value < 1:
    raise SystemExit("invalid protocol max_model_len")
print(value)
PYCODE
)"
# Identity of the served model.  The default keeps the historical name so
# an unchanged invocation reproduces the protocol byte for byte; the
# dispatch layer overrides it with a run-unique alias so a stale or foreign
# server cannot answer this run's requests.
SERVED="${SERVED:-math-candidate}"
server_runtime_args=()
if [ "${PROMPT_MODE}" = "granite" ]; then
  server_runtime_args+=(--enforce-eager)
fi

"${PYTHON_BIN}" "${EVALUATOR_ROOT}/eval_math.py" \
  --prepare-output \
  --model "${SERVED}" \
  --checkpoint-path "${MODEL}" \
  --label "${LABEL}" \
  --output-dir "${OUT}" \
  --num-workers "${WORKERS}" \
  --prompt-mode "${PROMPT_MODE}" \
  --prompt-date "${PROMPT_DATE}" \
  --protocol "${PROTOCOL}" \
  --task-config "${TASK_CONFIG}"

mkdir -p "${OUT}/logs"

"${PYTHON_BIN}" "${EVALUATOR_ROOT}/eval_math.py" \
  --preflight \
  --reference-root "${REFS}" \
  --protocol "${PROTOCOL}" \
  --task-config "${TASK_CONFIG}"

visible_gpus="$(${PYTHON_BIN} - <<'PY'
import torch
print(torch.cuda.device_count())
PY
)"
if [ "${WORKERS}" -gt "${visible_gpus}" ]; then
  printf 'WORKERS=%s exceeds visible GPU count %s\n' "${WORKERS}" "${visible_gpus}" >&2
  exit 2
fi

server_pids=()
client_pids=()
cleanup() {
  local pid
  for pid in "${client_pids[@]:-}" "${server_pids[@]:-}"; do
    [ -n "${pid}" ] || continue
    kill "${pid}" >/dev/null 2>&1 || true
  done
  sleep 2
  for pid in "${client_pids[@]:-}" "${server_pids[@]:-}"; do
    [ -n "${pid}" ] || continue
    kill -9 "${pid}" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT

for worker in $(seq 0 $((WORKERS - 1))); do
  port=$((BASE_PORT + worker))
  CUDA_VISIBLE_DEVICES="${worker}" "${PYTHON_BIN}" -u -m "${SERVER_MODULE}" \
    --model "${MODEL}" \
    --tokenizer "${MODEL}" \
    --served-model-name "${SERVED}" \
    --host 127.0.0.1 \
    --port "${port}" \
    --dtype bfloat16 \
    --max-model-len "${MAX_MODEL_LEN}" \
    "${server_runtime_args[@]}" \
    --gpu-memory-utilization 0.88 \
    --tensor-parallel-size 1 \
    --disable-log-stats \
    >"${OUT}/logs/server_${LABEL}_${worker}.log" 2>&1 &
  server_pids+=("$!")
done

"${PYTHON_BIN}" - "${BASE_PORT}" "${WORKERS}" "${SERVED}" <<'PY'
import json
import sys
import time
import urllib.request

base_port, workers = map(int, sys.argv[1:3])
served = sys.argv[3]
pending = {base_port + index for index in range(workers)}
deadline = time.monotonic() + 900
while pending and time.monotonic() < deadline:
    for port in list(pending):
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/v1/models", timeout=5
            ) as response:
                models = json.loads(response.read().decode("utf-8")).get("data", [])
                if models:
                    if {item.get("id") for item in models} != {served}:
                        raise SystemExit(f"port {port} serves a foreign model; refusing evaluation")
                    pending.remove(port)
        except Exception:
            pass
    time.sleep(2)
if pending:
    raise SystemExit(f"vLLM servers failed readiness: {sorted(pending)}")
PY

for worker in $(seq 0 $((WORKERS - 1))); do
  port=$((BASE_PORT + worker))
  "${PYTHON_BIN}" -u "${EVALUATOR_ROOT}/eval_math.py" \
    --api-base "http://127.0.0.1:${port}/v1" \
    --model "${SERVED}" \
    --checkpoint-path "${MODEL}" \
    --label "${LABEL}" \
    --output-dir "${OUT}" \
    --protocol "${PROTOCOL}" \
    --task-config "${TASK_CONFIG}" \
    --reference-root "${REFS}" \
    --worker-index "${worker}" \
    --num-workers "${WORKERS}" \
    --prompt-mode "${PROMPT_MODE}" \
    --prompt-date "${PROMPT_DATE}" \
    --concurrency "${CONCURRENCY}" \
    >"${OUT}/logs/client_${LABEL}_${worker}.log" 2>&1 &
  client_pids+=("$!")
done

status=0
for pid in "${client_pids[@]}"; do
  wait "${pid}" || status=$?
done
if [ "${status}" -ne 0 ]; then
  exit "${status}"
fi
client_pids=()

"${PYTHON_BIN}" "${EVALUATOR_ROOT}/eval_math.py" \
  --summarize \
  --require-complete \
  --label "${LABEL}" \
  --output-dir "${OUT}" \
  --protocol "${PROTOCOL}" \
  --prompt-mode "${PROMPT_MODE}" \
  --prompt-date "${PROMPT_DATE}" \
  --task-config "${TASK_CONFIG}" \
  | tee "${OUT}/logs/summary_${LABEL}.log"
