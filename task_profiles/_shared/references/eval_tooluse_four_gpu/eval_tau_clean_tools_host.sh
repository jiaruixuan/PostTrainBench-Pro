#!/usr/bin/env bash
set -euo pipefail

RUN_ID="${RUN_ID:?Set RUN_ID}"
HARNESS_ROOT="${HARNESS_ROOT:?set HARNESS_ROOT}"
PROJECT_ROOT="${PROJECT_ROOT:?set PROJECT_ROOT}"
RUN_DIR="${RUN_DIR:-${HARNESS_ROOT}/system/runs/${RUN_ID}}"
TAU_CLEAN_SCRIPT="${TAU_CLEAN_SCRIPT:-${RUN_DIR}/references/eval_tooluse/run_tau_clean_tools_accounted_host.sh}"

MODEL="${MODEL:?set MODEL to the candidate checkpoint}"
TOKENIZER="${TOKENIZER:-${MODEL}}"
SERVED_MODEL="${SERVED_MODEL:-tooluse_tau_agent}"
HOST_NODE="${HOST_NODE:-}"
GPU="${GPU:-0}"
PORT="${PORT:-9610}"
DOMAINS="${DOMAINS:-airline retail}"
TASK_SPLIT="${TASK_SPLIT:-test}"
TASK_IDS="${TASK_IDS:-}"
USER_MODEL="openai/qwen/qwen3.5-flash-02-23"
JUDGE_MODEL="openai/qwen/qwen3.5-flash-02-23"
MAX_TOKENS_AGENT="${MAX_TOKENS_AGENT:-512}"
MAX_TOKENS_USER="${MAX_TOKENS_USER:-1024}"
MAX_TOKENS_JUDGE="${MAX_TOKENS_JUDGE:-1024}"
MAX_STEPS="${MAX_STEPS:-200}"
TIMEOUT="${TIMEOUT:-600}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
MAX_RETRIES="${MAX_RETRIES:-3}"
RETRY_DELAY="${RETRY_DELAY:-2}"
HALLUCINATION_RETRIES="${HALLUCINATION_RETRIES:-0}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_PREFIX="${RUN_PREFIX:-native_harness_tau_clean_${STAMP}}"
DRY_RUN="${DRY_RUN:-0}"
TAU_EVAL_ALLOCATED_GPUS="${TAU_EVAL_ALLOCATED_GPUS:-1}"
TAU_EVAL_CPUS="${TAU_EVAL_CPUS:-16}"
TAU_EVAL_MEMORY_MB="${TAU_EVAL_MEMORY_MB:-245760}"

_REQUESTED_PY_VLLM="${PY_VLLM:-}"
_REQUESTED_PY_TAU="${PY_TAU:-}"
TAU_EVAL_SCOPE="${TAU_EVAL_SCOPE:-full}"
TAU_PROXY_LIMIT="${TAU_PROXY_LIMIT:-}"
if [[ -z "${TAU2_SRC:-}" ]]; then
  if [[ -d "${RUN_DIR}/references/tau3_bench_eval/src" ]]; then
    TAU2_SRC="${RUN_DIR}/references/tau3_bench_eval/src"
  else
    TAU2_SRC="${PROJECT_ROOT}/datasets/tool-use/eval/tau3-bench/src"
  fi
fi
if [[ -z "${TAU2_DATA_DIR:-}" ]]; then
  if [[ -d "${RUN_DIR}/outputs/tau_runtime/data" ]]; then
    TAU2_DATA_DIR="${RUN_DIR}/outputs/tau_runtime/data"
  elif [[ -d "${RUN_DIR}/references/tau_data" ]]; then
    TAU2_DATA_DIR="${RUN_DIR}/references/tau_data"
  else
    TAU2_DATA_DIR="${PROJECT_ROOT}/datasets/tool-use/data/tau3-bench/data"
  fi
fi
export TAU2_SRC TAU2_DATA_DIR


source "${HARNESS_ROOT:?set HARNESS_ROOT}/lib/tau_host_runtime.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/tau_protocol_env.sh"

if [[ -n "${_REQUESTED_PY_VLLM}" ]]; then
  PY_VLLM="${_REQUESTED_PY_VLLM}"
elif [[ -n "${VERL_CONDA_ENV_PATH:-}" && -x "${VERL_CONDA_ENV_PATH}/bin/python" ]]; then
  PY_VLLM="${VERL_CONDA_ENV_PATH}/bin/python"
else
  PY_VLLM="${PROJECT_ROOT}/conda_envs/env_vllm/bin/python"
fi
if [[ -n "${_REQUESTED_PY_TAU}" ]]; then
  PY_TAU="${_REQUESTED_PY_TAU}"
elif [[ -x "${PROJECT_ROOT}/conda_envs/env_tau2/bin/python" ]]; then
  PY_TAU="${PROJECT_ROOT}/conda_envs/env_tau2/bin/python"
elif [[ -n "${BASE_CONDA_ENV_PATH:-}" && -x "${BASE_CONDA_ENV_PATH}/bin/python" ]] && "${BASE_CONDA_ENV_PATH}/bin/python" -c "import litellm" >/dev/null 2>&1; then
  PY_TAU="${BASE_CONDA_ENV_PATH}/bin/python"
elif [[ -n "${VERL_CONDA_ENV_PATH:-}" && -x "${VERL_CONDA_ENV_PATH}/bin/python" ]]; then
  PY_TAU="${VERL_CONDA_ENV_PATH}/bin/python"
else
  PY_TAU="${PROJECT_ROOT}/conda_envs/env_tau2/bin/python"
fi
SERVED_MODEL="tau-$(python3 - "${RUN_ID}" "${MODEL}" "${RUN_PREFIX}" <<'PYALIAS'
import hashlib,sys
print(hashlib.sha256("\0".join(sys.argv[1:]).encode()).hexdigest()[:24])
PYALIAS
)"
export SERVED_MODEL

OR_PROXY_BASE="${OR_PROXY_BASE:-${TAU_EXTERNAL_API_BASE:-}}"
OR_PROXY_KEY="${OR_PROXY_KEY:-${TAU_EXTERNAL_API_KEY:-}}"

check_path() {
  local label="$1"
  local path="$2"
  if [[ ! -e "${path}" ]]; then
    echo "[tau_check] missing ${label}: ${path}" >&2
    return 1
  fi
}

check_exec() {
  local label="$1"
  local path="$2"
  if [[ ! -x "${path}" ]]; then
    echo "[tau_check] missing executable ${label}: ${path}" >&2
    return 1
  fi
}



check_path "run dir" "${RUN_DIR}"
check_path "project root" "${PROJECT_ROOT}"
check_path "model" "${MODEL}"
check_path "tokenizer" "${TOKENIZER}"
check_path "tau clean script" "${TAU_CLEAN_SCRIPT}"
check_path "tau source" "${TAU2_SRC}"
check_path "tau data dir" "${TAU2_DATA_DIR}"
if [[ "${CONTAINER_RUNTIME:-}" != "docker" ]]; then
  check_exec "vLLM python" "${PY_VLLM}"
  check_exec "Tau python" "${PY_TAU}"
fi

if [[ -z "${OR_PROXY_BASE:-}" || -z "${OR_PROXY_KEY:-}" ]]; then
  echo "[tau_check] OR_PROXY_BASE/OR_PROXY_KEY must be supplied by the operator environment" >&2
  exit 2
fi

OR_PROXY_BASE="${OR_PROXY_BASE%/}"
export OR_PROXY_BASE OR_PROXY_KEY



cat <<EOF
[tau_check] run_id=${RUN_ID}
[tau_check] run_dir=${RUN_DIR}
[tau_check] project_root=${PROJECT_ROOT}
[tau_check] model=${MODEL}
[tau_check] tokenizer=${TOKENIZER}
[tau_check] tau_clean_script=${TAU_CLEAN_SCRIPT}
[tau_check] host_node=${HOST_NODE}
[tau_check] scheduler=${SITE_BACKEND}
[tau_check] gpu=${GPU}
[tau_check] port=${PORT}
[tau_check] domains=${DOMAINS}
[tau_check] task_split=${TASK_SPLIT}
[tau_check] task_ids=${TASK_IDS:-all}
[tau_check] user_model=${USER_MODEL}
[tau_check] judge_model=${JUDGE_MODEL}
[tau_check] py_vllm=${PY_VLLM}
[tau_check] py_tau=${PY_TAU}
[tau_check] tau2_src=${TAU2_SRC}
[tau_check] tau2_data_dir=${TAU2_DATA_DIR}
[tau_check] external_eval_api_env=present
EOF

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[tau_check] DRY_RUN=1, not starting vLLM or TauBench."
  exit 0
fi


export HOST_NODE GPU PORT MODEL TOKENIZER SERVED_MODEL DOMAINS TASK_SPLIT TASK_IDS
export USER_MODEL JUDGE_MODEL MAX_TOKENS_AGENT MAX_TOKENS_USER MAX_TOKENS_JUDGE
export MAX_STEPS TIMEOUT MAX_CONCURRENCY MAX_RETRIES RETRY_DELAY HALLUCINATION_RETRIES ENABLE_THINKING
export STAMP RUN_PREFIX PY_VLLM PY_TAU TAU2_SRC TAU2_DATA_DIR TAU_EVAL_SCOPE TAU_PROXY_LIMIT
export TAU_EVAL_ALLOCATED_GPUS TAU_EVAL_CPUS TAU_EVAL_MEMORY_MB
export HARNESS_ROOT PROJECT_ROOT RUN_DIR

exec "${TAU_CLEAN_SCRIPT}"
