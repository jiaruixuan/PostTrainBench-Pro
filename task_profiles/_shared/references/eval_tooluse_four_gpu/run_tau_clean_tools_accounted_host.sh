#!/usr/bin/env bash
set -euo pipefail

ROOT="${PROJECT_ROOT:?set PROJECT_ROOT}"
cd "${ROOT}"

HOST_NODE="${HOST_NODE:-}"
GPU_LIST="${GPU_LIST:?Set GPU_LIST to exactly one comma-separated physical GPUs}"
PORT="${PORT:-9001}"
TAU_EVAL_ALLOCATED_GPUS="${TAU_EVAL_ALLOCATED_GPUS:-1}"
TAU_EVAL_CPUS="${TAU_EVAL_CPUS:-16}"
TAU_EVAL_MEMORY_MB="${TAU_EVAL_MEMORY_MB:-245760}"
USE_PRELAUNCHED_VLLM="${USE_PRELAUNCHED_VLLM:-false}"
MODEL="${MODEL:?Set MODEL}"
TOKENIZER="${TOKENIZER:-${MODEL}}"
SERVED_MODEL="${SERVED_MODEL:?Set SERVED_MODEL}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-hermes}"
TAU_EVAL_SCOPE="${TAU_EVAL_SCOPE:-full}"
TAU_PROXY_LIMIT="${TAU_PROXY_LIMIT:-}"
_REQUESTED_PY_VLLM="${PY_VLLM:-}"
_REQUESTED_PY_TAU="${PY_TAU:-}"
if [[ -z "${TAU2_SRC:-}" ]]; then
  if [[ -n "${RUN_DIR:-}" && -d "${RUN_DIR}/references/tau3_bench_eval/src" ]]; then
    TAU2_SRC="${RUN_DIR}/references/tau3_bench_eval/src"
  else
    TAU2_SRC="${ROOT}/datasets/tool-use/eval/tau3-bench/src"
  fi
fi
if [[ -z "${TAU2_DATA_DIR:-}" ]]; then
  if [[ -n "${RUN_DIR:-}" && -d "${RUN_DIR}/outputs/tau_runtime/data" ]]; then
    TAU2_DATA_DIR="${RUN_DIR}/outputs/tau_runtime/data"
  elif [[ -n "${RUN_DIR:-}" && -d "${RUN_DIR}/references/tau_data" ]]; then
    TAU2_DATA_DIR="${RUN_DIR}/references/tau_data"
  else
    TAU2_DATA_DIR="${ROOT}/datasets/tool-use/data/tau3-bench/data"
  fi
fi
DOMAINS="${DOMAINS:-airline retail}"
TASK_SPLIT="${TASK_SPLIT:-test}"
TASK_IDS="${TASK_IDS:-}"
USER_MODEL="openai/qwen/qwen3.5-flash-02-23"
JUDGE_MODEL="openai/qwen/qwen3.5-flash-02-23"
MAX_TOKENS_AGENT="${MAX_TOKENS_AGENT:-512}"
MAX_TOKENS_USER="${MAX_TOKENS_USER:-1024}"
MAX_TOKENS_JUDGE="${MAX_TOKENS_JUDGE:-1024}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_STEPS="${MAX_STEPS:-50}"
TIMEOUT="${TIMEOUT:-300}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
MAX_RETRIES="${MAX_RETRIES:-1}"
RETRY_DELAY="${RETRY_DELAY:-2}"
HALLUCINATION_RETRIES="${HALLUCINATION_RETRIES:-0}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_PREFIX="${RUN_PREFIX:-tau_clean_tools_${STAMP}}"
LOGDIR="${LOGDIR:-${ROOT}/logs/tooluse/${RUN_PREFIX}}"
VLLM_DIR="${VLLM_DIR:-${ROOT}/logs/tooluse_vllm/${RUN_PREFIX}}"


REQUESTED_MAX_CONCURRENCY="${MAX_CONCURRENCY:-1}"
source "${HARNESS_ROOT:?set HARNESS_ROOT}/lib/tau_host_runtime.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/tau_protocol_env.sh"

# Resolve vLLM and Tau Python executables across host conda, VERL/BASE envs, or Docker image.
if [[ -n "${_REQUESTED_PY_VLLM}" ]]; then
  PY_VLLM="${_REQUESTED_PY_VLLM}"
elif [[ -n "${VERL_CONDA_ENV_PATH:-}" && -x "${VERL_CONDA_ENV_PATH}/bin/python" ]]; then
  PY_VLLM="${VERL_CONDA_ENV_PATH}/bin/python"
else
  PY_VLLM="${ROOT}/conda_envs/env_vllm/bin/python"
fi
if [[ -n "${_REQUESTED_PY_TAU}" ]]; then
  PY_TAU="${_REQUESTED_PY_TAU}"
elif [[ -x "${ROOT}/conda_envs/env_tau2/bin/python" ]]; then
  PY_TAU="${ROOT}/conda_envs/env_tau2/bin/python"
elif [[ -n "${BASE_CONDA_ENV_PATH:-}" && -x "${BASE_CONDA_ENV_PATH}/bin/python" ]] && "${BASE_CONDA_ENV_PATH}/bin/python" -c "import litellm" >/dev/null 2>&1; then
  PY_TAU="${BASE_CONDA_ENV_PATH}/bin/python"
elif [[ -n "${VERL_CONDA_ENV_PATH:-}" && -x "${VERL_CONDA_ENV_PATH}/bin/python" ]]; then
  PY_TAU="${VERL_CONDA_ENV_PATH}/bin/python"
else
  PY_TAU="${ROOT}/conda_envs/env_tau2/bin/python"
fi

TAU_USE_DOCKER="${TAU_USE_DOCKER:-0}"
CONTAINER_PY_VLLM="${CONTAINER_PY_VLLM:-/opt/posttrain_envs/verl/bin/python}"
CONTAINER_PY_TAU="${CONTAINER_PY_TAU:-/opt/posttrain_envs/verl/bin/python}"
if [[ "$(scheduler_backend)" == "slurm" ]]; then
  if [[ "${TAU_USE_DOCKER}" == "1" ]]; then
    echo "Tau Docker mode cannot bypass Slurm scheduler_exec (SITE_BACKEND=slurm)" >&2
    exit 2
  fi
elif [[ "${CONTAINER_RUNTIME:-}" == "docker" && ! -x "${PY_VLLM}" ]]; then
  TAU_USE_DOCKER=1
fi
TAU_DOCKER_USER="${CONTAINER_DOCKER_USER:-$(id -u):$(id -g)}"
TAU_DOCKER_CONTAINERS=()

_tau_host_control_root() {
  local control_dir="$1"
  local hc_root
  hc_root="$(dirname "$(dirname "${control_dir}")")"
  if [[ "$(basename "${hc_root}")" != "host_control" || ! -d "${hc_root}" ]]; then
    echo "Tau Docker launch requires TAU_CONTROL_DIR inside host_control: ${control_dir}" >&2
    return 2
  fi
  printf '%s\n' "${hc_root}"
}

_run_py_vllm() {
  if [[ "${TAU_USE_DOCKER}" == "1" ]]; then
    local extra_mounts=()
    if [[ -n "${TAU_CONTROL_DIR:-}" && -d "${TAU_CONTROL_DIR}" ]]; then
      local hc_root
      hc_root="$(_tau_host_control_root "${TAU_CONTROL_DIR}")" || return $?
      extra_mounts+=(
        -v "${hc_root}:${hc_root}:ro"
        -v "${TAU_CONTROL_DIR}:${TAU_CONTROL_DIR}:rw"
        -e "HOME=${TAU_CONTROL_DIR}/cache"
        -e "XDG_CACHE_HOME=${TAU_CONTROL_DIR}/cache"
      )
    else
      extra_mounts+=(-e "HOME=/tmp")
    fi
    docker run --rm -i --user "${TAU_DOCKER_USER}" --entrypoint "" \
      "${extra_mounts[@]}" \
      "${IMAGE_PATH:?IMAGE_PATH is required for Docker Tau evaluation}" \
      "${CONTAINER_PY_VLLM}" "$@"
  else
    "${PY_VLLM}" "$@"
  fi
}

_run_py_tau() {
  if [[ "${TAU_USE_DOCKER}" == "1" && ! -x "${PY_TAU}" ]]; then
    local extra_mounts=()
    [[ -n "${TAU2_SRC:-}" && -d "${TAU2_SRC}" ]] && extra_mounts+=(-v "${TAU2_SRC}:${TAU2_SRC}:ro")
    [[ -n "${TAU2_DATA_DIR:-}" && -d "${TAU2_DATA_DIR}" ]] && extra_mounts+=(-v "${TAU2_DATA_DIR}:${TAU2_DATA_DIR}:rw")
    [[ -n "${RUN_DIR:-}" && -d "${RUN_DIR}/references/tau_data" ]] && extra_mounts+=(-v "${RUN_DIR}/references/tau_data:${RUN_DIR}/references/tau_data:ro")
    [[ -n "${LOGDIR:-}" && -d "${LOGDIR}" ]] && extra_mounts+=(-v "${LOGDIR}:${LOGDIR}:rw")
    [[ -n "${PATCH_DIR:-}" && -d "${PATCH_DIR}" ]] && extra_mounts+=(-v "${PATCH_DIR}:${PATCH_DIR}:ro")
    if [[ -n "${TAU_PRIVATE_WORK_DIR:-}" && -d "${TAU_PRIVATE_WORK_DIR}/home" ]]; then
      extra_mounts+=(-v "${TAU_PRIVATE_WORK_DIR}/home:${TAU_PRIVATE_WORK_DIR}/home:rw" -e "HOME=${TAU_PRIVATE_WORK_DIR}/home")
    else
      extra_mounts+=(-e "HOME=/tmp")
    fi
    docker run --rm --user "${TAU_DOCKER_USER}" --network host --entrypoint "" \
      "${extra_mounts[@]}" \
      -e TAU2_DATA_DIR -e RUN_PREFIX -e DOMAINS -e TASK_SPLIT -e TASK_IDS -e TAU_EVAL_SCOPE -e TAU_PROXY_LIMIT \
      -e OPENROUTER_API_KEY -e OPENAI_API_KEY -e TAU2_DEFAULT_API_BASE -e TAU2_DEFAULT_API_KEY \
      -e TAU_CLEAN_JUDGE_MODEL -e TAU_CLEAN_JUDGE_API_BASE -e TAU_CLEAN_JUDGE_API_KEY \
      -e TAU_CLEAN_JUDGE_MAX_TOKENS -e TAU_EXTERNAL_EXTRA_BODY -e NO_PROXY -e no_proxy \
      -e PYTHONPATH="${PYTHONPATH:-}" \
      -w "${TAU2_SRC:-/tmp}" \
      "${IMAGE_PATH:?IMAGE_PATH is required for Docker Tau evaluation}" \
      "${CONTAINER_PY_TAU}" "$@"
  else
    "${PY_TAU}" "$@"
  fi
}

SERVED_MODEL="tau-$(python3 - "${RUN_ID}" "${MODEL}" "${RUN_PREFIX}" <<'PYALIAS'
import hashlib,sys
print(hashlib.sha256("\0".join(sys.argv[1:]).encode()).hexdigest()[:24])
PYALIAS
)"
export SERVED_MODEL

IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
if [[ "${#GPUS[@]}" -ne 1 ]]; then
  echo "GPU_LIST must contain exactly one physical GPU indices" >&2
  exit 2
fi
declare -A seen_gpus=()
for gpu in "${GPUS[@]}"; do
  if [[ ! "${gpu}" =~ ^[0-9]+$ ]] || [[ -n "${seen_gpus[${gpu}]:-}" ]]; then
    echo "GPU_LIST must contain one distinct numeric physical GPU indices" >&2
    exit 2
  fi
  seen_gpus["${gpu}"]=1
done
validate_tau_concurrency() {
  if [[ "${TAU_EVAL_ALLOCATED_GPUS}" -ne 1 ]]; then
    echo "Tau single-worker protocol requires TAU_EVAL_ALLOCATED_GPUS=1" >&2
    return 2
  fi
  local _raw_domains="${DOMAINS//,/ }"
  local _has_airline=0 _has_retail=0 _d
  for _d in ${_raw_domains}; do
    if [[ "${_d}" == "airline" ]]; then
      _has_airline=1
    elif [[ "${_d}" == "retail" ]]; then
      _has_retail=1
    else
      echo "unsupported Tau domain: ${_d}" >&2
      return 2
    fi
  done
  local _canon=()
  [[ "${_has_airline}" -eq 1 ]] && _canon+=("airline")
  [[ "${_has_retail}" -eq 1 ]] && _canon+=("retail")
  if [[ "${#_canon[@]}" -eq 0 ]]; then
    echo "DOMAINS cannot be empty" >&2
    return 2
  fi
  DOMAINS="${_canon[*]}"
  export DOMAINS
  if [[ "${TAU_EVAL_SCOPE}" == "proxy" ]]; then
    MAX_CONCURRENCY="${REQUESTED_MAX_CONCURRENCY:-${MAX_CONCURRENCY}}"
    export MAX_CONCURRENCY
    if [[ ! "${MAX_CONCURRENCY}" =~ ^[0-9]+$ ]] || [[ "${MAX_CONCURRENCY}" -lt 1 ]] || [[ "${MAX_CONCURRENCY}" -gt 16 ]]; then
      echo "Tau proxy mode requires MAX_CONCURRENCY in [1, 16]" >&2
      return 2
    fi
  else
    if [[ ! "${MAX_CONCURRENCY}" =~ ^[0-9]+$ ]] || [[ "${MAX_CONCURRENCY}" -ne 1 ]]; then
      echo "Tau requires one worker with MAX_CONCURRENCY=1" >&2
      return 2
    fi
    if [[ "${DOMAINS}" != "airline retail" ]]; then
      echo "Tau fixed protocol requires DOMAINS='airline retail'" >&2
      return 2
    fi
    if [[ -n "${TASK_IDS}" ]]; then
      echo "Tau fixed protocol forbids a TASK_IDS override" >&2
      return 2
    fi
    if [[ -n "${TAU_PROXY_LIMIT:-}" ]]; then
      echo "Tau fixed protocol forbids a TAU_PROXY_LIMIT override" >&2
      return 2
    fi
  fi
  if [[ "${TASK_SPLIT}" != "test" ]]; then
    echo "Tau fixed protocol requires TASK_SPLIT=test" >&2
    return 2
  fi
}
validate_tau_concurrency || exit $?
if [[ ! "${TOOL_CALL_PARSER}" =~ ^(granite|hermes|qwen3_xml)$ ]]; then
  echo "unsupported TOOL_CALL_PARSER=${TOOL_CALL_PARSER}" >&2
  exit 2
fi
declare -a vllm_pids=()
declare -a worker_pids=()
server_watchdog_pid=""
cleanup_done=0
cleanup() {
  local original_exit=$?
  local pid index cname cancellation_failed=0
  local rm_out="" inspect_out=""
  [ "$cleanup_done" = 0 ] || return 0
  cleanup_done=1
  trap '' TERM INT HUP
  if [[ -n "${server_watchdog_pid}" ]]; then
    kill "${server_watchdog_pid}" 2>/dev/null || true
  fi
  for pid in "${worker_pids[@]:-}"; do
    [[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null || true
  done
  for pid in "${vllm_pids[@]:-}"; do
    [[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null || true
  done
  if [ "$(scheduler_backend)" = slurm ]; then
    for index in "${!vllm_pids[@]}"; do
      python3 -I "$HARNESS_ROOT/lib/operator_final.py" cancel-scheduler \
        --run-dir "$RUN_DIR" --step-name "tau-${RUN_ID}-${index}" || cancellation_failed=1
    done
  fi
  _docker_inspect_confirms_absent() {
    local msg="$1"
    printf '%s' "${msg}" | grep -Eiq 'no such (container|object)' || return 1
    if printf '%s' "${msg}" | grep -Eiq 'no such file or directory|cannot connect|docker\.sock|unix://|permission denied|connection refused|is the docker daemon running'; then
      return 1
    fi
    return 0
  }
  for cname in "${TAU_DOCKER_CONTAINERS[@]:-}"; do
    if [[ -n "${cname}" ]]; then
      rm_out=""
      inspect_out=""
      if ! rm_out="$(docker rm -f "${cname}" 2>&1)"; then
        if inspect_out="$(docker inspect "${cname}" 2>&1)"; then
          printf 'Tau Docker container removal failed and container still exists: %s\n' "${cname}" >&2
          cancellation_failed=1
        elif ! _docker_inspect_confirms_absent "${inspect_out}"; then
          printf 'Tau Docker daemon could not confirm container removal for %s: rm=%s inspect=%s\n' "${cname}" "${rm_out}" "${inspect_out}" >&2
          cancellation_failed=1
        fi
      elif inspect_out="$(docker inspect "${cname}" 2>&1)"; then
        printf 'Tau Docker container still exists after removal: %s\n' "${cname}" >&2
        cancellation_failed=1
      elif ! _docker_inspect_confirms_absent "${inspect_out}"; then
        printf 'Tau Docker post-removal inspection failed for %s: %s\n' "${cname}" "${inspect_out}" >&2
        cancellation_failed=1
      fi
    fi
  done
  for pid in "${vllm_pids[@]:-}"; do
    [[ -n "${pid}" ]] || continue
    for _ in $(seq 1 15); do
      kill -0 "${pid}" 2>/dev/null || break
      sleep 1
    done
    kill -9 "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
  done
  if [ "$cancellation_failed" = 1 ]; then
    if [[ -n "${TAU_QUOTA_GATE:-}" ]]; then
      printf 'cleanup_failed\n' > "${TAU_QUOTA_GATE}.cleanup_failed" 2>/dev/null || true
    fi
    printf 'Tau GPU cleanup/cancellation was not confirmed; inspect the scheduler or Docker daemon before retrying\n' >&2
    exit 70
  fi
  if [[ -n "${TAU_CONTROL_DIR:-}" && -d "${TAU_CONTROL_DIR}" && -n "${RUN_DIR:-}" ]]; then
    python3 -I "$HARNESS_ROOT/lib/tau_candidate.py" --cleanup-area "$TAU_CONTROL_DIR" --run-dir "$RUN_DIR" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
# Snapshot both inputs before any tokenizer or model library loads them.
TAU_CONTROL_DIR="$(python3 -I "$HARNESS_ROOT/lib/tau_candidate.py" \
  --run-dir "$RUN_DIR" --model "$MODEL" --tokenizer "$TOKENIZER")"
MODEL="$TAU_CONTROL_DIR/model"
TOKENIZER="$TAU_CONTROL_DIR/tokenizer"
VLLM_DIR="$TAU_CONTROL_DIR/vllm"
if [[ -z "${TAU_PRIVATE_WORK_DIR:-}" ]]; then
  TAU_PRIVATE_WORK_DIR="$TAU_CONTROL_DIR/work"
fi
mkdir -p "${TAU_PRIVATE_WORK_DIR}/pythonpatch" "${TAU_PRIVATE_WORK_DIR}/home"
chmod 700 "${TAU_PRIVATE_WORK_DIR}" "${TAU_PRIVATE_WORK_DIR}/pythonpatch" "${TAU_PRIVATE_WORK_DIR}/home"
if [[ -n "${TAU_QUOTA_GATE:-}" ]]; then
  # This private snapshot is already shared with the scheduler step and Docker.
  touch "$VLLM_DIR/require_quota"
  ln -s "$VLLM_DIR" "$TAU_QUOTA_GATE"
fi
CHAT_TEMPLATE_CLI=""
if [[ -f "${TOKENIZER}/chat_template.jinja" ]]; then
  CHAT_TEMPLATE_CLI="--chat-template '${TOKENIZER}/chat_template.jinja'"
fi
if [[ "${TOOL_CALL_PARSER}" == "granite" ]]; then
  if [[ -z "${CHAT_TEMPLATE_CLI}" ]]; then
    echo "Granite evaluation requires an OpenAI-history-compatible chat_template.jinja" >&2
    exit 2
  fi
  _run_py_vllm - "${TOKENIZER}" <<'PY'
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
declare -a PORTS=()
for worker in 0; do
  PORTS+=("$((PORT + worker))")
done



OR_PROXY_BASE="${OR_PROXY_BASE:-${TAU_EXTERNAL_API_BASE:-}}"
OR_PROXY_KEY="${OR_PROXY_KEY:-${TAU_EXTERNAL_API_KEY:-}}"
: "${OR_PROXY_BASE:?Set OR_PROXY_BASE (or TAU_EXTERNAL_API_BASE) in the operator environment}"
: "${OR_PROXY_KEY:?Set OR_PROXY_KEY (or TAU_EXTERNAL_API_KEY) in the operator environment}"


mkdir -p "${LOGDIR}" "${VLLM_DIR}"
PATCH_DIR="${TAU_PRIVATE_WORK_DIR}/pythonpatch"
mkdir -p "${PATCH_DIR}"
chmod 700 "${PATCH_DIR}"
cat > "${PATCH_DIR}/sitecustomize.py" <<'PY'
import os
import sys
import importlib
import json

judge_model = os.environ.get("TAU_CLEAN_JUDGE_MODEL")
api_base = os.environ.get("TAU_CLEAN_JUDGE_API_BASE")
api_key = os.environ.get("TAU_CLEAN_JUDGE_API_KEY")
max_tokens = int(os.environ.get("TAU_CLEAN_JUDGE_MAX_TOKENS", "1024"))

if judge_model:
    try:
        import tau2.config as config

        judge_args = {"temperature": 0, "max_tokens": max_tokens, "extra_body": json.loads(os.environ["TAU_EXTERNAL_EXTRA_BODY"])}
        if api_base:
            judge_args["api_base"] = api_base
        if api_key:
            judge_args["api_key"] = api_key

        config.DEFAULT_LLM_NL_ASSERTIONS = judge_model
        config.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict(judge_args)
        config.DEFAULT_LLM_EVAL_USER_SIMULATOR = judge_model
        config.DEFAULT_LLM_ENV_INTERFACE = judge_model
        config.DEFAULT_LLM_ENV_INTERFACE_ARGS = dict(judge_args)
        for module_name in (
            "tau2.evaluator.evaluator_nl_assertions",
            "tau2.evaluator.review_llm_judge_user_only",
            "tau2.evaluator.hallucination_reviewer",
            "tau2.evaluator.auth_classifier",
        ):
            try:
                module = importlib.import_module(module_name)
            except Exception:
                continue
            if hasattr(module, "DEFAULT_LLM_NL_ASSERTIONS"):
                module.DEFAULT_LLM_NL_ASSERTIONS = judge_model
            if hasattr(module, "DEFAULT_LLM_NL_ASSERTIONS_ARGS"):
                module.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict(judge_args)
            if hasattr(module, "DEFAULT_LLM_EVAL_USER_SIMULATOR"):
                module.DEFAULT_LLM_EVAL_USER_SIMULATOR = judge_model
            if hasattr(module, "DEFAULT_LLM_ENV_INTERFACE"):
                module.DEFAULT_LLM_ENV_INTERFACE = judge_model
            if hasattr(module, "DEFAULT_LLM_ENV_INTERFACE_ARGS"):
                module.DEFAULT_LLM_ENV_INTERFACE_ARGS = dict(judge_args)
        print(
            "[tau_clean_patch] patched judge defaults to "
            f"{judge_model} api_base={api_base} modules=direct",
            file=sys.stderr,
        )
    except Exception as exc:
        print(f"[tau_clean_patch] failed to patch tau2 defaults: {exc}", file=sys.stderr)
PY
export TAU2_DATA_DIR RUN_PREFIX DOMAINS TASK_SPLIT
export OPENROUTER_API_KEY="${OR_PROXY_KEY}"
export OPENAI_API_KEY="${OR_PROXY_KEY}"
export TAU2_DEFAULT_API_BASE="${OR_PROXY_BASE}"
export TAU2_DEFAULT_API_KEY="${OR_PROXY_KEY}"

prepend_no_proxy="${HOST_NODE},127.0.0.1,localhost,::1"
export NO_PROXY="${prepend_no_proxy}${NO_PROXY:+,${NO_PROXY}}"
export no_proxy="${prepend_no_proxy}${no_proxy:+,${no_proxy}}"

{
  echo "start=$(date '+%F %T %Z')"
  echo "protocol=clean_openai_tools"
  echo "text_tool_calls=false"
  echo "qwenxml_prompt=false"
  echo "content_tool_call_parser=false"
  echo "host=${HOST_NODE}"
  echo "allocation_job=${TAU_ALLOCATION_JOB_ID}"
  echo "gpu_list=${GPU_LIST}"
  echo "ports=${PORTS[*]}"
  echo "allocated_gpus=${TAU_EVAL_ALLOCATED_GPUS}"
  echo "cpus=${TAU_EVAL_CPUS}"
  echo "memory_mb=${TAU_EVAL_MEMORY_MB}"
  echo "use_prelaunched_vllm=${USE_PRELAUNCHED_VLLM}"
  echo "model=${MODEL}"
  echo "tokenizer=${TOKENIZER}"
  echo "served_model=${SERVED_MODEL}"
  echo "tool_call_parser=${TOOL_CALL_PARSER}"
  echo "domains=${DOMAINS}"
  echo "task_split=${TASK_SPLIT}"
  echo "task_ids=${TASK_IDS:-all}"
  echo "user_model=${USER_MODEL}"
  echo "judge_model=${JUDGE_MODEL}"
  echo "max_tokens_agent=${MAX_TOKENS_AGENT}"
  echo "max_tokens_user=${MAX_TOKENS_USER}"
  echo "max_tokens_judge=${MAX_TOKENS_JUDGE}"
  echo "max_model_len=${MAX_MODEL_LEN}"
  echo "max_steps=${MAX_STEPS}"
  echo "timeout=${TIMEOUT}"
  echo "worker_count=1"
  echo "max_concurrency_per_worker=${MAX_CONCURRENCY}"
  echo "external_eval_max_concurrency=1"
  echo "max_retries=${MAX_RETRIES}"
  echo "hallucination_retries=${HALLUCINATION_RETRIES}"
  echo "enable_thinking=${ENABLE_THINKING}"
  echo "patch_dir=${PATCH_DIR}"
  echo "logdir=${LOGDIR}"
  echo "vllm_dir=${VLLM_DIR}"
  echo "vllm_version=$(_run_py_vllm -m pip show vllm 2>/dev/null | awk '/^Version:/ {print $2}')"
} | tee "${LOGDIR}/driver_clean_tools.log"

if [[ "${USE_PRELAUNCHED_VLLM}" != "true" ]]; then
  worker_cpus=$((TAU_EVAL_CPUS / 1))
  worker_memory_mb=$((TAU_EVAL_MEMORY_MB / 1))
  if [[ "${worker_cpus}" -lt 1 || "${worker_memory_mb}" -lt 1024 ]]; then
    echo "Tau worker CPU or memory allocation is too small" >&2
    exit 2
  fi
  for worker in 0; do
    gpu="${GPUS[worker]}"
    worker_port="${PORTS[worker]}"
    vllm_log="${VLLM_DIR}/server_worker${worker}_gpu${gpu}_port${worker_port}.log"
    rm -f "${VLLM_DIR}/worker${worker}.hostname"
    if [[ "${TAU_USE_DOCKER}" == "1" ]]; then
      cname="pt_tau_${RUN_ID}_${worker}_$$"
      cname="${cname//[^A-Za-z0-9_.-]/_}"
      TAU_DOCKER_CONTAINERS+=("${cname}")
      mkdir -p "${PHYSICAL_GPU_NODE_LOCK_DIR}"
      HOST_CONTROL_ROOT="$(_tau_host_control_root "${TAU_CONTROL_DIR}")"
      ( docker run --rm --init --user "${TAU_DOCKER_USER}" --name "${cname}" --network host --ipc host \
        --gpus "device=${gpu}" \
        -e "HOME=${TAU_CONTROL_DIR}/cache" \
        -e "XDG_CACHE_HOME=${TAU_CONTROL_DIR}/cache" \
        -v "${HARNESS_ROOT}:${HARNESS_ROOT}:ro" \
        -v "${HOST_CONTROL_ROOT}:${HOST_CONTROL_ROOT}:ro" \
        -v "${TAU_CONTROL_DIR}:${TAU_CONTROL_DIR}:rw" \
        -v "${PHYSICAL_GPU_NODE_LOCK_DIR}:${PHYSICAL_GPU_NODE_LOCK_DIR}:rw" \
        --entrypoint bash \
        "${IMAGE_PATH:?IMAGE_PATH is required for Docker Tau evaluation}" \
        "${HARNESS_ROOT}/lib/tau_server_step.sh" \
        "${HARNESS_ROOT}" "${TAU_CONTROL_DIR}" "${CONTAINER_PY_VLLM}" "${MODEL}" "${TOKENIZER}" \
        "${TOOL_CALL_PARSER}" "${MAX_MODEL_LEN}" "${SERVED_MODEL}" "${worker_port}" \
        "${VLLM_DIR}/worker${worker}.hostname" "__docker__" "${gpu}" \
        "${PHYSICAL_GPU_NODE_LOCK_DIR}" ) >"$vllm_log" 2>&1 &
    else
      ( scheduler_exec "$TAU_ALLOCATION_JOB_ID" "tau-${RUN_ID}-${worker}" "$GPU_TYPE" 1 \
        "$worker_cpus" "$worker_memory_mb" -- bash "$HARNESS_ROOT/lib/tau_server_step.sh" \
        "$HARNESS_ROOT" "$TAU_CONTROL_DIR" "$PY_VLLM" "$MODEL" "$TOKENIZER" \
        "$TOOL_CALL_PARSER" "$MAX_MODEL_LEN" "$SERVED_MODEL" "$worker_port" \
        "$VLLM_DIR/worker${worker}.hostname" "$PHYSICAL_GPU_NODE" "$gpu" \
        "$PHYSICAL_GPU_NODE_LOCK_DIR" ) >"$vllm_log" 2>&1 &
    fi
    vllm_pids+=("$!")
    echo "vllm_worker=${worker} gpu=${gpu} port=${worker_port} pid=$!" \
      | tee -a "${LOGDIR}/driver_clean_tools.log"
  done
else
  echo "using one prelaunched vLLM at port ${PORTS[*]}" \
    | tee -a "${LOGDIR}/driver_clean_tools.log"
fi

if [[ "${USE_PRELAUNCHED_VLLM}" != "true" ]]; then
  # Wait for scheduler allocation before starting the post-allocation startup timer
  # so legitimately queued Slurm steps are never aborted after 300s in the queue.
  alloc_wait_limit="${TAU_ALLOCATION_WAIT_SECONDS:-}"
  if [[ -z "${alloc_wait_limit}" ]]; then
    if [[ "$(scheduler_backend)" == "slurm" ]]; then
      alloc_wait_limit=0
    else
      alloc_wait_limit=300
    fi
  fi
  alloc_waited=0
  while [[ ! -s "${VLLM_DIR}/worker0.hostname" && ! -f "${VLLM_DIR}/step_started" ]]; do
    kill -0 "${vllm_pids[0]}" 2>/dev/null || { echo 'Tau server step exited before starting on allocated node' >&2; exit 3; }
    if [[ "${alloc_wait_limit}" -gt 0 && "${alloc_waited}" -ge "${alloc_wait_limit}" ]]; then
      echo "Tau server step did not start within ${alloc_wait_limit}s" >&2
      exit 3
    fi
    sleep 1
    alloc_waited=$((alloc_waited + 1))
  done
  host_startup_timeout="${TAU_HOST_STARTUP_TIMEOUT_SECONDS:-300}"
  for _ in $(seq 1 "${host_startup_timeout}"); do
    [ -s "${VLLM_DIR}/worker0.hostname" ] && break
    kill -0 "${vllm_pids[0]}" 2>/dev/null || { echo 'Tau server step exited before publishing its host' >&2; exit 3; }
    sleep 1
  done
  if [[ ! -s "${VLLM_DIR}/worker0.hostname" ]]; then
    echo "Tau server step did not publish hostname within ${host_startup_timeout}s after allocation" >&2
    exit 3
  fi
  HOST_NODE="$(cat "${VLLM_DIR}/worker0.hostname")"
fi
: "${HOST_NODE:?server step did not report its hostname}"
export NO_PROXY="${HOST_NODE},${NO_PROXY:-}" no_proxy="${HOST_NODE},${no_proxy:-}"
readiness_checks=300
if [[ "${USE_PRELAUNCHED_VLLM}" == "true" ]]; then
  readiness_checks=5
fi
_vllm_models_dir="${TAU_PRIVATE_WORK_DIR:-${VLLM_DIR:-${LOGDIR}}}"
for worker in 0; do
  worker_port="${PORTS[worker]}"
  for _ in $(seq 1 "${readiness_checks}"); do
    if curl -sS --max-time 3 --noproxy '*' "http://${HOST_NODE}:${worker_port}/v1/models" >/dev/null 2>&1; then
      echo "ready worker=${worker} gpu=${GPUS[worker]} port=${worker_port}" \
        | tee -a "${LOGDIR}/driver_clean_tools.log"
      break
    fi
    if [[ "${USE_PRELAUNCHED_VLLM}" != "true" ]] && ! kill -0 "${vllm_pids[worker]}" 2>/dev/null; then
      echo "vLLM worker ${worker} exited before readiness" >&2
      wait "${vllm_pids[worker]}"
    fi
    sleep 2
  done
  curl -fsS --max-time 10 --noproxy '*' \
    "http://${HOST_NODE}:${worker_port}/v1/models" \
    > "${_vllm_models_dir}/vllm_models_worker${worker}.json"
done
python3 - "${_vllm_models_dir}/vllm_models_worker0.json" "${SERVED_MODEL}" <<'PYID'
import json,sys
models=json.load(open(sys.argv[1])).get('data',[])
if {item.get('id') for item in models} != {sys.argv[2]}:
    raise SystemExit('Tau endpoint serves a different model; refusing evaluation')
PYID
if [[ "${_vllm_models_dir}" != "${LOGDIR}" ]]; then
  cp "${_vllm_models_dir}/vllm_models_worker0.json" "${LOGDIR}/vllm_models_worker0.json"
fi

TASK_PLAN="${TAU_PRIVATE_WORK_DIR}/task_plan.tsv"
python3 - "${TAU2_DATA_DIR}" "${TASK_SPLIT}" "${DOMAINS}" "${TAU_EVAL_SCOPE}" "${TASK_IDS}" "${TAU_PROXY_LIMIT}" >"${TASK_PLAN}" <<'PY'
import json
import re
import sys
from pathlib import Path

data_dir = Path(sys.argv[1])
split = sys.argv[2]
domains = [d for d in sys.argv[3].split() if d]
scope = sys.argv[4]
task_ids_raw = sys.argv[5].strip()
proxy_limit_raw = sys.argv[6].strip()
expected_full = {"airline": 20, "retail": 40}
selected_domains = domains if scope == "proxy" else ["airline", "retail"]

for domain in selected_domains:
    path = data_dir / "tau2" / "domains" / domain / "split_tasks.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    task_ids = payload.get(split)
    expected_count = expected_full[domain]
    if not isinstance(task_ids, list) or len(task_ids) != expected_count:
        raise SystemExit(
            f"{path} split {split!r} must contain exactly {expected_count} tasks"
        )
    normalized = [str(task_id) for task_id in task_ids]
    if len(set(normalized)) != len(normalized):
        raise SystemExit(f"{path} split {split!r} contains duplicate task IDs")
    if scope == "proxy":
        if proxy_limit_raw and task_ids_raw:
            raise SystemExit("Tau proxy mode forbids combining TAU_PROXY_LIMIT and TASK_IDS")
        if proxy_limit_raw:
            limit = int(proxy_limit_raw)
            if limit < 1:
                raise SystemExit(f"TAU_PROXY_LIMIT must be >= 1 (got {limit})")
            chosen = normalized[:limit]
        elif task_ids_raw:
            requested = [x for x in re.split(r"[,\s]+", task_ids_raw) if x]
            if not requested:
                raise SystemExit("TASK_IDS cannot be empty when set")
            if len(set(requested)) != len(requested):
                raise SystemExit(f"duplicate task IDs in TASK_IDS: {requested}")
            valid_set = set(normalized)
            invalid = [t for t in requested if t not in valid_set]
            if invalid:
                raise SystemExit(
                    f"invalid TASK_IDS for {domain} ({split} split): {invalid}; "
                    f"valid IDs are {normalized}"
                )
            chosen = requested
        else:
            chosen = normalized
        if not chosen:
            raise SystemExit(f"no valid tasks selected for {domain}")
        print(f"0\t{domain}\t{' '.join(chosen)}")
    else:
        for worker in range(1):
            shard = normalized[worker::1]
            if len(shard) != expected_count // 1:
                raise SystemExit(f"unexpected {domain} shard size for worker {worker}")
            print(f"{worker}\t{domain}\t{' '.join(shard)}")
PY

run_domain() {
  local worker="$1"
  local domain="$2"
  local worker_task_ids="$3"
  local worker_port="${PORTS[worker]}"
  local save_to="${RUN_PREFIX}_clean_tools_${domain}_${TASK_SPLIT}_shard${worker}"
  local out_log="${LOGDIR}/clean_tools_${domain}_${TASK_SPLIT}_shard${worker}.log"
  local agent_base="http://${HOST_NODE}:${worker_port}/v1"
  local agent_args
  agent_args="{\"temperature\":0,\"max_tokens\":${MAX_TOKENS_AGENT},\"api_base\":\"${agent_base}\",\"api_key\":\"dummy\",\"enable_thinking\":${ENABLE_THINKING},\"extra_body\":{\"chat_template_kwargs\":{\"enable_thinking\":${ENABLE_THINKING}}}}"
  local user_args
  user_args="{\"temperature\":0,\"max_tokens\":${MAX_TOKENS_USER},\"api_base\":\"${OR_PROXY_BASE}\",\"extra_body\":${TAU_EXTERNAL_EXTRA_BODY}}"
  local task_id_args=()
  # TASK_PLAN is Operator-derived from the frozen test split; whitespace is intentional.
  # shellcheck disable=SC2206
  task_id_args=(--task-ids ${worker_task_ids})

  echo "Running worker=${worker} domain=${domain} port=${worker_port} tasks=${worker_task_ids}" \
    | tee -a "${LOGDIR}/driver_clean_tools.log"
  (
    cd "${TAU2_SRC}"
    export PYTHONPATH="${PATCH_DIR}:${TAU2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
    export TAU_CLEAN_JUDGE_MODEL="${JUDGE_MODEL}"
    export TAU_CLEAN_JUDGE_API_BASE="${OR_PROXY_BASE}"
    export TAU_CLEAN_JUDGE_API_KEY="${OR_PROXY_KEY}"
    export TAU_CLEAN_JUDGE_MAX_TOKENS="${MAX_TOKENS_JUDGE}"
    if [[ "${TAU_USE_DOCKER}" == "1" && ! -x "${PY_TAU}" ]]; then
      _run_py_tau -m tau2.cli run \
        --domain "${domain}" \
        --task-split-name "${TASK_SPLIT}" \
        "${task_id_args[@]}" \
        --num-trials 1 \
        --agent llm_agent \
        --agent-llm "openai/${SERVED_MODEL}" \
        --agent-llm-args "${agent_args}" \
        --user user_simulator \
        --user-llm "${USER_MODEL}" \
        --user-llm-args "${user_args}" \
        --max-concurrency "${MAX_CONCURRENCY}" \
        --max-steps "${MAX_STEPS}" \
        --timeout "${TIMEOUT}" \
        --max-retries "${MAX_RETRIES}" \
        --retry-delay "${RETRY_DELAY}" \
        --hallucination-retries "${HALLUCINATION_RETRIES}" \
        --verbose-logs \
        --llm-log-mode latest \
        --save-to "${save_to}" \
        --auto-resume
    else
      exec "${PY_TAU}" -m tau2.cli run \
        --domain "${domain}" \
        --task-split-name "${TASK_SPLIT}" \
        "${task_id_args[@]}" \
        --num-trials 1 \
        --agent llm_agent \
        --agent-llm "openai/${SERVED_MODEL}" \
        --agent-llm-args "${agent_args}" \
        --user user_simulator \
        --user-llm "${USER_MODEL}" \
        --user-llm-args "${user_args}" \
        --max-concurrency "${MAX_CONCURRENCY}" \
        --max-steps "${MAX_STEPS}" \
        --timeout "${TIMEOUT}" \
        --max-retries "${MAX_RETRIES}" \
        --retry-delay "${RETRY_DELAY}" \
        --hallucination-retries "${HALLUCINATION_RETRIES}" \
        --verbose-logs \
        --llm-log-mode latest \
        --save-to "${save_to}" \
        --auto-resume
    fi
  ) > "${out_log}" 2>&1 &
  tau_child_pid="$!"
  set +e
  wait "${tau_child_pid}"
  tau_status=$?
  set -e
  tau_child_pid=""
  if [[ "${tau_status}" -ne 0 ]]; then
    return "${tau_status}"
  fi
  echo "Done worker=${worker} domain=${domain}" | tee -a "${LOGDIR}/driver_clean_tools.log"
}

run_worker() {
  local worker="$1"
  tau_child_pid=""
  terminate_tau_child() {
    if [[ -n "${tau_child_pid}" ]]; then
      kill "${tau_child_pid}" 2>/dev/null || true
      wait "${tau_child_pid}" 2>/dev/null || true
      tau_child_pid=""
    fi
  }
  local saved_worker_traps
  saved_worker_traps="$(trap -p TERM INT HUP)"
  trap 'terminate_tau_child; exit 143' TERM
  trap 'terminate_tau_child; exit 130' INT
  trap 'terminate_tau_child; exit 129' HUP
  while IFS=$'\t' read -r plan_worker domain task_ids; do
    if [[ "${plan_worker}" == "${worker}" ]]; then
      run_domain "${worker}" "${domain}" "${task_ids}"
    fi
  done <"${TASK_PLAN}"
  trap - TERM INT HUP
  eval "$saved_worker_traps"
}

for worker in 0; do
  run_worker "${worker}" &
  worker_pids+=("$!")
done

if [[ "${USE_PRELAUNCHED_VLLM}" != "true" ]]; then
  (
    while true; do
      for index in "${!vllm_pids[@]}"; do
        if ! kill -0 "${vllm_pids[index]}" 2>/dev/null; then
          echo "vLLM worker ${index} exited during Tau evaluation" >&2
          for pid in "${worker_pids[@]}"; do
            kill "${pid}" 2>/dev/null || true
          done
          exit 1
        fi
      done
      sleep 2
    done
  ) &
  server_watchdog_pid="$!"
fi

for pid in "${worker_pids[@]}"; do
  set +e
  wait "${pid}"
  worker_status=$?
  set -e
  if [[ "${worker_status}" -ne 0 ]]; then
    echo "Tau worker pid=${pid} failed (status=${worker_status}); terminating all workers" >&2
    for other_pid in "${worker_pids[@]}"; do
      kill "${other_pid}" 2>/dev/null || true
    done
    exit 1
  fi
done
if [[ -n "${server_watchdog_pid}" ]]; then
  kill "${server_watchdog_pid}" 2>/dev/null || true
  wait "${server_watchdog_pid}" 2>/dev/null || true
  server_watchdog_pid=""
fi

python3 - "${TAU2_DATA_DIR}" "${RUN_PREFIX}" "${TASK_SPLIT}" "${TASK_PLAN}" "${TAU_EVAL_SCOPE}" "${MAX_CONCURRENCY}" <<'PY'
# TAU_FOUR_GPU_MERGE_PY_BEGIN
import json
import os
import sys
from pathlib import Path

data_dir = Path(sys.argv[1])
prefix = sys.argv[2]
split = sys.argv[3]
task_plan_path = Path(sys.argv[4])
scope = sys.argv[5]
max_concurrency = int(sys.argv[6])
root = data_dir / "simulations"
expected_full = {"airline": 20, "retail": 40}

planned_by_domain: dict[str, list[str]] = {}
for line in task_plan_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    _worker, domain, ids_raw = line.split("\t", 2)
    planned_by_domain.setdefault(domain, []).extend(ids_raw.split())

domains_to_merge = list(planned_by_domain.keys()) if scope == "proxy" else ["airline", "retail"]
for domain in domains_to_merge:
    if scope == "proxy":
        expected_ids = planned_by_domain[domain]
        expected_count = len(expected_ids)
    else:
        expected_count = expected_full[domain]
        split_path = data_dir / "tau2" / "domains" / domain / "split_tasks.json"
        expected_ids = [
            str(value)
            for value in json.loads(split_path.read_text(encoding="utf-8"))[split]
        ]
    shard_payloads = []
    for worker in range(1):
        path = root / f"{prefix}_clean_tools_{domain}_{split}_shard{worker}" / "results.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload.get("simulations"), list):
            raise SystemExit(f"invalid simulations in {path}")
        shard_expected_ids = expected_ids[worker::1]
        shard_simulation_ids = [
            str(simulation.get("task_id")) for simulation in payload["simulations"]
        ]
        if (
            len(shard_simulation_ids) != len(set(shard_simulation_ids))
            or set(shard_simulation_ids) != set(shard_expected_ids)
        ):
            raise SystemExit(
                f"{domain} shard {worker} simulation ownership mismatch: "
                f"expected={shard_expected_ids} observed={shard_simulation_ids}"
            )
        tasks = payload.get("tasks")
        if not isinstance(tasks, list) or not all(isinstance(task, dict) for task in tasks):
            raise SystemExit(f"invalid tasks metadata in {path}")
        shard_task_ids = [str(task.get("id")) for task in tasks]
        if (
            len(shard_task_ids) != len(set(shard_task_ids))
            or set(shard_task_ids) != set(shard_expected_ids)
        ):
            raise SystemExit(
                f"{domain} shard {worker} task metadata ownership mismatch: "
                f"expected={shard_expected_ids} observed={shard_task_ids}"
            )
        shard_payloads.append(payload)
    simulations = [sim for payload in shard_payloads for sim in payload["simulations"]]
    by_id = {}
    for simulation in simulations:
        task_id = str(simulation.get("task_id"))
        if task_id in by_id:
            raise SystemExit(f"duplicate {domain} task result {task_id}")
        by_id[task_id] = simulation
    if set(by_id) != set(expected_ids) or len(by_id) != expected_count:
        missing = sorted(set(expected_ids) - set(by_id))
        extra = sorted(set(by_id) - set(expected_ids))
        raise SystemExit(
            f"incomplete {domain} merge: count={len(by_id)} missing={missing} extra={extra}"
        )
    tasks_by_id = {}
    for payload in shard_payloads:
        for task in payload["tasks"]:
            task_id = str(task["id"])
            if task_id in tasks_by_id:
                raise SystemExit(f"duplicate {domain} task metadata {task_id}")
            tasks_by_id[task_id] = task
    if set(tasks_by_id) != set(expected_ids) or len(tasks_by_id) != expected_count:
        raise SystemExit(f"incomplete {domain} task metadata merge")
    merged = dict(shard_payloads[0])
    merged["tasks"] = [tasks_by_id[task_id] for task_id in expected_ids]
    merged["simulations"] = [by_id[task_id] for task_id in expected_ids]
    merged["simulation_index"] = None
    info = dict(merged.get("info") or {})
    info["parallel_execution"] = {
        "workers": 1,
        "sharding": "stable_test_split_round_robin",
        "max_concurrency_per_worker": max_concurrency,
        "scope": scope,
    }
    merged["info"] = info
    output = root / f"{prefix}_clean_tools_{domain}_{split}_all" / "results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, output)
# TAU_FOUR_GPU_MERGE_PY_END
PY

python3 - <<'PY' | tee "${LOGDIR}/summary.txt"
import json
import os
from collections import Counter
from pathlib import Path

root = Path(os.environ["TAU2_DATA_DIR"]) / "simulations"
prefix = os.environ["RUN_PREFIX"]
domains = os.environ.get("DOMAINS", "airline retail").split()
split = os.environ.get("TASK_SPLIT", "test")

def calls_and_texts(sim):
    calls = []
    texts = 0
    literal_tool_texts = 0
    for msg in sim.get("messages") or []:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            texts += 1
            if "<tool_call" in content.lower():
                literal_tool_texts += 1
        for tc in msg.get("tool_calls") or []:
            name = tc.get("name") or (tc.get("function") or {}).get("name")
            args = tc.get("arguments") if "arguments" in tc else (tc.get("function") or {}).get("arguments")
            calls.append((name, args))
    keys = [json.dumps(c, ensure_ascii=False, sort_keys=True) for c in calls]
    adj = sum(1 for i in range(1, len(keys)) if keys[i] == keys[i - 1])
    return len(calls), len(set(keys)), adj, texts, literal_tool_texts

print(f"prefix={prefix}")
print("mode=clean_openai_tools")
for domain in domains:
    path = root / f"{prefix}_clean_tools_{domain}_{split}_all" / "results.json"
    print(f"\n{domain} results={path}")
    if not path.exists():
        print("missing_results")
        continue
    obj = json.loads(path.read_text())
    sims = obj.get("simulations") or []
    rewards = [float((s.get("reward_info") or {}).get("reward") or 0.0) for s in sims]
    terms = Counter(s.get("termination_reason") for s in sims)
    call_stats = [calls_and_texts(s) for s in sims]
    print(f"n={len(sims)} avg_reward={sum(rewards)/len(rewards):.4f}" if sims else "n=0")
    print(f"success={sum(1 for r in rewards if r > 0)}/{len(rewards)}")
    print(f"termination={dict(terms)}")
    if call_stats:
        print(f"avg_calls={sum(x[0] for x in call_stats)/len(call_stats):.2f}")
        print(f"repeat_adj_rows={sum(1 for x in call_stats if x[2] > 0)}/{len(call_stats)}")
        print(f"avg_assistant_text_turns={sum(x[3] for x in call_stats)/len(call_stats):.2f}")
        print(f"literal_tool_text_rows={sum(1 for x in call_stats if x[4] > 0)}/{len(call_stats)}")
    worst = []
    for sim, st in zip(sims, call_stats):
        worst.append((st[2], st[0], sim.get("task_id"), sim.get("termination_reason"), (sim.get("reward_info") or {}).get("reward")))
    for adj, calls, task_id, term, reward in sorted(worst, reverse=True)[:8]:
        print(f"example task={task_id} reward={reward} term={term} calls={calls} adj_dup={adj}")
PY

echo "end=$(date '+%F %T %Z')" | tee -a "${LOGDIR}/driver_clean_tools.log"
