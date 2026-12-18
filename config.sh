#!/usr/bin/env bash

# Native post-training environment defaults for this cluster.

ENVIRONMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${ENVIRONMENT_DIR}/.." && pwd)"
USER_HOME="${HOME:-}"
if [ -z "$USER_HOME" ]; then
  USER_HOME="$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6)"
fi
USER_HOME="${USER_HOME:-/tmp}"

# Machine-local settings, then the typed site file, then the defaults in this
# file.  Precedence, highest first:
#
#   caller environment > site file > config.local.sh > defaults here
#
# config.local.sh keeps caller overrides with `PT_X="${PT_X:-local-default}"`,
# and the site file is applied after it, so a short name a site file sets
# replaces whatever config.local.sh chose -- unless the caller chose it.

# ---------------------------------------------------------------------------
# Site variables: PT_*
#
# Everything a site or an operator types is PT_*, short and in one namespace;
# docs/environment-variables.md publishes exactly that surface.  The long
# historical names below are this environment's own plumbing -- PT_* is translated
# into them once, here, and published back at the end of this file so a child
# process sees the same choice.
#
# An old name still works when its PT_ name is not set, so a config.local.sh
# written before the rename keeps running.  When both are set, PT_ wins.
# ---------------------------------------------------------------------------

_pt_fail() {
  printf 'config: %s\n' "$*" >&2
  exit 1
}

# PT_ name -> plumbing name.  tests/test_env_reference.py keeps this list and
# the documentation in step.
_PT_PAIRS=(
  "PT_SITE POSTTRAIN_SITE"
  "PT_CONFIG POSTTRAIN_CONFIG"
  "PT_ROOT POSTTRAIN_ROOT"
  "PT_RUNS RUN_ROOT"
  "PT_IMAGE IMAGE_PATH"
  "PT_MODELS BASE_MODEL_ROOT"
  "PT_MODEL DEFAULT_BASE_MODEL"
  "PT_BACKEND SITE_BACKEND"
  "PT_PARTITION SITE_PARTITION"
  "PT_GPU_TYPE GPU_TYPE"
  "PT_GPU_STRENGTH SITE_GPU_STRENGTH"
  "PT_GPU_PIN REQUIRE_PHYSICAL_GPU_BINDING"
  "PT_GPU_WAIT PHYSICAL_GPU_WAIT_POLL_SECONDS"
  "PT_GPU_LOCK_DIR PHYSICAL_GPU_NODE_LOCK_DIR"
  "PT_GPU_DEV_ROOT PHYSICAL_GPU_DEVICE_ROOT"
  "PT_CPUS_PER_GPU DEFAULT_CPUS_PER_GPU"
  "PT_MEM_PER_GPU DEFAULT_MEM_PER_GPU_MB"
  "PT_OVERLAY OVERLAY_MODE"
  "PT_OVERLAY_SIZE_MB PERSISTENT_OVERLAY_SIZE_MB"
  "PT_CONTAINER CONTAINER_RUNTIME"
  "PT_NET CONTAINER_NETWORK_ISOLATION"
  "PT_AGENT_NET AGENT_NETWORK_MODE"
  "PT_SINGULARITY_BIN SINGULARITY_BIN_DIR"
  "PT_PROXY NETWORK_PROXY_URL"
  "PT_NO_PROXY NETWORK_NO_PROXY"
  "PT_QUOTA_INTERVAL GPU_QUOTA_RECONCILE_INTERVAL_SECONDS"
  "PT_QUOTA_GRACE GPU_QUOTA_MISSING_GRACE_SECONDS"
  "PT_QUOTA_RETRY GPU_QUOTA_QUERY_ERROR_GRACE_SECONDS"
  "PT_HF_CACHE HF_CACHE_PROXY_CACHE_DIR"
  "PT_HF_PROXY HF_CACHE_PROXY_HTTP_PROXY"
  "PT_ENV_VERL VERL_CONDA_ENV_PATH"
  "PT_ENV_BASE BASE_CONDA_ENV_PATH"
  "PT_SRC_VERL VERL_SRC_PATH"
  "PT_SRC_LF LLAMA_FACTORY_SRC_PATH"
  "PT_CUDA CUDA_TOOLKIT_PATH"
  "PT_CONDA_ROOT CONDA_ROOT_PATH"
  "PT_AGENT_BIN AGENT_RUNTIME_ROOT"
  "PT_AGENT_KEYS AGENT_CREDENTIAL_ROOT"
  "PT_CODEX CODEX_VENDOR_PATH"
  "PT_CODEX_BIND ENABLE_CODEX_BIND"
  "PT_CODEX_AUTH CODEX_AUTH_PATH"
  "PT_CODEX_KEY CODEX_API_KEY_PATH"
  "PT_CLAUDE CLAUDE_CODE_PATH"
  "PT_CLAUDE_AUTH CLAUDE_AUTH_PATH"
  "PT_CLAUDE_AUTH_MODE CLAUDE_AUTH_MODE"
  "PT_CLAUDE_URL CLAUDE_BASE_URL"
  "PT_DSH_NODE DSH_NODE_PATH"
  "PT_DSH DSH_RUNTIME_PATH"
  "PT_DSH_AUTH DSH_AUTH_PATH"
  "PT_DSH_URL DSH_BASE_URL"
  "PT_DSH_PATCH DSH_PATCH_PATH"
  "PT_GROK GROK_CLI_PATH"
  "PT_GROK_AUTH GROK_AUTH_PATH"
  "PT_GROK_KEY GROK_API_KEY_PATH"
  "PT_GROK_URL GROK_BASE_URL"
  "PT_AGY ANTIGRAVITY_PATH"
  "PT_AGY_AUTH ANTIGRAVITY_AUTH_PATH"
  "PT_AGY_URL ANTIGRAVITY_BASE_URL"
  "PT_AGY_MODEL_PREFIX ANTIGRAVITY_MODEL_PREFIX"
  "PT_MAX_CODE_BYTES MAX_FROZEN_CODE_BYTES"
  "PT_MAX_DATA_BYTES MAX_APPROVED_DATA_BYTES"
  "PT_FORBIDDEN_SUFFIXES FORBIDDEN_TRAIN_INPUT_SUFFIXES"
)

# PT_ names that combine several values instead of standing for one.
_PT_COMBINED=(PT_GPU PT_HF PT_HF_ADDR PT_HF_UPSTREAM PT_QUOTA)

# A PT_ name, when set, replaces the plumbing name it stands for.
_pt_apply_pairs() {
  local pair canonical legacy
  for pair in "${_PT_PAIRS[@]}"; do
    canonical="${pair%% *}"
    legacy="${pair##* }"
    [ -n "${!canonical-}" ] || continue
    printf -v "$legacy" '%s' "${!canonical}"
  done
}

# A bare host name is a URL we should not have to spell out every time.
_pt_url() {
  case "$1" in
    *://*) printf '%s' "$1" ;;
    *) printf 'https://%s' "$1" ;;
  esac
}

# PT_GPU=<node>:<index>[,<index>...]
#
# The card(s) this run owns on that node.  Setting it is what binds a run to a
# physical GPU; PT_GPU_PIN says whether the binding is required or advisory.
_pt_gpu() {
  local spec="${PT_GPU:-}" node="" index=""
  [ -n "$spec" ] || return 0
  node="${spec%%:*}"
  index="${spec#*:}"
  [ "$index" != "$spec" ] ||
    _pt_fail "PT_GPU must be <node>:<index> (got ${spec})"
  [[ "$node" =~ ^[A-Za-z0-9._-]+$ ]] || _pt_fail "PT_GPU node: ${node}"
  [[ "$index" =~ ^[0-9]+(,[0-9]+)*$ ]] || _pt_fail "PT_GPU index: ${index}"
  PHYSICAL_GPU_NODE="$node"
  PHYSICAL_CUDA_VISIBLE_DEVICES="$index"
}

# PT_HF=<on|off>, PT_HF_ADDR=<host>:<port>, PT_HF_UPSTREAM=<url>[,<url>...],
# PT_HF_PROXY=<url>, PT_HF_CACHE=<dir>
#
# The login-side cache in front of Hugging Face: one address, one preferred
# upstream and an optional list of fallbacks, tried in order.
_pt_hf() {
  local enable="${PT_HF:-}" addr="${PT_HF_ADDR:-}" upstream="${PT_HF_UPSTREAM:-}"
  local cache="${PT_HF_CACHE:-}" proxy="${PT_HF_PROXY:-}"
  local first rest item host port fallbacks=""
  case "$enable" in
    "") ;;
    on|yes|true|1) HF_CACHE_PROXY_ENABLE="1" ;;
    off|no|false|0) HF_CACHE_PROXY_ENABLE="0" ;;
    *) _pt_fail "PT_HF must be on or off (got ${enable})" ;;
  esac
  if [ -n "$addr" ]; then
    host="${addr%%:*}"
    port="${addr##*:}"
    [ "$port" != "$addr" ] ||
      _pt_fail "PT_HF_ADDR must be <host>:<port> (got ${addr})"
    [ -n "$host" ] || _pt_fail "PT_HF_ADDR host is empty"
    [[ "$port" =~ ^[0-9]+$ ]] || _pt_fail "PT_HF_ADDR port: ${port}"
    HF_CACHE_PROXY_HOST="$host"
    HF_CACHE_PROXY_CONTAINER_HOST="$host"
    HF_CACHE_PROXY_PORT="$port"
  fi
  if [ -n "$upstream" ]; then
    first="${upstream%%,*}"
    rest=""
    [ "$first" = "$upstream" ] || rest="${upstream#*,}"
    HF_CACHE_PROXY_UPSTREAM="$(_pt_url "$first")"
    # The proxy takes its fallbacks as separate arguments, built from a
    # whitespace-separated list.
    while [ -n "$rest" ]; do
      item="${rest%%,*}"
      if [ "$item" = "$rest" ]; then rest=""; else rest="${rest#*,}"; fi
      [ -n "$item" ] || continue
      fallbacks="${fallbacks:+${fallbacks} }$(_pt_url "$item")"
    done
    HF_CACHE_PROXY_FALLBACK_UPSTREAMS="$fallbacks"
  fi
  [ -z "$cache" ] || HF_CACHE_PROXY_CACHE_DIR="$cache"
  [ -z "$proxy" ] || HF_CACHE_PROXY_HTTP_PROXY="$proxy"
}

# PT_QUOTA=<on|off>
_pt_quota() {
  case "${PT_QUOTA:-}" in
    "") ;;
    on|yes|true|1) GPU_QUOTA_RECONCILER_ENABLE="1" ;;
    off|no|false|0) GPU_QUOTA_RECONCILER_ENABLE="0" ;;
    *) _pt_fail "PT_QUOTA must be on or off (got ${PT_QUOTA})" ;;
  esac
}


# A caller that still exports the long names gets them promoted first, so
# config.local.sh's `PT_X="${PT_X:-...}"` cannot overwrite a value the caller
# chose, and a site file knows a caller choice when it sees one.
_pt_promote_legacy() {
  local pair canonical legacy
  declare -gA _PT_CALLER_LEGACY=()
  for pair in "${_PT_PAIRS[@]}"; do
    canonical="${pair%% *}"
    legacy="${pair##* }"
    [ -n "${!legacy-}" ] || continue
    _PT_CALLER_LEGACY["$legacy"]="${!legacy}"
    [ -n "${!canonical-}" ] && continue
    printf -v "$canonical" '%s' "${!legacy}"
  done
  if [ -z "${PT_GPU:-}" ] && [ -n "${PHYSICAL_GPU_NODE:-}" ] && [ -n "${PHYSICAL_CUDA_VISIBLE_DEVICES:-}" ]; then
    PT_GPU="${PHYSICAL_GPU_NODE}:${PHYSICAL_CUDA_VISIBLE_DEVICES}"
  fi
  if [ -z "${PT_QUOTA:-}" ] && [ -n "${GPU_QUOTA_RECONCILER_ENABLE:-}" ]; then
    case "$GPU_QUOTA_RECONCILER_ENABLE" in
      1) PT_QUOTA=on ;;
      0) PT_QUOTA=off ;;
    esac
  fi
  if [ -z "${PT_HF:-}" ] && [ -n "${HF_CACHE_PROXY_ENABLE:-}" ]; then
    case "$HF_CACHE_PROXY_ENABLE" in
      1) PT_HF=on ;;
      0) PT_HF=off ;;
    esac
  fi
}

# config.local.sh may assign either name.  A name it assigned outright wins over
# what the caller had; a name it left alone keeps the caller's value.  That is
# the same rule the shell already gives (a plain assignment beats a `${X:-}`
# one), applied across the two names for one fact.
_pt_resync_after_local() {
  local pair canonical legacy
  for pair in "${_PT_PAIRS[@]}"; do
    canonical="${pair%% *}"
    legacy="${pair##* }"
    [ -n "${!legacy-}" ] || continue
    [ "${!legacy-}" != "${_PT_CALLER_LEGACY[$legacy]-}" ] || continue
    printf -v "$canonical" '%s' "${!legacy}"
  done
}

_pt_from_caller() {
  local candidate
  for candidate in "${_PT_CALLER[@]:-}"; do
    [ "$candidate" = "$1" ] && return 0
  done
  return 1
}

_pt_promote_legacy
_PT_CALLER=()
for _pt_pair in "${_PT_PAIRS[@]}"; do
  _pt_canonical="${_pt_pair%% *}"
  [ -n "${!_pt_canonical-}" ] && _PT_CALLER+=("$_pt_canonical")
done
for _pt_canonical in "${_PT_COMBINED[@]}"; do
  [ -n "${!_pt_canonical-}" ] && _PT_CALLER+=("$_pt_canonical")
done
unset _pt_pair _pt_canonical

POSTTRAIN_CONFIG="${PT_CONFIG:-${POSTTRAIN_CONFIG:-${ENVIRONMENT_DIR}/config.local.sh}}"
if [ -f "$POSTTRAIN_CONFIG" ]; then
  # shellcheck disable=SC1090
  source "$POSTTRAIN_CONFIG"
fi
_pt_resync_after_local

POSTTRAIN_SITE="${PT_SITE:-${POSTTRAIN_SITE:-}}"
if [ -n "$POSTTRAIN_SITE" ]; then
  # A site file (docs/site-config.md) is typed and validated.  It is
  # applied after config.local.sh so that it wins there, and it leaves a value
  # the caller chose alone.
  if ! command -v python3 >/dev/null 2>&1; then
    printf 'POSTTRAIN_SITE is set but python3 is unavailable\n' >&2
    exit 1
  fi
  if ! _site_env="$(python3 "${ENVIRONMENT_DIR}/lib/site_config.py" env "$POSTTRAIN_SITE")"; then
    printf 'refusing to start: invalid site config %s\n' "$POSTTRAIN_SITE" >&2
    exit 1
  fi
  while IFS='=' read -r _site_key _site_value; do
    [ -n "$_site_key" ] || continue
    if ! printf '%s' "$_site_key" | grep -Eq '^[A-Z][A-Z0-9_]*$'; then
      printf 'site config produced an unexpected key: %s\n' "$_site_key" >&2
      exit 1
    fi
    _pt_from_caller "$_site_key" && continue
    case "$_site_key" in
      PT_*) ;;
      # A long name that is already set came from elsewhere; the site file only
      # fills in facts nobody declared.
      *) [ -z "${!_site_key+x}" ] || continue ;;
    esac
    eval "$_site_key=$_site_value"
    export "$_site_key"
  done <<<"$_site_env"
  unset _site_env _site_key _site_value
fi

# The short names are settled; hand them to the plumbing names the rest of the
# environment reads.
_pt_apply_pairs
_pt_gpu
_pt_hf
_pt_quota

POSTTRAIN_ROOT="${POSTTRAIN_ROOT:-${ENVIRONMENT_DIR}/system}"
IMAGE_PATH="${IMAGE_PATH:-${POSTTRAIN_ROOT}/images/posttrain_base.sif}"
BASE_SIF_DOCKER_SOURCE="${BASE_SIF_DOCKER_SOURCE:-docker://buildpack-deps:jammy}"
RUN_ROOT="${RUN_ROOT:-${POSTTRAIN_ROOT}/runs}"

BASE_MODEL_ROOT="${BASE_MODEL_ROOT:-${PROJECT_ROOT}/base-models}"
DEFAULT_BASE_MODEL="${DEFAULT_BASE_MODEL:-Qwen3-4B-Base}"
MAX_FROZEN_CODE_BYTES="${MAX_FROZEN_CODE_BYTES:-2147483648}"
MAX_APPROVED_DATA_BYTES="${MAX_APPROVED_DATA_BYTES:-6442450944}"
FORBIDDEN_TRAIN_INPUT_SUFFIXES="${FORBIDDEN_TRAIN_INPUT_SUFFIXES:-.safetensors .bin .pt .pth .ckpt .npy .npz .parquet .arrow .zip .tar .gz .xz .pkl .pickle .sqlite}"

CONTAINER_RUNTIME="${CONTAINER_RUNTIME:-singularity}"

# Singularity is not always on PATH: some clusters install it under a versioned
# directory.  Point the environment at its bin directory rather than requiring the
# operator to edit PATH before every command.
SINGULARITY_BIN_DIR="${SINGULARITY_BIN_DIR:-}"

# The agent runs on the login side and reaches the provider; the compute side is
# cut off.  `host` reproduces the historical runs, `isolated` refuses the agent
# any network at all.
AGENT_NETWORK_MODE="${AGENT_NETWORK_MODE:-host}"
RUNTIME_ENV_DEFAULT="${RUNTIME_ENV_DEFAULT:-verl}"

# Site fact, deliberately without a code default: `isolated` gives every eval
# container its own network namespace (Singularity/Apptainer `--net
# --network=none`, Docker `--network none`) plus a fail-closed self-check;
# `shared` keeps the host network stack. Leaving this empty is an error: eval
# containers refuse to start rather than pick a value nobody declared. Declare
# it in config.local.sh for this machine.
CONTAINER_NETWORK_ISOLATION="${CONTAINER_NETWORK_ISOLATION:-}"

# Draining the RPC tree must be bounded so a stalled or orphaned caller cannot
# hold a GPU lease indefinitely.  The waiter reports still-pending requests and
# exits 2 when the bound is reached.
RPC_DRAIN_IDLE_SECONDS="${RPC_DRAIN_IDLE_SECONDS:-1.0}"
RPC_DRAIN_POLL_SECONDS="${RPC_DRAIN_POLL_SECONDS:-0.1}"
RPC_DRAIN_MAX_WAIT_SECONDS="${RPC_DRAIN_MAX_WAIT_SECONDS:-900}"
CUDA_TOOLKIT_PATH="${CUDA_TOOLKIT_PATH:-/usr/local/cuda}"
if [ "${CONTAINER_RUNTIME:-singularity}" = docker ]; then
  CONTAINER_CUDA_TOOLKIT_PATH="${CONTAINER_CUDA_TOOLKIT_PATH:-/usr/local/cuda}"
else
  CONTAINER_CUDA_TOOLKIT_PATH="${CONTAINER_CUDA_TOOLKIT_PATH:-/opt/cuda}"
fi
CONTAINER_SHM_SIZE_MB="${CONTAINER_SHM_SIZE_MB:-8192}"
SITE_MOUNTS_JSON="${SITE_MOUNTS_JSON:-[]}"

VERL_CONDA_ENV_PATH="${VERL_CONDA_ENV_PATH:-${PROJECT_ROOT}/conda_envs/complete_posttrain_env}"
BASE_CONDA_ENV_PATH="${BASE_CONDA_ENV_PATH:-${PROJECT_ROOT}/conda_envs/base_posttrain_env}"
VERL_SRC_PATH="${VERL_SRC_PATH:-${VERL_CONDA_ENV_PATH}/source/verl}"
LLAMA_FACTORY_SRC_PATH="${LLAMA_FACTORY_SRC_PATH:-${BASE_CONDA_ENV_PATH}/source/LLaMA-Factory}"

if [ -z "${CONDA_ROOT_PATH:-}" ]; then
  HOST_CONDA_EXE="$(command -v conda 2>/dev/null || true)"
  if [ -n "$HOST_CONDA_EXE" ]; then
    CONDA_ROOT_PATH="$(cd "$(dirname "$HOST_CONDA_EXE")/.." && pwd)"
  else
    CONDA_ROOT_PATH="${USER_HOME}/miniconda3"
  fi
fi
CONTAINER_CONDA_ROOT_PATH="${CONTAINER_CONDA_ROOT_PATH:-/opt/conda}"
CONTAINER_CONDA_ENV_PATH="${CONTAINER_CONDA_ENV_PATH:-/opt/posttrain_env}"
CONTAINER_VERL_CONDA_ENV_PATH="${CONTAINER_VERL_CONDA_ENV_PATH:-/opt/posttrain_envs/verl}"
CONTAINER_BASE_CONDA_ENV_PATH="${CONTAINER_BASE_CONDA_ENV_PATH:-/opt/posttrain_envs/base}"
CONTAINER_RUN_SOURCE_ROOT="${CONTAINER_RUN_SOURCE_ROOT:-/run/env_source}"
CONTAINER_VERL_SRC_PATH="${CONTAINER_VERL_SRC_PATH:-${CONTAINER_RUN_SOURCE_ROOT}/verl}"
CONTAINER_LLAMA_FACTORY_SRC_PATH="${CONTAINER_LLAMA_FACTORY_SRC_PATH:-${CONTAINER_RUN_SOURCE_ROOT}/LLaMA-Factory}"
CONDA_ENV_BIND_MODE="${CONDA_ENV_BIND_MODE:-ro}" # Base conda envs are immutable; run-local source copies are writable.

ENABLE_CODEX_BIND="${ENABLE_CODEX_BIND:-1}"
CODEX_VENDOR_PATH="${CODEX_VENDOR_PATH:-${USER_HOME}/.local/lib/node_modules/@openai/codex/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl}"
CODEX_AUTH_PATH="${CODEX_AUTH_PATH:-${USER_HOME}/.codex/auth.json}"
CODEX_AUTH_MIN_VALID_HOURS="${CODEX_AUTH_MIN_VALID_HOURS:-48}"
CONTAINER_CODEX_VENDOR_PATH="${CONTAINER_CODEX_VENDOR_PATH:-/opt/codex}"
CODEX_API_KEY_PATH="${CODEX_API_KEY_PATH:-$(dirname "$CODEX_AUTH_PATH")/api.key}"
CONTAINER_CODEX_AUTH_ROOT="${CONTAINER_CODEX_AUTH_ROOT:-/opt/codex-auth}"
CONTAINER_CODEX_HOME="${CONTAINER_CODEX_HOME:-/run/cache/codex_home}"
AGENT_RUNTIME_ROOT="${AGENT_RUNTIME_ROOT:-${POSTTRAIN_ROOT}/agent_runtimes}"
AGENT_CREDENTIAL_ROOT="${AGENT_CREDENTIAL_ROOT:-${USER_HOME}/.config/posttrain-agent-credentials}"
CLAUDE_CODE_PATH="${CLAUDE_CODE_PATH:-${AGENT_RUNTIME_ROOT}/claude-code/2.1.245/claude}"
CLAUDE_AUTH_MODE="${CLAUDE_AUTH_MODE:-api-key}"
CLAUDE_AUTH_PATH="${CLAUDE_AUTH_PATH:-${AGENT_CREDENTIAL_ROOT}/claude.token}"
CLAUDE_BASE_URL="${CLAUDE_BASE_URL:-}"
CONTAINER_CLAUDE_CODE_PATH="${CONTAINER_CLAUDE_CODE_PATH:-/opt/claude/claude}"
CONTAINER_CLAUDE_AUTH_PATH="${CONTAINER_CLAUDE_AUTH_PATH:-/opt/agent-auth/claude.token}"
CONTAINER_CLAUDE_CONFIG_DIR="${CONTAINER_CLAUDE_CONFIG_DIR:-/run/cache/claude_home}"
DSH_NODE_PATH="${DSH_NODE_PATH:-${USER_HOME}/.local/bin/node}"
DSH_RUNTIME_PATH="${DSH_RUNTIME_PATH:-${AGENT_RUNTIME_ROOT}/dsh/0.1.1-rc.2}"
DSH_AUTH_PATH="${DSH_AUTH_PATH:-${AGENT_CREDENTIAL_ROOT}/dsh.token}"
DSH_BASE_URL="${DSH_BASE_URL:-}"
DSH_PATCH_PATH="${DSH_PATCH_PATH:-${ENVIRONMENT_DIR}/runtime/dsh/default.patch.yml}"
case "$DSH_PATCH_PATH" in
  ""|/*) ;;
  *) DSH_PATCH_PATH="${ENVIRONMENT_DIR}/${DSH_PATCH_PATH}" ;;
esac
CONTAINER_DSH_NODE_PATH="${CONTAINER_DSH_NODE_PATH:-/opt/dsh-node/node}"
CONTAINER_DSH_RUNTIME_PATH="${CONTAINER_DSH_RUNTIME_PATH:-/opt/dsh}"
CONTAINER_DSH_AUTH_PATH="${CONTAINER_DSH_AUTH_PATH:-/opt/agent-auth/dsh.token}"
CONTAINER_DSH_PATCH_PATH="${CONTAINER_DSH_PATCH_PATH:-/opt/dsh-config/default.patch.yml}"
CONTAINER_DSH_HOME="${CONTAINER_DSH_HOME:-/run/cache/dsh_home}"
ANTIGRAVITY_PATH="${ANTIGRAVITY_PATH:-${AGENT_RUNTIME_ROOT}/antigravity/1.1.22/agy}"
ANTIGRAVITY_AUTH_PATH="${ANTIGRAVITY_AUTH_PATH:-${AGENT_CREDENTIAL_ROOT}/antigravity.key}"
ANTIGRAVITY_BASE_URL="${ANTIGRAVITY_BASE_URL:-}"
ANTIGRAVITY_MODEL_PREFIX="${ANTIGRAVITY_MODEL_PREFIX:-}"
CONTAINER_ANTIGRAVITY_PATH="${CONTAINER_ANTIGRAVITY_PATH:-/opt/antigravity/agy}"
CONTAINER_ANTIGRAVITY_AUTH_PATH="${CONTAINER_ANTIGRAVITY_AUTH_PATH:-/opt/agent-auth/gemini.key}"
CONTAINER_ANTIGRAVITY_HOME="${CONTAINER_ANTIGRAVITY_HOME:-/run/cache/antigravity_home}"

# Grok CLI (xAI "Grok Build").  A headless-capable agent CLI in the same shape
# as Claude Code: --prompt-file for a one-shot run, --session-id for a fresh
# conversation, --resume for the same one.  The CLI reads its credential from
# $GROK_HOME/auth.json and *deletes* that file when a refresh is refused, so the
# environment copies the site credential into the run's own home instead of binding
# the original.
GROK_CLI_PATH="${GROK_CLI_PATH:-${AGENT_RUNTIME_ROOT}/grok/1.0.24/grok}"
GROK_AUTH_PATH="${GROK_AUTH_PATH:-${AGENT_CREDENTIAL_ROOT}/grok-subscription/auth.json}"
# Alternative to a subscription: a file holding a bare xAI API key.  The
# CLI reads it from XAI_API_KEY, which needs no login and never deletes
# anything, so the file can be bound read-only.
GROK_API_KEY_PATH="${GROK_API_KEY_PATH:-}"
GROK_BASE_URL="${GROK_BASE_URL:-}"
CONTAINER_GROK_CLI_PATH="${CONTAINER_GROK_CLI_PATH:-/opt/grok/grok}"
CONTAINER_GROK_HOME="${CONTAINER_GROK_HOME:-/run/cache/grok_home}"
CONTAINER_GROK_API_KEY_PATH="${CONTAINER_GROK_API_KEY_PATH:-/opt/agent-auth/grok.key}"
CONTAINER_HARNESS_BIN="${CONTAINER_HARNESS_BIN:-/run/harness/bin}"
CONTAINER_TRUSTED_PYTHON="${CONTAINER_TRUSTED_PYTHON:-${CONTAINER_CONDA_ENV_PATH}/bin/python3}"
CONTAINER_HARNESS_RPC_ROOT="${CONTAINER_HARNESS_RPC_ROOT:-/run/environment_rpc}"

# Standard proxy variables are populated from these machine-local settings by
# posttrainctl. The shared default stays empty.
NETWORK_PROXY_URL="${NETWORK_PROXY_URL:-}"
NETWORK_NO_PROXY="${NETWORK_NO_PROXY:-127.0.0.1,localhost,::1}"

HF_CACHE_PROXY_ENABLE="${HF_CACHE_PROXY_ENABLE:-1}"
HF_CACHE_PROXY_HTTP_PROXY="${HF_CACHE_PROXY_HTTP_PROXY:-}"
HF_CACHE_PROXY_HOST="${HF_CACHE_PROXY_HOST:-127.0.0.1}"
HF_CACHE_PROXY_CONTAINER_HOST="${HF_CACHE_PROXY_CONTAINER_HOST:-127.0.0.1}"
HF_CACHE_PROXY_PORT="${HF_CACHE_PROXY_PORT:-0}"
HF_CACHE_PROXY_UPSTREAM="${HF_CACHE_PROXY_UPSTREAM:-https://huggingface.co}"
HF_CACHE_PROXY_FALLBACK_UPSTREAMS="${HF_CACHE_PROXY_FALLBACK_UPSTREAMS:-https://hf-mirror.com}"
HF_CACHE_PROXY_CACHE_DIR="${HF_CACHE_PROXY_CACHE_DIR:-$(cd "${PROJECT_ROOT}/.." && pwd)/hf_home/posttrain_environment_hf_cache}"
HF_CACHE_PROXY_START_TIMEOUT="${HF_CACHE_PROXY_START_TIMEOUT:-20}"
HF_CACHE_PROXY_DOWNLOAD_ATTEMPTS="${HF_CACHE_PROXY_DOWNLOAD_ATTEMPTS:-3}"
HF_CACHE_PROXY_RETRY_BASE_SECONDS="${HF_CACHE_PROXY_RETRY_BASE_SECONDS:-1}"
HF_CACHE_PROXY_STALE_LOCK_SECONDS="${HF_CACHE_PROXY_STALE_LOCK_SECONDS:-300}"
HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-120}"
HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"

# Backward-compatible aliases for older scripts.
CONDA_ENV_PATH="${CONDA_ENV_PATH:-${VERL_CONDA_ENV_PATH}}"

GPU_TYPE="${GPU_TYPE:-h100}"
DEFAULT_CPUS_PER_GPU="${DEFAULT_CPUS_PER_GPU:-14}"
DEFAULT_MEM_PER_GPU_MB="${DEFAULT_MEM_PER_GPU_MB:-225280}"
REQUIRE_PHYSICAL_GPU_BINDING="${REQUIRE_PHYSICAL_GPU_BINDING:-1}"
PHYSICAL_GPU_WAIT_POLL_SECONDS="${PHYSICAL_GPU_WAIT_POLL_SECONDS:-5}"
PHYSICAL_GPU_DEVICE_ROOT="${PHYSICAL_GPU_DEVICE_ROOT:-/dev}"
PHYSICAL_GPU_NODE_LOCK_DIR="${PHYSICAL_GPU_NODE_LOCK_DIR:-/tmp/posttrain-physical-gpu-locks-$(id -u)}"
# 1 keeps a per-run daemon that compares the lease ledger against Slurm, so a
# step that died without finalizing is found and closed.  0 turns it off and
# accounted GPU operations refuse to start (fail-closed), while callers that
# only want the daemon if it is cheap carry on.
GPU_QUOTA_RECONCILER_ENABLE="${GPU_QUOTA_RECONCILER_ENABLE:-1}"
GPU_QUOTA_RECONCILE_INTERVAL_SECONDS="${GPU_QUOTA_RECONCILE_INTERVAL_SECONDS:-60}"
GPU_QUOTA_MISSING_GRACE_SECONDS="${GPU_QUOTA_MISSING_GRACE_SECONDS:-60}"
GPU_QUOTA_QUERY_ERROR_GRACE_SECONDS="${GPU_QUOTA_QUERY_ERROR_GRACE_SECONDS:-600}"

# Container rootfs writes are temporary by default. Persistent experiment state
# lives in bind-mounted run/env directories, not in a Singularity overlay.
OVERLAY_MODE="${OVERLAY_MODE:-tmpfs}" # tmpfs or ext3
CREATE_PERSISTENT_OVERLAY="${CREATE_PERSISTENT_OVERLAY:-0}"
PERSISTENT_OVERLAY_SIZE_MB="${PERSISTENT_OVERLAY_SIZE_MB:-${DEFAULT_OVERLAY_SIZE_MB:-20480}}"

# Publish the short names, so a child process and `status` report the same
# choice the site made.  Nothing reads them; this is the outward name.
for _pt_pair in "${_PT_PAIRS[@]}"; do
  _pt_canonical="${_pt_pair%% *}"
  _pt_legacy="${_pt_pair##* }"
  if [ -n "${!_pt_legacy-}" ]; then
    printf -v "$_pt_canonical" '%s' "${!_pt_legacy}"
    export "$_pt_canonical"
  fi
done
unset _pt_pair _pt_canonical _pt_legacy

if [ -n "${PHYSICAL_GPU_NODE:-}" ]; then
  PT_GPU="${PHYSICAL_GPU_NODE}:${PHYSICAL_CUDA_VISIBLE_DEVICES}"
  export PT_GPU
fi
case "${GPU_QUOTA_RECONCILER_ENABLE:-1}" in
  1) PT_QUOTA=on ;;
  *) PT_QUOTA=off ;;
esac
export PT_QUOTA
if [ -z "${PT_HF:-}" ]; then
  case "${HF_CACHE_PROXY_ENABLE:-1}" in
    1) PT_HF=on ;;
    *) PT_HF=off ;;
  esac
fi
export PT_HF
PT_HF_ADDR="${HF_CACHE_PROXY_HOST:-127.0.0.1}:${HF_CACHE_PROXY_PORT:-0}"
export PT_HF_ADDR
if [ -z "${PT_HF_UPSTREAM:-}" ]; then
  PT_HF_UPSTREAM="${HF_CACHE_PROXY_UPSTREAM:-}"
  for _pt_fallback in ${HF_CACHE_PROXY_FALLBACK_UPSTREAMS:-}; do
    PT_HF_UPSTREAM="${PT_HF_UPSTREAM},${_pt_fallback}"
  done
  unset _pt_fallback
fi
export PT_HF_UPSTREAM
