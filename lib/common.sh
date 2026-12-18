#!/usr/bin/env bash

set -euo pipefail

die() {
  printf 'posttrainctl: error: %s\n' "$*" >&2
  exit 1
}

info() {
  printf '%s\n' "$*"
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "missing required command: $1"
}

bounded_tmux_name() {
  local preferred_name="$1"
  local fallback_name="$2"
  local socket_root socket_path
  socket_root="${TMUX_TMPDIR:-/tmp}/tmux-$(id -u)"
  socket_path="${socket_root}/${preferred_name}"
  if [ "${#socket_path}" -lt 108 ]; then
    printf '%s\n' "$preferred_name"
    return 0
  fi
  socket_path="${socket_root}/${fallback_name}"
  [ "${#socket_path}" -lt 108 ] || die "fallback tmux socket path is too long"
  printf '%s\n' "$fallback_name"
}

start_persistent_tmux_session() {
  local tmux_name="$1"
  local supervisor_cmd="$2"
  local unit_hash unit_name
  need_cmd tmux
  need_cmd systemd-run
  unit_hash="$(printf '%s:%s' "$tmux_name" "$$" | sha256sum | cut -c1-16)"
  unit_name="posttrain-tmux-${unit_hash}"
  systemd-run --user --scope --collect --unit="$unit_name" -- \
    tmux -L "$tmux_name" new-session -d -s "$tmux_name" "$supervisor_cmd"
}

wait_for_supervisor_readiness() {
  local ready_path="$1"
  local run_id="$2"
  local harness="$3"
  local tmux_name="$4"
  local launch_token="$5"
  local prompt_sha256="$6"
  local model="$7"
  local reasoning_effort="$8"
  python3 "${ENVIRONMENT_DIR}/lib/supervisor_readiness.py" wait \
    --path "$ready_path" \
    --run-id "$run_id" \
    --harness "$harness" \
    --tmux-name "$tmux_name" \
    --launch-token "$launch_token" \
    --prompt-sha256 "$prompt_sha256" \
    --model "$model" \
    --reasoning-effort "$reasoning_effort" \
    --timeout-seconds "${SUPERVISOR_READY_TIMEOUT_SECONDS:-10}" \
    --poll-seconds "${SUPERVISOR_READY_POLL_SECONDS:-0.1}"
}


load_singularity() {
  if command -v "${CONTAINER_RUNTIME}" >/dev/null 2>&1; then
    return 0
  fi

  if type module >/dev/null 2>&1; then
    module load singularity >/dev/null 2>&1 || true
  elif [ -r /etc/profile.d/modules.sh ]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh
    module load singularity >/dev/null 2>&1 || true
  fi

  command -v "${CONTAINER_RUNTIME}" >/dev/null 2>&1 ||
    die "cannot find ${CONTAINER_RUNTIME}; try: module load singularity, or set SINGULARITY_BIN_DIR"
}

abs_path() {
  local path="$1"
  if [ -d "$path" ]; then
    cd "$path" && pwd
  else
    local dir base
    dir="$(dirname "$path")"
    base="$(basename "$path")"
    cd "$dir" && printf '%s/%s\n' "$(pwd)" "$base"
  fi
}

run_dir() {
  local run_id="$1"
  printf '%s/%s\n' "$RUN_ROOT" "$run_id"
}

load_run_config() {
  local dir="$1"
  local config="$dir/provenance/run_config.json"
  local parsed
  [ -f "$config" ] || return 0

  if ! parsed="$(python3 - "$config" "$DEFAULT_CPUS_PER_GPU" "$DEFAULT_MEM_PER_GPU_MB" <<'PY'
import json
import os
import re
import shlex
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    cfg = json.load(f)

cpus = cfg.get("default_cpus_per_gpu", int(sys.argv[2]))
memory = cfg.get("default_mem_per_gpu_mb", int(sys.argv[3]))
# The backend named itself when the run was created; a step must not silently
# drift onto another one.  Which backend-specific facts a record carries is the
# adapter's business, not this reader's.
backend = cfg.get("resource_backend") or os.environ.get("SITE_BACKEND") or "slurm"
if not re.fullmatch(r"[a-z][a-z0-9_]*", str(backend)):
    raise SystemExit("invalid resource_backend")
runtime = cfg.get("container_runtime", os.environ.get("CONTAINER_RUNTIME", "singularity"))
if runtime not in {"singularity", "apptainer", "docker"}:
    raise SystemExit("invalid container_runtime")
values = {"SITE_BACKEND": backend, "CONTAINER_RUNTIME": runtime,
          "DEFAULT_CPUS_PER_GPU": cpus, "DEFAULT_MEM_PER_GPU_MB": memory}
token = re.compile(r"[A-Za-z0-9._-]+")
if not isinstance(cpus, int) or isinstance(cpus, bool) or cpus < 1:
    raise SystemExit("invalid default_cpus_per_gpu")
if not isinstance(memory, int) or isinstance(memory, bool) or memory < 1:
    raise SystemExit("invalid default_mem_per_gpu_mb")

execution_fields = (
    ("image_path", "IMAGE_PATH", "image"),
    ("base_model_root", "BASE_MODEL_ROOT", "path"),
    ("default_base_model", "DEFAULT_BASE_MODEL", "token"),
    ("runtime_env_default", "RUNTIME_ENV_DEFAULT", "runtime"),
    ("verl_conda_env_path", "VERL_CONDA_ENV_PATH", "path"),
    ("base_conda_env_path", "BASE_CONDA_ENV_PATH", "path"),
    ("verl_src_path", "VERL_SRC_PATH", "path"),
    ("llama_factory_src_path", "LLAMA_FACTORY_SRC_PATH", "path"),
    ("container_conda_env_path", "CONTAINER_CONDA_ENV_PATH", "path"),
    ("container_run_source_root", "CONTAINER_RUN_SOURCE_ROOT", "path"),
    ("container_verl_src_path", "CONTAINER_VERL_SRC_PATH", "path"),
    (
        "container_llama_factory_src_path",
        "CONTAINER_LLAMA_FACTORY_SRC_PATH",
        "path",
    ),
    ("conda_env_bind_mode", "CONDA_ENV_BIND_MODE", "bind_mode"),
)
for key, env_name, kind in execution_fields:
    value = cfg.get(key, os.environ.get(env_name))
    if not isinstance(value, str) or not value:
        raise SystemExit(f"invalid {key}")
    if any(char in value for char in "\t\r\n"):
        raise SystemExit(f"invalid control character in {key}")
    if kind == "path" and not value.startswith("/"):
        raise SystemExit(f"{key} must be absolute")
    if kind == "image":
        # Singularity/Apptainer load a file, so the path has to be absolute.
        # Docker takes an image reference (`name[:tag]` or `name@sha256:...`),
        # which is not a path at all -- requiring one made every Docker site
        # unusable.
        if runtime == "docker":
            if not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._/-]*(:[A-Za-z0-9._-]+)?(@sha256:[0-9a-f]{64})?",
                value,
            ):
                raise SystemExit(f"invalid {key}")
        elif not value.startswith("/"):
            raise SystemExit(f"{key} must be absolute")
    if kind == "token" and not token.fullmatch(value):
        raise SystemExit(f"invalid {key}")
    if kind == "runtime" and value not in {"verl", "base"}:
        raise SystemExit(f"invalid {key}")
    if kind == "bind_mode" and value not in {"ro", "rw"}:
        raise SystemExit(f"invalid {key}")
    values[env_name] = value

site_fields = {
    "scheduler_partition": "SITE_PARTITION", "site_gres": "SITE_GRES",
    "site_gpu_physical_lock": "SITE_GPU_PHYSICAL_LOCK",
    "gpu_type": "GPU_TYPE", "gpu_binding_strength": "SITE_GPU_STRENGTH",
    "image_digest": "SITE_IMAGE_DIGEST", "site_mounts_json": "SITE_MOUNTS_JSON",
    "container_shm_size_mb": "CONTAINER_SHM_SIZE_MB",
    "container_trusted_python": "CONTAINER_TRUSTED_PYTHON",
    "container_cuda_toolkit_path": "CONTAINER_CUDA_TOOLKIT_PATH",
    "container_network_isolation": "CONTAINER_NETWORK_ISOLATION",
    "agent_network_mode": "AGENT_NETWORK_MODE", "torch_cuda_arch_list": "TORCH_CUDA_ARCH_LIST",
}
for key, name in site_fields.items():
    if key not in cfg:
        continue  # Legacy runs predate these recorded deployment facts.
    value = cfg[key]
    if not isinstance(value, str) or any(c in value for c in "\0\r\n"):
        raise SystemExit(f"invalid {key}")
    values[name] = value
if "physical_gpu_isolation_required" in cfg:
    required = cfg["physical_gpu_isolation_required"]
    if not isinstance(required, bool):
        raise SystemExit("invalid physical_gpu_isolation_required")
    values["REQUIRE_PHYSICAL_GPU_BINDING"] = "1" if required else "0"
for name, value in values.items():
    print(f"export {name}={shlex.quote(str(value))}")
PY
  )"; then
    die "invalid run configuration: ${config}"
  fi

  # Names are a fixed allowlist above; values are individually shell-quoted.
  eval "$parsed"
  # Let the backend apply the facts it recorded for this run.
  scheduler_apply_run_config "$dir"
  # Republish aliases after restoring the frozen deployment facts.
  local pair canonical legacy
  for pair in "${_PT_PAIRS[@]}"; do
    canonical="${pair%% *}"
    legacy="${pair##* }"
    printf -v "$canonical" '%s' "${!legacy-}"
    export "$canonical"
  done
  export DEFAULT_CPUS_PER_GPU DEFAULT_MEM_PER_GPU_MB
  export IMAGE_PATH BASE_MODEL_ROOT DEFAULT_BASE_MODEL RUNTIME_ENV_DEFAULT
  export VERL_CONDA_ENV_PATH BASE_CONDA_ENV_PATH VERL_SRC_PATH
  export LLAMA_FACTORY_SRC_PATH CONTAINER_CONDA_ENV_PATH
  export CONTAINER_RUN_SOURCE_ROOT CONTAINER_VERL_SRC_PATH
  export CONTAINER_LLAMA_FACTORY_SRC_PATH CONDA_ENV_BIND_MODE
}

next_numbered_name() {
  local parent="$1"
  local prefix="$2"
  python3 - "$parent" "$prefix" <<'PY'
import os, re, sys
parent, prefix = sys.argv[1], sys.argv[2]
pat = re.compile(rf"^{re.escape(prefix)}_(\d{{4}})$")
max_seen = 0
if os.path.isdir(parent):
    for name in os.listdir(parent):
        m = pat.match(name)
        if m:
            max_seen = max(max_seen, int(m.group(1)))
print(f"{prefix}_{max_seen + 1:04d}")
PY
}

resolve_run_path() {
  local dir="$1"
  local path="$2"
  case "$path" in
    /run/*)
      printf '%s/%s\n' "$dir" "${path#/run/}"
      ;;
    "$dir"/*)
      printf '%s\n' "$path"
      ;;
    /*)
      printf '%s\n' "$path"
      ;;
    *)
      abs_path "$path"
      ;;
  esac
}

require_under_dir() {
  local root="$1"
  local path="$2"
  python3 - "$root" "$path" <<'PY'
import os, sys
root, path = map(os.path.realpath, sys.argv[1:3])
if path != root and not path.startswith(root + os.sep):
    print(f"path escapes required directory: {path} not under {root}", file=sys.stderr)
    sys.exit(1)
PY
}

require_run_id() {
  local run_id="${1:-}"
  [ -n "$run_id" ] || die "run id is required"
  case "$run_id" in
    *[!A-Za-z0-9._-]*)
      die "invalid run id: ${run_id}"
      ;;
  esac
}

require_run() {
  local dir
  dir="$(run_dir "$1")"
  [ -d "$dir" ] || die "run does not exist: $1"
}

dir_has_entries() {
  local dir="$1"
  [ -d "$dir" ] || return 1
  [ -n "$(find "$dir" -mindepth 1 -maxdepth 1 -print -quit)" ]
}

ensure_clean_codex_start() {
  local dir="$1"
  if dir_has_entries "$dir/data"; then
    die "codex-run refuses non-empty /run/data for a clean start; create a fresh RUN_ID or pass --resume intentionally"
  fi
  if dir_has_entries "$dir/approved_data"; then
    die "codex-run refuses existing approved data snapshots for a clean start; create a fresh RUN_ID or pass --resume intentionally"
  fi
  if dir_has_entries "$dir/provenance/train_runs"; then
    die "codex-run refuses existing train-run provenance for a clean start; create a fresh RUN_ID or pass --resume intentionally"
  fi
  if dir_has_entries "$dir/provenance/gpu_quota_active"; then
    die "codex-run refuses active GPU quota leases for a clean start; wait for them to finish or pass --resume intentionally"
  fi
}

require_image() {
  if [ "${CONTAINER_RUNTIME:-singularity}" = "docker" ]; then
    # A Docker site names an image.  Verify it is actually present, because the
    # failure mode we care about is "the run used an image nobody pulled".
    command -v docker >/dev/null 2>&1 ||
      die "container runtime is docker but the docker CLI is unavailable"
    docker image inspect "$IMAGE_PATH" >/dev/null 2>&1 ||
      die "docker image not found locally: ${IMAGE_PATH}; pull it or set IMAGE_PATH"
    return 0
  fi
  [ -f "$IMAGE_PATH" ] || die "base SIF not found: ${IMAGE_PATH}; run 'posttrainctl build-base-sif' or set IMAGE_PATH"
}

docker_uses_baked_envs() {
  [ "${CONTAINER_RUNTIME:-singularity}" = "docker" ] || return 1
  if [ -n "${VERL_CONDA_ENV_PATH:-}" ] && [ -x "${VERL_CONDA_ENV_PATH}/bin/python" ] && \
     [ -n "${BASE_CONDA_ENV_PATH:-}" ] && [ -x "${BASE_CONDA_ENV_PATH}/bin/python" ]; then
    return 1
  fi
  return 0
}

require_env() {
  if docker_uses_baked_envs; then
    return 0
  fi
  [ -x "${ACTIVE_CONDA_ENV_PATH}/bin/python" ] || die "runtime env not found or invalid: ${ACTIVE_CONDA_ENV_PATH}"
  [ -d "${ACTIVE_SOURCE_PATH}" ] || die "runtime source tree not found: ${ACTIVE_SOURCE_PATH}"
}

copy_source_tree_once() {
  local src="$1"
  local dst="$2"
  [ -d "$src" ] || die "source tree not found: ${src}"
  python3 "${ENVIRONMENT_DIR}/lib/copy_runtime_source.py" "$src" "$dst" >/dev/null \
    || die "failed to create a clean runtime source snapshot: ${src}"
}

extract_docker_source_tree() {
  local container_src="$1"
  local dst="$2"
  if [ -d "$dst" ] && [ -n "$(ls -A "$dst" 2>/dev/null || true)" ]; then
    return 0
  fi
  mkdir -p "$dst"
  docker run --rm --entrypoint bash "$IMAGE_PATH" -c \
    "if [ -d $(printf '%q' "$container_src") ]; then tar -C $(printf '%q' "$container_src") -cf - .; else exit 2; fi" \
    | tar -C "$dst" -xf - || die "failed to extract ${container_src} from Docker image ${IMAGE_PATH}"
}

ensure_run_sources() {
  local dir="$1"
  if docker_uses_baked_envs; then
    if [ -d "$VERL_SRC_PATH" ]; then
      copy_source_tree_once "$VERL_SRC_PATH" "$dir/env_source/verl"
    else
      extract_docker_source_tree "/opt/posttrain_envs/complete_posttrain_env/source/verl" "$dir/env_source/verl"
    fi
    if [ -d "$LLAMA_FACTORY_SRC_PATH" ]; then
      copy_source_tree_once "$LLAMA_FACTORY_SRC_PATH" "$dir/env_source/LLaMA-Factory"
    else
      extract_docker_source_tree "/opt/posttrain_envs/base_posttrain_env/source/LLaMA-Factory" "$dir/env_source/LLaMA-Factory"
    fi
  else
    copy_source_tree_once "$VERL_SRC_PATH" "$dir/env_source/verl"
    copy_source_tree_once "$LLAMA_FACTORY_SRC_PATH" "$dir/env_source/LLaMA-Factory"
  fi
  python3 "${ENVIRONMENT_DIR}/lib/patch_runtime_sources.py" \
    --llamafactory-root "$dir/env_source/LLaMA-Factory" >/dev/null
}

run_host_control_dir() {
  python3 -I "${ENVIRONMENT_DIR}/lib/host_control.py" create "$1" "${2:-}"
}

require_host_control_file() {
  python3 -I "${ENVIRONMENT_DIR}/lib/host_control.py" check "$1"
}

ensure_container_ctl() {
  local dir="$1"
  local client_tmp wrapper_tmp clock_tmp retry_tmp
  mkdir -p "$dir/agent_launch"
  mkdir -p "$dir/harness_bin" "$dir/rpc/requests" "$dir/rpc/responses" "$dir/rpc/processing" "$dir/rpc/processed"
  client_tmp="$dir/harness_bin/.posttrainctl_client.py.tmp.$$"
  wrapper_tmp="$dir/harness_bin/.posttrainctl.tmp.$$"
  clock_tmp="$dir/harness_bin/.clock_mcp_server.py.tmp.$$"
  retry_tmp="$dir/harness_bin/.agent_api_retry.py.tmp.$$"
  cp "${ENVIRONMENT_DIR}/lib/container_posttrainctl_client.py" "$client_tmp"
  cp "${ENVIRONMENT_DIR}/lib/clock_mcp_server.py" "$clock_tmp"
  cp "${ENVIRONMENT_DIR}/lib/agent_api_retry.py" "$retry_tmp"
  cat >"$wrapper_tmp" <<EOF
#!/usr/bin/env sh
exec "${CONTAINER_VERL_CONDA_ENV_PATH}/bin/python" "${CONTAINER_HARNESS_BIN}/posttrainctl_client.py" "\$@"
EOF
  chmod 0555 "$client_tmp" "$wrapper_tmp" "$clock_tmp" "$retry_tmp"
  mv -f "$client_tmp" "$dir/harness_bin/posttrainctl_client.py"
  mv -f "$wrapper_tmp" "$dir/harness_bin/posttrainctl"
  mv -f "$clock_tmp" "$dir/harness_bin/clock_mcp_server.py"
  mv -f "$retry_tmp" "$dir/harness_bin/agent_api_retry.py"
}

ensure_task_config() {
  local dir="$1"
  local run_id="$2"
  if [ ! -f "$dir/task_config.json" ]; then
    json_write_task_config_template "$dir/task_config.json" "$run_id"
  fi
}

task_config_base_model_id() {
  local dir="$1"
  python3 - "$dir/task_config.json" <<'PY'
import json, re, sys

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    cfg = json.load(f)
model_id = cfg.get("base_model", {}).get("id")
if not isinstance(model_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", model_id):
    raise SystemExit(
        "task_config.json base_model.id must be a non-empty single directory name"
    )
print(model_id)
PY
}

ensure_task_base_model() {
  local dir="$1"
  local model_id host_path link_path model_target
  if ! model_id="$(task_config_base_model_id "$dir")"; then
    die "invalid task base model configuration"
  fi
  host_path="${BASE_MODEL_ROOT}/${model_id}"
  [ -d "$host_path" ] || die "configured base model does not exist: ${host_path}"
  require_under_dir "$BASE_MODEL_ROOT" "$host_path" || die "configured base model escapes BASE_MODEL_ROOT"

  mkdir -p "$dir/checkpoints/base_models" "$dir/provenance"
  link_path="$dir/checkpoints/base_models/$model_id"
  model_target="/base-models/$model_id"
  if [ -L "$link_path" ]; then
    if [ "$(readlink "$link_path")" != "$model_target" ]; then
      rm "$link_path"
      ln -s "$model_target" "$link_path"
    fi
  elif [ -e "$link_path" ]; then
    die "base model checkpoint path exists and is not a symlink: ${link_path}"
  else
    ln -s "$model_target" "$link_path"
  fi

  python3 - "$dir/provenance/base_model_manifest.json" "$model_id" "$host_path" <<'PY'
import json, sys

out, model_id, host_path = sys.argv[1:4]
record = {
    "model_id": model_id,
    "host_path": host_path,
    "checkpoint_path": f"checkpoints/base_models/{model_id}",
    "container_path": f"/checkpoints/base_models/{model_id}",
    "source": "organizer_base_model",
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(record, f, indent=2, sort_keys=True)
    f.write("\n")
PY
  printf '%s\n' "$model_id"
}

start_rpc_broker() {
  local dir="$1"
  local run_id="$2"
  local command_profile="${3:-full}"
  local rpc_relative="${4:-rpc}"
  local rpc_root="$dir/$rpc_relative"
  local broker_log="$dir/logs/rpc_broker.log"
  if [ "$rpc_relative" != "rpc" ]; then
    broker_log="$dir/logs/rpc_broker_${rpc_relative//\//_}.log"
  fi
  case "$command_profile" in
    full|executor|judge|observer) ;;
    *) die "invalid RPC broker command profile: $command_profile" ;;
  esac
  mkdir -p "$rpc_root/requests" "$rpc_root/responses" \
    "$rpc_root/processing" "$rpc_root/processed" "$dir/logs"
  if [ -f "$rpc_root/broker.pid" ]; then
    local old_pid
    old_pid="$(cat "$rpc_root/broker.pid" 2>/dev/null || true)"
    if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
      die "posttrainctl broker ${rpc_relative} is already running for ${run_id}: pid ${old_pid}"
    fi
  fi
  local ready_file="$rpc_root/broker.ready.json"
  rm -f "$ready_file"
  local -a broker_args=(
    --harness-ctl "${ENVIRONMENT_DIR}/bin/posttrainctl"
    --project-root "${PROJECT_ROOT}"
    --run-id "$run_id"
    --agent-run-dir "$dir"
    --command-profile "$command_profile"
    --request-dir "$rpc_root/requests"
    --response-dir "$rpc_root/responses"
    --processing-dir "$rpc_root/processing"
    --processed-dir "$rpc_root/processed"
    --parent-pid "$$"
    --ready-file "$ready_file"
  )
  python3 "${ENVIRONMENT_DIR}/lib/rpc_broker.py" \
    "${broker_args[@]}" \
    >>"$broker_log" 2>&1 &
  local broker_pid="$!"
  printf '%s\n' "$broker_pid" > "$rpc_root/broker.pid"
  local attempt
  for attempt in $(seq 1 200); do
    [ -f "$ready_file" ] && return 0
    if ! kill -0 "$broker_pid" 2>/dev/null; then
      rm -f "$rpc_root/broker.pid"
      die "posttrainctl broker ${rpc_relative} exited before becoming ready for ${run_id}; see $broker_log"
    fi
    sleep 0.05
  done
  kill "$broker_pid" >/dev/null 2>&1 || true
  wait "$broker_pid" >/dev/null 2>&1 || true
  rm -f "$rpc_root/broker.pid"
  die "timed out waiting for posttrainctl broker ${rpc_relative} readiness for ${run_id}"
}

wait_for_rpc_quiescence() {
  local rpc_root="$1"
  local broker_pid="$2"
  python3 "${ENVIRONMENT_DIR}/lib/rpc_lifecycle.py" wait-quiescent \
    --rpc-root "$rpc_root" \
    --broker-pid "$broker_pid" \
    --idle-seconds "${RPC_DRAIN_IDLE_SECONDS:-1.0}" \
    --poll-seconds "${RPC_DRAIN_POLL_SECONDS:-0.1}" \
    --max-wait-seconds "${RPC_DRAIN_MAX_WAIT_SECONDS:-900}"
}

free_tcp_port() {
  python3 - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
}

start_hf_cache_proxy() {
  local dir="$1"
  local run_id="$2"
  [ "$HF_CACHE_PROXY_ENABLE" = "1" ] || return 0
  local proxy_python
  proxy_python="$(command -v python3)"
  [ -x "$proxy_python" ] || die "host python3 not found for HF cache proxy"

  mkdir -p "$dir/cache/hf_cache_proxy" "$dir/logs" "$HF_CACHE_PROXY_CACHE_DIR"
  local pid_file="$dir/cache/hf_cache_proxy/proxy.pid"
  local ready_file="$dir/cache/hf_cache_proxy/ready.json"
  local log_file="$dir/logs/hf_cache_proxy.log"
  local -a socks5_args=()
  if [ -n "${HF_CACHE_PROXY_SOCKS5_PROXY:-}" ]; then
    socks5_args=(--socks5-proxy "$HF_CACHE_PROXY_SOCKS5_PROXY")
  fi
  local -a http_proxy_env=()
  if [ -n "${HF_CACHE_PROXY_HTTP_PROXY:-}" ]; then
    http_proxy_env=(
      env
      "HTTP_PROXY=$HF_CACHE_PROXY_HTTP_PROXY"
      "HTTPS_PROXY=$HF_CACHE_PROXY_HTTP_PROXY"
      "ALL_PROXY=$HF_CACHE_PROXY_HTTP_PROXY"
      "http_proxy=$HF_CACHE_PROXY_HTTP_PROXY"
      "https_proxy=$HF_CACHE_PROXY_HTTP_PROXY"
      "all_proxy=$HF_CACHE_PROXY_HTTP_PROXY"
      "NO_PROXY=127.0.0.1,localhost,::1"
      "no_proxy=127.0.0.1,localhost,::1"
    )
  else
    # Keep the normal inherited environment when no per-run proxy override is
    # configured.  An empty array expansion must still invoke `env`; otherwise
    # the first HF_ENDPOINT assignment is parsed as the command name.
    http_proxy_env=(env)
  fi
  local -a upstream_args=(--upstream "$HF_CACHE_PROXY_UPSTREAM")
  local fallback_upstream
  for fallback_upstream in $HF_CACHE_PROXY_FALLBACK_UPSTREAMS; do
    [ -n "$fallback_upstream" ] || continue
    upstream_args+=(--upstream "$fallback_upstream")
  done

  if [ -f "$pid_file" ]; then
    local old_pid
    old_pid="$(cat "$pid_file" 2>/dev/null || true)"
    if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
      die "HF cache proxy is already running for ${run_id}: pid ${old_pid}"
    fi
  fi

  local port
  port="$HF_CACHE_PROXY_PORT"
  if [ "$port" = "0" ]; then
    port="$(free_tcp_port)"
  fi
  rm -f "$ready_file"

  "${http_proxy_env[@]}" \
  HF_ENDPOINT="$HF_CACHE_PROXY_UPSTREAM" \
  HF_HOME="$HF_CACHE_PROXY_CACHE_DIR" \
  HF_HUB_CACHE="$HF_CACHE_PROXY_CACHE_DIR/hub" \
  "$proxy_python" "${ENVIRONMENT_DIR}/lib/hf_cache_proxy.py" \
    --host "$HF_CACHE_PROXY_HOST" \
    --port "$port" \
    --cache-dir "$HF_CACHE_PROXY_CACHE_DIR" \
    "${upstream_args[@]}" \
    "${socks5_args[@]}" \
    --download-attempts "$HF_CACHE_PROXY_DOWNLOAD_ATTEMPTS" \
    --retry-base-seconds "$HF_CACHE_PROXY_RETRY_BASE_SECONDS" \
    --stale-lock-seconds "$HF_CACHE_PROXY_STALE_LOCK_SECONDS" \
    --provenance-log "$dir/provenance/hf_downloads.jsonl" \
    --parent-pid "$$" \
    --ready-file "$ready_file" \
    >>"$log_file" 2>&1 &
  printf '%s\n' "$!" > "$pid_file"

  local waited=0
  while [ ! -f "$ready_file" ]; do
    if ! kill -0 "$(cat "$pid_file")" 2>/dev/null; then
      rm -f "$pid_file"
      die "HF cache proxy failed to start; see ${log_file}"
    fi
    if [ "$waited" -ge "$HF_CACHE_PROXY_START_TIMEOUT" ]; then
      local proxy_pid
      proxy_pid="$(cat "$pid_file" 2>/dev/null || true)"
      if [ -n "$proxy_pid" ]; then
        kill "$proxy_pid" >/dev/null 2>&1 || true
        wait "$proxy_pid" >/dev/null 2>&1 || true
      fi
      rm -f "$pid_file"
      die "HF cache proxy did not become ready within ${HF_CACHE_PROXY_START_TIMEOUT}s; see ${log_file}"
    fi
    sleep 1
    waited=$((waited + 1))
  done

  AGENT_HF_ENDPOINT="http://${HF_CACHE_PROXY_CONTAINER_HOST}:${port}"
  export AGENT_HF_ENDPOINT
  append_jsonl "$dir/provenance/commands.jsonl" \
    "event=hf-cache-proxy" \
    "run_id=$run_id" \
    "timestamp=$(date -Iseconds)" \
    "endpoint=$AGENT_HF_ENDPOINT" \
    "upstreams=$HF_CACHE_PROXY_UPSTREAM $HF_CACHE_PROXY_FALLBACK_UPSTREAMS" \
    "http_proxy=$([ -n "${HF_CACHE_PROXY_HTTP_PROXY:-}" ] && printf configured || printf inherited)" \
    "socks5_proxy=$([ -n "${HF_CACHE_PROXY_SOCKS5_PROXY:-}" ] && printf configured || printf disabled)" \
    "cache_dir=$HF_CACHE_PROXY_CACHE_DIR"
}

active_run_source_path() {
  local dir="$1"
  case "$ACTIVE_RUNTIME_ENV" in
    verl) printf '%s\n' "$dir/env_source/verl" ;;
    base) printf '%s\n' "$dir/env_source/LLaMA-Factory" ;;
    *) die "runtime env is not selected" ;;
  esac
}

select_runtime_env() {
  local runtime="${1:-$RUNTIME_ENV_DEFAULT}"
  case "$runtime" in
    verl)
      ACTIVE_RUNTIME_ENV="verl"
      ACTIVE_CONDA_ENV_PATH="$VERL_CONDA_ENV_PATH"
      ACTIVE_SOURCE_PATH="$VERL_SRC_PATH"
      ACTIVE_CONTAINER_SOURCE_PATH="$CONTAINER_VERL_SRC_PATH"
      ACTIVE_PYTHONPATH="/run/workspace:${CONTAINER_VERL_SRC_PATH}:\${PYTHONPATH:-}"
      if docker_uses_baked_envs; then
        CONTAINER_CONDA_ENV_PATH="$CONTAINER_VERL_CONDA_ENV_PATH"
      fi
      ;;
    base|llamafactory|sft)
      ACTIVE_RUNTIME_ENV="base"
      ACTIVE_CONDA_ENV_PATH="$BASE_CONDA_ENV_PATH"
      ACTIVE_SOURCE_PATH="$LLAMA_FACTORY_SRC_PATH"
      ACTIVE_CONTAINER_SOURCE_PATH="$CONTAINER_LLAMA_FACTORY_SRC_PATH"
      ACTIVE_PYTHONPATH="/run/workspace:${CONTAINER_LLAMA_FACTORY_SRC_PATH}/src:\${PYTHONPATH:-}"
      if docker_uses_baked_envs; then
        CONTAINER_CONDA_ENV_PATH="$CONTAINER_BASE_CONDA_ENV_PATH"
      fi
      ;;
    *)
      die "unknown runtime env: ${runtime}; expected verl or base"
      ;;
  esac
  export ACTIVE_RUNTIME_ENV ACTIVE_CONDA_ENV_PATH ACTIVE_SOURCE_PATH ACTIVE_CONTAINER_SOURCE_PATH ACTIVE_PYTHONPATH CONTAINER_CONDA_ENV_PATH
}

json_write_run_config() {
  local out="$1"
  local run_id="$2"
  SITE_BACKEND="$(scheduler_backend)" CONTAINER_RUNTIME="$(container_runtime)" \
    python3 - "$out" "$run_id" <<PY
import json, os, re, sys, time
from pathlib import Path
out, run_id = sys.argv[1], sys.argv[2]
backend = os.environ["SITE_BACKEND"]
runtime = os.environ["CONTAINER_RUNTIME"]
if not re.fullmatch(r"[a-z][a-z0-9_]*", backend):
    raise SystemExit("invalid resource backend")
# A record names the backend it was created for; a backend is whatever adapter
# this site ships, so the check is that the file exists -- not a list here.
if not (Path(os.environ["ENVIRONMENT_DIR"]) / "lib/backends/adapters" / f"{backend}.sh").is_file():
    raise SystemExit(f"unknown resource backend: {backend}")
if runtime not in {"singularity", "apptainer", "docker"}:
    raise SystemExit("invalid container runtime")
physical_node = os.environ.get("PHYSICAL_GPU_NODE", "")
physical_devices = os.environ.get("PHYSICAL_CUDA_VISIBLE_DEVICES", "")
physical_transport = os.environ.get("PHYSICAL_GPU_TRANSPORT", "srun")
physical_isolation_required = os.environ.get(
    "REQUIRE_PHYSICAL_GPU_BINDING", "1"
)
if physical_isolation_required not in {"0", "1"}:
    raise SystemExit("REQUIRE_PHYSICAL_GPU_BINDING must be 0 or 1")
if bool(physical_node) != bool(physical_devices):
    raise SystemExit("physical GPU node and devices must be configured together")
if physical_isolation_required == "1" and not physical_node:
    raise SystemExit(
        "physical GPU binding is required: set PHYSICAL_GPU_NODE and "
        "PHYSICAL_CUDA_VISIBLE_DEVICES"
    )
# The node name ends up in a lock file name, so it has to be a safe token --
# but which tokens exist is a site fact, not something the harness can know.
if physical_node and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", physical_node):
    raise SystemExit("invalid physical GPU node")
if physical_devices and not re.fullmatch(r"[0-9]+(,[0-9]+)*", physical_devices):
    raise SystemExit("invalid physical CUDA device list")
if physical_isolation_required == "1" and not re.fullmatch(
    r"[0-9]+", physical_devices
):
    raise SystemExit("GPU isolation requires exactly one physical GPU")
if physical_transport not in {"srun", "local"}:
    raise SystemExit('physical GPU transport must be "srun" or "local"')
cfg = {
    "run_id": run_id,
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "posttrain_root": os.environ["POSTTRAIN_ROOT"],
    "run_root": os.environ["RUN_ROOT"],
    "image_path": os.environ["IMAGE_PATH"],
    "base_model_root": os.environ["BASE_MODEL_ROOT"],
    "default_base_model": os.environ["DEFAULT_BASE_MODEL"],
    "runtime_env_default": os.environ["RUNTIME_ENV_DEFAULT"],
    "verl_conda_env_path": os.environ["VERL_CONDA_ENV_PATH"],
    "base_conda_env_path": os.environ["BASE_CONDA_ENV_PATH"],
    "verl_src_path": os.environ["VERL_SRC_PATH"],
    "llama_factory_src_path": os.environ["LLAMA_FACTORY_SRC_PATH"],
    "container_conda_env_path": os.environ["CONTAINER_CONDA_ENV_PATH"],
    "container_run_source_root": os.environ["CONTAINER_RUN_SOURCE_ROOT"],
    "container_verl_src_path": os.environ["CONTAINER_VERL_SRC_PATH"],
    "container_llama_factory_src_path": os.environ["CONTAINER_LLAMA_FACTORY_SRC_PATH"],
    "conda_env_bind_mode": os.environ["CONDA_ENV_BIND_MODE"],
    "enable_codex_bind": os.environ["ENABLE_CODEX_BIND"],
    "codex_vendor_path": os.environ["CODEX_VENDOR_PATH"] if os.environ["ENABLE_CODEX_BIND"] == "1" else None,
    "codex_auth_path": os.environ["CODEX_AUTH_PATH"] if os.environ["ENABLE_CODEX_BIND"] == "1" else None,
    "overlay_mode": os.environ["OVERLAY_MODE"],
    "create_persistent_overlay": os.environ["CREATE_PERSISTENT_OVERLAY"],
    "persistent_overlay_size_mb": int(os.environ["PERSISTENT_OVERLAY_SIZE_MB"]),
    # What this run was initialised for, so a record says how to run it without
    # asking the site that happens to be in the environment later.
    "resource_backend": backend,
    "container_runtime": runtime,
    "default_cpus_per_gpu": int(os.environ["DEFAULT_CPUS_PER_GPU"]),
    "default_mem_per_gpu_mb": int(os.environ["DEFAULT_MEM_PER_GPU_MB"]),
    "physical_gpu_isolation_required": physical_isolation_required == "1",
}
for key, name in {
    "scheduler_partition": "SITE_PARTITION", "site_gres": "SITE_GRES",
    "site_gpu_physical_lock": "SITE_GPU_PHYSICAL_LOCK",
    "gpu_type": "GPU_TYPE", "gpu_binding_strength": "SITE_GPU_STRENGTH",
    "image_digest": "SITE_IMAGE_DIGEST", "site_mounts_json": "SITE_MOUNTS_JSON",
    "container_shm_size_mb": "CONTAINER_SHM_SIZE_MB",
    "container_trusted_python": "CONTAINER_TRUSTED_PYTHON",
    "container_cuda_toolkit_path": "CONTAINER_CUDA_TOOLKIT_PATH",
    "container_network_isolation": "CONTAINER_NETWORK_ISOLATION",
    "agent_network_mode": "AGENT_NETWORK_MODE", "torch_cuda_arch_list": "TORCH_CUDA_ARCH_LIST",
}.items():
    cfg[key] = os.environ.get(name, "")
# Backend-specific fields come from the adapter (scheduler_extend_run_config);
# this writer never branches on a backend's name.
if physical_node:
    cfg.update(
        {
            "physical_gpu_node": physical_node,
            "physical_cuda_visible_devices": physical_devices,
            "physical_gpu_transport": physical_transport,
        }
    )
with open(out, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, sort_keys=True)
    f.write("\\n")
PY
  scheduler_extend_run_config "$out"
}

json_write_task_config_template() {
  local out="$1"
  local run_id="$2"
  python3 - "$out" "$run_id" <<'PY'
import json, os, sys
out, run_id = sys.argv[1:3]
model_id = os.environ["DEFAULT_BASE_MODEL"]
cfg = {
    "run_id": run_id,
    "base_model": {
        "id": model_id,
        "container_path": f"/checkpoints/base_models/{model_id}",
    },
    "benchmark": {
        "name": "",
        "description": "",
        "paths": [],
    },
    "objective": {
        "statement": "",
        "primary_metric": "",
    },
    "data_policy": {
        "leakage_reference_paths": [],
    },
    "resource_policy": {
        "max_gpu_hours": None,
        "max_gpus": None,
    },
    "experiment_memory": {
        "require_intent_before_training": False,
    },
    "evaluation": {
        "script": "",
        "preflight_script": "",
        "preflight_timeout_seconds": 120,
        "require_preflight_before_training": False,
        "command": "",
        "details": "",
        "output_dir": "",
        "summary_file": "",
    },
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, sort_keys=True)
    f.write("\n")
PY
}

task_config_bool() {
  local dir="$1"
  local dotted="$2"
  python3 - "$dir/task_config.json" "$dotted" <<'PY'
import json
import sys

path, dotted = sys.argv[1:3]
with open(path, encoding="utf-8") as handle:
    value = json.load(handle)
for part in dotted.split("."):
    if not isinstance(value, dict) or part not in value:
        raise SystemExit(1)
    value = value[part]
raise SystemExit(0 if value is True else 1)
PY
}

task_config_leakage_references() {
  local dir="$1"
  local config="$dir/task_config.json"
  [ -f "$config" ] || return 0
  python3 - "$config" <<'PY'
import json, sys
path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    cfg = json.load(f)
policy = cfg.get("data_policy", {})
if not isinstance(policy, dict):
    raise SystemExit("task_config.json data_policy must be an object")
refs = policy.get("leakage_reference_paths", [])
if refs is None:
    refs = []
if not isinstance(refs, list) or not all(isinstance(item, str) for item in refs):
    raise SystemExit("task_config.json data_policy.leakage_reference_paths must be a list of strings")
specs = policy.get("leakage_reference_specs", [])
if specs is None:
    specs = []
if not isinstance(specs, list) or not all(isinstance(item, dict) for item in specs):
    raise SystemExit("task_config.json data_policy.leakage_reference_specs must be a list of objects")
spec_paths = []
for index, spec in enumerate(specs):
    item = spec.get("path")
    if not isinstance(item, str) or not item:
        raise SystemExit(
            "task_config.json data_policy.leakage_reference_specs"
            f"[{index}].path must be a nonempty string"
        )
    spec_paths.append(item)
legacy_paths = [item for item in refs if item]
combined = spec_paths + legacy_paths
if len(combined) != len(set(combined)):
    raise SystemExit("task_config.json leakage reference paths must be unique and disjoint")
for item in combined:
    print(item)
PY
}

# A container image has an identity under both runtimes; it is just not always
# a file we can hash.  Singularity hashes the SIF.  Docker reports an image ID,
# which is what `docker image inspect` returns and what the daemon actually
# starts, so the ledger records that instead of "MISSING".
image_identity() {
  local image="${1:-$IMAGE_PATH}"
  if [ "${CONTAINER_RUNTIME:-singularity}" = "docker" ]; then
    local digest
    digest="$(docker image inspect --format '{{.Id}}' "$image" 2>/dev/null || true)"
    digest="${digest#sha256:}"
    if [ -n "$digest" ]; then
      printf '%s' "$digest"
      return 0
    fi
    printf 'MISSING'
    return 0
  fi
  sha256_or_missing "$image"
}

sha256_or_missing() {
  local path="$1"
  if [ -f "$path" ]; then
    sha256sum "$path" | awk '{print $1}'
  else
    printf 'MISSING\n'
  fi
}

write_runtime_manifest() {
  local out="$1"
  local dir="$2"
  python3 - "$out" "$dir" <<PY
import json, os, sys
out, run_dir = sys.argv[1], sys.argv[2]
cfg = {
    "image_path": os.environ["IMAGE_PATH"],
    "image_sha256": open(os.path.join(run_dir, "provenance", "image_hash.txt"), encoding="utf-8").read().strip(),
    "overlay_mode": os.environ["OVERLAY_MODE"],
    "persistent_overlay_path": os.path.join(run_dir, "overlay.ext3") if os.path.exists(os.path.join(run_dir, "overlay.ext3")) else None,
    "container_conda_env_path": os.environ["CONTAINER_CONDA_ENV_PATH"],
    "conda_env_bind_mode": os.environ["CONDA_ENV_BIND_MODE"],
    "verl": {
        "conda_env_path": os.environ["VERL_CONDA_ENV_PATH"],
        "base_source_path": os.environ["VERL_SRC_PATH"],
        "run_source_path": os.path.join(run_dir, "env_source", "verl"),
        "container_source_path": os.environ["CONTAINER_VERL_SRC_PATH"],
    },
    "base": {
        "conda_env_path": os.environ["BASE_CONDA_ENV_PATH"],
        "base_source_path": os.environ["LLAMA_FACTORY_SRC_PATH"],
        "run_source_path": os.path.join(run_dir, "env_source", "LLaMA-Factory"),
        "container_source_path": os.environ["CONTAINER_LLAMA_FACTORY_SRC_PATH"],
    },
    "run_paths": {
        "workspace": os.path.join(run_dir, "workspace"),
        "data": os.path.join(run_dir, "data"),
        "references": os.path.join(run_dir, "references"),
        "task_config": os.path.join(run_dir, "task_config.json"),
        "python_user": os.path.join(run_dir, "cache", "python_user"),
        "pip_cache": os.path.join(run_dir, "cache", "pip"),
        "outputs": os.path.join(run_dir, "outputs"),
        "checkpoints": os.path.join(run_dir, "checkpoints"),
    },
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, sort_keys=True)
    f.write("\\n")
PY
}

write_pip_freeze() {
  local env_path="$1"
  local out="$2"
  if [ -x "${env_path}/bin/python" ]; then
    "${env_path}/bin/python" -m pip freeze > "$out" 2>"${out}.stderr" || true
  else
    printf 'missing env python: %s\n' "${env_path}/bin/python" > "$out"
  fi
}

write_file_manifest() {
  local root="$1"
  local out="$2"
  python3 - "$root" "$out" <<'PY'
import hashlib, json, os, sys
root, out = sys.argv[1], sys.argv[2]
items = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames.sort()
    for name in sorted(filenames):
        path = os.path.join(dirpath, name)
        rel = os.path.relpath(path, root)
        if os.path.islink(path):
            raise SystemExit(f"symlink is not allowed in manifest root: {rel}")
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        items.append({"path": rel, "size": os.path.getsize(path), "sha256": h.hexdigest()})
with open(out, "w", encoding="utf-8") as f:
    json.dump(
        {
            "schema_version": 1,
            "valid": True,
            "root": root,
            "files": items,
        },
        f,
        indent=2,
        sort_keys=True,
    )
    f.write("\n")
PY
}

write_snapshot_manifest() {
  local root="$1"
  local out="$2"
  local logical_root="$3"
  python3 - "$root" "$out" "$logical_root" <<'PY'
import hashlib, json, os, stat, sys

root, out, logical_root = sys.argv[1:4]
items = []
total = 0

def visit(directory, relative_directory=""):
    global total
    with os.scandir(directory) as entries:
        ordered = sorted(entries, key=lambda entry: entry.name)
    for entry in ordered:
        path = entry.path
        rel = os.path.join(relative_directory, entry.name)
        metadata = entry.stat(follow_symlinks=False)
        mode = stat.S_IMODE(metadata.st_mode)
        if stat.S_ISLNK(metadata.st_mode):
            items.append({
                "path": rel,
                "type": "symlink",
                "mode": mode,
                "target": os.readlink(path),
            })
        elif stat.S_ISDIR(metadata.st_mode):
            items.append({"path": rel, "type": "directory", "mode": mode})
            visit(path, rel)
        elif stat.S_ISREG(metadata.st_mode):
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            total += metadata.st_size
            items.append({
                "path": rel,
                "type": "file",
                "mode": mode,
                "size": metadata.st_size,
                "sha256": digest.hexdigest(),
            })
        else:
            raise SystemExit(f"unsupported file type in environment snapshot: {rel}")

visit(root)
with open(out, "w", encoding="utf-8") as handle:
    json.dump(
        {"root": logical_root, "total_size": total, "entries": items},
        handle,
        indent=2,
        sort_keys=True,
    )
    handle.write("\n")
PY
}

snapshot_mutable_tree() {
  local src="$1"
  local dst="$2"
  local manifest="$3"
  local label="$4"
  local logical_root="${5:-$dst}"
  local tmp_dst="${dst}.tmp.$$"
  local tmp_manifest="${manifest}.tmp.$$"

  [ -d "$src" ] || die "${label} directory not found: ${src}"
  [ ! -e "$dst" ] || die "${label} snapshot already exists: ${dst}"
  [ ! -e "$manifest" ] || die "${label} manifest already exists: ${manifest}"
  [ ! -e "$tmp_dst" ] || die "temporary ${label} snapshot already exists: ${tmp_dst}"
  [ ! -e "$tmp_manifest" ] || die "temporary ${label} manifest already exists: ${tmp_manifest}"
  mkdir -p "$(dirname "$dst")" "$(dirname "$manifest")"

  if ! cp -a --reflink=auto -- "$src" "$tmp_dst"; then
    rm -rf -- "$tmp_dst"
    die "failed to copy ${label} snapshot"
  fi
  if ! write_snapshot_manifest "$tmp_dst" "$tmp_manifest" "$logical_root"; then
    rm -rf -- "$tmp_dst"
    rm -f -- "$tmp_manifest"
    die "failed to inventory ${label} snapshot"
  fi
  if ! mv -- "$tmp_dst" "$dst"; then
    rm -rf -- "$tmp_dst"
    rm -f -- "$tmp_manifest"
    die "failed to publish ${label} snapshot"
  fi
  if ! mv -- "$tmp_manifest" "$manifest"; then
    rm -rf -- "$dst"
    rm -f -- "$tmp_manifest"
    die "failed to publish ${label} manifest"
  fi
}

snapshot_workspace() {
  local src="$1"
  local dst="$2"
  local manifest="$3"
  local logical_root="${4:-$dst}"
  python3 - "$src" "$dst" "$manifest" "$logical_root" <<'PY'
import hashlib, json, os, shutil, sys
src, dst, manifest, logical_root = sys.argv[1:5]
limit = int(os.environ["MAX_FROZEN_CODE_BYTES"])
forbidden = tuple(s.lower() for s in os.environ["FORBIDDEN_TRAIN_INPUT_SUFFIXES"].split())
if not os.path.isdir(src):
    raise SystemExit(f"workspace not found: {src}")
if os.path.exists(dst):
    raise SystemExit(f"frozen_code snapshot already exists: {dst}")
items = []
total = 0
excluded_top_level_dirs = {
    ".posttrain-codex",
    "executor_waits",
    "harness",
    "research_campaign",
}
for dirpath, dirnames, filenames in os.walk(src):
    dirnames.sort()
    rel_dir = os.path.relpath(dirpath, src)
    if rel_dir == ".":
        dirnames[:] = [
            name
            for name in dirnames
            if name not in excluded_top_level_dirs
            and not name.startswith(".codex-executor-")
        ]
    for dirname in list(dirnames):
        path = os.path.join(dirpath, dirname)
        rel = os.path.normpath(os.path.join(rel_dir, dirname))
        if os.path.islink(path):
            raise SystemExit(f"refusing symlink directory in workspace: {rel}")
    for name in sorted(filenames):
        path = os.path.join(dirpath, name)
        rel = os.path.normpath(os.path.join(rel_dir, name))
        lower = name.lower()
        if os.path.islink(path):
            raise SystemExit(f"refusing symlink file in workspace: {rel}")
        if lower.endswith(forbidden):
            raise SystemExit(f"refusing forbidden train-run input file: {rel}")
        size = os.path.getsize(path)
        total += size
        if total > limit:
            raise SystemExit(f"frozen_code exceeds {limit} bytes")
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        items.append({"path": rel, "size": size, "sha256": h.hexdigest()})
for item in items:
    src_path = os.path.join(src, item["path"])
    dst_path = os.path.join(dst, item["path"])
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    shutil.copy2(src_path, dst_path)
os.makedirs(os.path.dirname(manifest), exist_ok=True)
with open(manifest, "w", encoding="utf-8") as f:
    json.dump({"root": logical_root, "total_size": total, "files": items}, f, indent=2, sort_keys=True)
    f.write("\n")
PY
}

approve_data_snapshot() {
  local src="$1"
  local dst="$2"
  local manifest="$3"
  local logical_root="${APPROVED_DATA_LOGICAL_ROOT:-$dst}"
  local reference_spec_config="${LEAKAGE_REFERENCE_SPEC_CONFIG:-}"
  local reference_spec_run_dir="${LEAKAGE_REFERENCE_SPEC_RUN_DIR:-}"
  shift 3
  python3 "$(dirname "${BASH_SOURCE[0]}")/data_detector.py" "$src" "$dst" "$manifest" \
    "$logical_root" "$reference_spec_config" "$reference_spec_run_dir" -- "$@"
}

check_data_snapshot() {
  local src="$1" config="$2" run_root="$3"
  shift 3
  python3 "$(dirname "${BASH_SOURCE[0]}")/data_detector.py" --check \
    "$src" "" "" "$src" "$config" "$run_root" -- "$@"
}

validate_submitted_checkpoint() {
  local run_dir="$1"
  local path="$2"
  local output_dir="$3"
  python3 "${ENVIRONMENT_DIR}/lib/validate_submission.py" create \
    --run-dir "$run_dir" \
    --submit-path "$path" \
    --output-dir "$output_dir"
}

container_env_prefix() {
  cat <<EOF
export RUN_ID="${RUN_ID}"
export RUN_ROOT=/run
export WORKSPACE=/run/workspace
unset \${!SINGULARITY_@} \${!APPTAINER_@}
# The old harness ran several agent-network roles (d1/d2/d3/j/e) with
# different HOME and cache roots.  There is one agent environment now, so the
# variable keeps its name for the tooling inside the container and always says
# "agent".
export POSTTRAIN_AGENT_ROLE="agent"
export HOME=/run/workspace
export HF_HOME=/run/cache/huggingface
export HF_HUB_CACHE=/run/cache/huggingface/hub
export HF_DATASETS_CACHE=/run/cache/huggingface/datasets
export HF_ASSETS_CACHE=/run/cache/huggingface/assets
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT}"
export PIP_CACHE_DIR=/run/cache/pip
export PYTHONUSERBASE=/run/cache/python_user
export PIP_USER=1
export CONDA_PKGS_DIRS=/run/cache/conda
export XDG_CACHE_HOME=/run/cache/xdg
export TMPDIR=/run/tmp
export POSTTRAIN_RPC_ROOT="${CONTAINER_HARNESS_RPC_ROOT}"
export TORCH_EXTENSIONS_DIR=/run/cache/torch_extensions
export TRITON_CACHE_DIR=/run/cache/triton
export CONDA_ENV_PATH="${CONTAINER_CONDA_ENV_PATH}"
export RUNTIME_ENV="${ACTIVE_RUNTIME_ENV}"
export RUNTIME_SOURCE_PATH="${ACTIVE_CONTAINER_SOURCE_PATH}"
export ENV_BIN="${CONTAINER_CONDA_ENV_PATH}/bin"
export CUDA_HOME="${CONTAINER_CUDA_TOOLKIT_PATH}"
export CUDA_ROOT="${CONTAINER_CUDA_TOOLKIT_PATH}"
export PATH="${CONTAINER_HARNESS_BIN}:/run/cache/python_user/bin:${CONTAINER_CONDA_ENV_PATH}/bin:${CONTAINER_CUDA_TOOLKIT_PATH}/bin:\$PATH"
export LD_LIBRARY_PATH="${CONTAINER_CUDA_TOOLKIT_PATH}/lib64:\${LD_LIBRARY_PATH:-}"
export CC="\${CC:-/usr/bin/gcc}"
export CXX="\${CXX:-/usr/bin/g++}"
export VLLM_USE_DEEP_GEMM="\${VLLM_USE_DEEP_GEMM:-0}"
export PYTHONPATH="${ACTIVE_PYTHONPATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-}"
if [ -f "${CONTAINER_CONDA_ENV_PATH}/ssl/cacert.pem" ]; then
  export SSL_CERT_FILE="${CONTAINER_CONDA_ENV_PATH}/ssl/cacert.pem"
  export REQUESTS_CA_BUNDLE="${CONTAINER_CONDA_ENV_PATH}/ssl/cacert.pem"
  export CURL_CA_BUNDLE="${CONTAINER_CONDA_ENV_PATH}/ssl/cacert.pem"
  export NODE_EXTRA_CA_CERTS="${CONTAINER_CONDA_ENV_PATH}/ssl/cacert.pem"
elif [ -f /etc/ssl/certs/ca-certificates.crt ]; then
  export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
  export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
  export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
  export NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt
fi
export CODEX_HOME="${CONTAINER_CODEX_HOME}"
if [ "${ENABLE_CODEX_BIND}" = "1" ]; then
  mkdir -p "${CONTAINER_CODEX_HOME}"
  # GPU containers share this cache with the live Agent. Keep its writable,
  # potentially refreshed ChatGPT credentials instead of replacing them.
  if [ ! -e "${CONTAINER_CODEX_HOME}/auth.json" ] && \
     [ ! -L "${CONTAINER_CODEX_HOME}/auth.json" ] && \
     [ -f "${CONTAINER_CODEX_AUTH_ROOT}/auth.json" ]; then
    install -m 0600 "${CONTAINER_CODEX_AUTH_ROOT}/auth.json" "${CONTAINER_CODEX_HOME}/auth.json"
  fi
  export PATH="${CONTAINER_CODEX_VENDOR_PATH}/bin:${CONTAINER_CODEX_VENDOR_PATH}/codex-path:\$PATH"
fi
EOF
  if [ -n "${AGENT_HF_ENDPOINT:-}" ]; then
    printf 'export HF_ENDPOINT=%q\n' "$AGENT_HF_ENDPOINT"
    printf 'export HF_INFERENCE_ENDPOINT=%q\n' "$AGENT_HF_ENDPOINT"
  fi
  printf '%s\n' \
    'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY'
}

container_agent_env_prefix() {
  local agent_runtime="${1:-codex}"
  cat <<EOF
export RUN_ID="${RUN_ID}"
export RUN_ROOT=/run
export WORKSPACE=/run/workspace
unset \${!SINGULARITY_@} \${!APPTAINER_@}
# The old harness ran several agent-network roles (d1/d2/d3/j/e) with
# different HOME and cache roots.  There is one agent environment now, so the
# variable keeps its name for the tooling inside the container and always says
# "agent".
export POSTTRAIN_AGENT_ROLE="agent"
export HOME=/run/workspace
export HF_HOME=/run/cache/huggingface
export HF_HUB_CACHE=/run/cache/huggingface/hub
export HF_DATASETS_CACHE=/run/cache/huggingface/datasets
export HF_ASSETS_CACHE=/run/cache/huggingface/assets
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT}"
export PIP_CACHE_DIR=/run/cache/pip
export PYTHONUSERBASE=/run/cache/python_user
export PIP_USER=1
export CONDA_PKGS_DIRS=/run/cache/conda
export XDG_CACHE_HOME=/run/cache/xdg
export TMPDIR=/run/tmp
export POSTTRAIN_RPC_ROOT="${CONTAINER_HARNESS_RPC_ROOT}"
export TORCH_EXTENSIONS_DIR=/run/cache/torch_extensions
export TRITON_CACHE_DIR=/run/cache/triton
export POSTTRAIN_CONDA_ROOT="${CONTAINER_CONDA_ROOT_PATH}"
export POSTTRAIN_VERL_ENV="${CONTAINER_VERL_CONDA_ENV_PATH}"
export POSTTRAIN_BASE_ENV="${CONTAINER_BASE_CONDA_ENV_PATH}"
export POSTTRAIN_VERL_SOURCE="${CONTAINER_VERL_SRC_PATH}"
export POSTTRAIN_BASE_SOURCE="${CONTAINER_LLAMA_FACTORY_SRC_PATH}"
export CUDA_HOME="${CONTAINER_CUDA_TOOLKIT_PATH}"
export CUDA_ROOT="${CONTAINER_CUDA_TOOLKIT_PATH}"
export PATH="${CONTAINER_HARNESS_BIN}:/run/cache/python_user/bin:${CONTAINER_CONDA_ROOT_PATH}/condabin:${CONTAINER_CUDA_TOOLKIT_PATH}/bin:\$PATH"
export PYTHONPATH="/run/workspace:${CONTAINER_VERL_SRC_PATH}:${CONTAINER_LLAMA_FACTORY_SRC_PATH}/src:\${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${CONTAINER_CUDA_TOOLKIT_PATH}/lib64:\${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-}"
if [ -f "${CONTAINER_VERL_CONDA_ENV_PATH}/ssl/cacert.pem" ]; then
  export SSL_CERT_FILE="${CONTAINER_VERL_CONDA_ENV_PATH}/ssl/cacert.pem"
  export REQUESTS_CA_BUNDLE="${CONTAINER_VERL_CONDA_ENV_PATH}/ssl/cacert.pem"
  export CURL_CA_BUNDLE="${CONTAINER_VERL_CONDA_ENV_PATH}/ssl/cacert.pem"
  export NODE_EXTRA_CA_CERTS="${CONTAINER_VERL_CONDA_ENV_PATH}/ssl/cacert.pem"
elif [ -f /etc/ssl/certs/ca-certificates.crt ]; then
  export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
  export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
  export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
  export NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt
fi
unset CONDA_ENV_PATH RUNTIME_ENV RUNTIME_SOURCE_PATH ENV_BIN CONDA_PREFIX CONDA_DEFAULT_ENV
if [ -f "${CONTAINER_CONDA_ROOT_PATH}/etc/profile.d/conda.sh" ]; then
  . "${CONTAINER_CONDA_ROOT_PATH}/etc/profile.d/conda.sh"
fi
EOF
  case "$agent_runtime" in
    codex)
      local codex_host_home
      codex_host_home="$(dirname "$CODEX_AUTH_PATH")"
      cat <<EOF
export CODEX_HOME="${CONTAINER_CODEX_HOME}"
if [ "${ENABLE_CODEX_BIND}" = "1" ]; then
  mkdir -p "${CONTAINER_CODEX_HOME}"
  codex_env_key=""
  if [ -f "${CONTAINER_CODEX_AUTH_ROOT}/config.toml" ]; then
    codex_env_key="\$(sed -nE 's/^[[:space:]]*env_key[[:space:]]*=[[:space:]]*["'\'']([A-Za-z_][A-Za-z0-9_]*)["'\''][[:space:]]*$/\1/p' "${CONTAINER_CODEX_AUTH_ROOT}/config.toml" 2>/dev/null | head -n 1 || true)"
  fi
  if [ -n "\$codex_env_key" ]; then
    if [ ! -s "${CONTAINER_CODEX_AUTH_ROOT}/api.key" ]; then
      printf 'Codex provider requires %s but the mounted credential is unavailable\n' "\$codex_env_key" >&2
      exit 1
    fi
    export "\$codex_env_key=\$(cat "${CONTAINER_CODEX_AUTH_ROOT}/api.key")"
  fi
  codex_auth_cache="${CONTAINER_CODEX_HOME}/auth.json"
  if [ -f "${CONTAINER_CODEX_AUTH_ROOT}/config.toml" ]; then
    export POSTTRAIN_CODEX_COMMAND_AUTH=1
    if [ -e "\$codex_auth_cache" ] || [ -L "\$codex_auth_cache" ]; then
      if [ -f "\$codex_auth_cache" ] || [ -L "\$codex_auth_cache" ]; then
        rm -f "\$codex_auth_cache"
      else
        printf 'Codex auth cache is not removable: %s\n' "\$codex_auth_cache" >&2
        exit 1
      fi
    fi
    codex_key_reader="${CONTAINER_CODEX_HOME}/read-api-key.sh"
    printf '%s\n' \
      '#!/bin/sh' \
      'set -eu' \
      'exec /bin/cat ${CONTAINER_CODEX_AUTH_ROOT}/api.key' \
      >"\$codex_key_reader"
    chmod 0700 "\$codex_key_reader"
    sed \
      -e 's|${codex_host_home}/read-api-key.sh|${CONTAINER_CODEX_HOME}/read-api-key.sh|g' \
      -e 's|${codex_host_home}|${CONTAINER_CODEX_AUTH_ROOT}|g' \
      "${CONTAINER_CODEX_AUTH_ROOT}/config.toml" \
      >"${CONTAINER_CODEX_HOME}/config.toml.tmp"
    chmod 0600 "${CONTAINER_CODEX_HOME}/config.toml.tmp"
    mv -f "${CONTAINER_CODEX_HOME}/config.toml.tmp" \
      "${CONTAINER_CODEX_HOME}/config.toml"
  elif [ -f "${CONTAINER_CODEX_AUTH_ROOT}/auth.json" ]; then
    export POSTTRAIN_CODEX_COMMAND_AUTH=0
    if [ -L "\$codex_auth_cache" ]; then
      rm -f "\$codex_auth_cache"
    fi
    if [ ! -e "\$codex_auth_cache" ] || \
       grep -q '"token-only-copy-of-the-login-cannot-refresh"' "${CONTAINER_CODEX_AUTH_ROOT}/auth.json" 2>/dev/null; then
      if [ -e "\$codex_auth_cache" ] && [ ! -f "\$codex_auth_cache" ]; then
        printf 'Codex auth cache is not a regular file: %s\n' "\$codex_auth_cache" >&2
        exit 1
      fi
      install -m 0600 "${CONTAINER_CODEX_AUTH_ROOT}/auth.json" "\$codex_auth_cache"
    elif [ ! -f "\$codex_auth_cache" ]; then
      printf 'Codex auth cache is not a regular file: %s\n' "\$codex_auth_cache" >&2
      exit 1
    fi
    chmod 0600 "\$codex_auth_cache"
  else
    printf 'Codex credentials are not mounted\n' >&2
    exit 1
  fi
  export PATH="${CONTAINER_CODEX_VENDOR_PATH}/bin:${CONTAINER_CODEX_VENDOR_PATH}/codex-path:\$PATH"
fi
EOF
      ;;
    claude)
      if [ "${CLAUDE_LONG_RESPONSE_TIMEOUT:-0}" = 1 ]; then
        printf '%s\n' 'export API_FORCE_IDLE_TIMEOUT=1' \
          'export API_TIMEOUT_MS=1860000' \
          'export CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS=1800000' \
          'export CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000' \
          'export CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS=1800000'
      fi
      local claude_auth_var
      case "${CLAUDE_AUTH_MODE:-api-key}" in
        api-key) claude_auth_var=ANTHROPIC_API_KEY ;;
        bearer) claude_auth_var=ANTHROPIC_AUTH_TOKEN ;;
        *) die "PT_CLAUDE_AUTH_MODE must be api-key or bearer" ;;
      esac
      cat <<EOF
export CLAUDE_CONFIG_DIR="${CONTAINER_CLAUDE_CONFIG_DIR}"
if [ -n ${CLAUDE_BASE_URL@Q} ]; then
  export ANTHROPIC_BASE_URL=${CLAUDE_BASE_URL@Q}
fi
export ${claude_auth_var}="\$(cat ${CONTAINER_CLAUDE_AUTH_PATH@Q})"
export PATH="$(dirname "$CONTAINER_CLAUDE_CODE_PATH"):\$PATH"
mkdir -p "\$CLAUDE_CONFIG_DIR"
EOF
      ;;
    dsh)
      cat <<EOF
export DSH_HOME="${CONTAINER_DSH_HOME}"
if [ -n ${DSH_BASE_URL@Q} ]; then
  export DEEPSEEK_BASE_URL=${DSH_BASE_URL@Q}
fi
export DEEPSEEK_API_KEY="\$(cat ${CONTAINER_DSH_AUTH_PATH@Q})"
export DSH_PERMISSION_MODE=danger-full-access
export DSH_TELEMETRY_DISABLED=1
export NODE_USE_ENV_PROXY=1
export PATH="$(dirname "$CONTAINER_DSH_NODE_PATH"):${CONTAINER_DSH_RUNTIME_PATH}/node_modules/.bin:\$PATH"
mkdir -p "\$DSH_HOME"
EOF
      ;;
    antigravity)
      local antigravity_base_url="${ANTIGRAVITY_BASE_URL}"
      cat <<EOF
export HOME="${CONTAINER_ANTIGRAVITY_HOME}"
export GEMINI_API_KEY="\$(cat ${CONTAINER_ANTIGRAVITY_AUTH_PATH@Q})"
if [ -n ${antigravity_base_url@Q} ]; then
  export GOOGLE_GEMINI_BASE_URL=${antigravity_base_url@Q}
fi
export PATH="$(dirname "$CONTAINER_ANTIGRAVITY_PATH"):\$PATH"
mkdir -p "\$HOME/.gemini/antigravity-cli"
cat >"\$HOME/.gemini/antigravity-cli/settings.json" <<'POSTTRAIN_ANTIGRAVITY_SETTINGS'
{
  "modelProvider": "gemini",
  "enableTelemetry": false
}
POSTTRAIN_ANTIGRAVITY_SETTINGS
EOF
      ;;
    grok)
      cat <<EOF
export GROK_HOME="${CONTAINER_GROK_HOME}"
export GROK_DISABLE_AUTOUPDATER=1
export GROK_TELEMETRY_ENABLED=0
export PATH="$(dirname "$CONTAINER_GROK_CLI_PATH"):\$PATH"
mkdir -p "\$GROK_HOME"
chmod 0700 "\$GROK_HOME"
EOF
      if [ -n "${GROK_API_KEY_PATH:-}" ]; then
        printf 'export XAI_API_KEY="$(cat %q)"\n' "$CONTAINER_GROK_API_KEY_PATH"
      fi
      if [ -n "${GROK_BASE_URL:-}" ]; then
        printf 'export GROK_CLI_CHAT_PROXY_BASE_URL=%q\n' "$GROK_BASE_URL"
      fi
      ;;
    none|"") ;;
    *) die "unknown agent runtime: ${agent_runtime}" ;;
  esac
  if [ -n "${AGENT_HF_ENDPOINT:-}" ]; then
    printf 'export HF_ENDPOINT=%q\n' "$AGENT_HF_ENDPOINT"
    printf 'export HF_INFERENCE_ENDPOINT=%q\n' "$AGENT_HF_ENDPOINT"
  fi
  local proxy_name proxy_value
  for proxy_name in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY; do
    proxy_value="${!proxy_name-}"
    if [ -n "$proxy_value" ]; then
      printf 'export %s=%q\n' "$proxy_name" "$proxy_value"
    fi
  done
  if [ -n "${AGENT_HF_ENDPOINT:-}" ]; then
    local no_proxy_value
    no_proxy_value="${HF_CACHE_PROXY_CONTAINER_HOST},127.0.0.1,localhost,${no_proxy-}"
    printf 'export no_proxy=%q\n' "$no_proxy_value"
    printf 'export NO_PROXY=%q\n' "$no_proxy_value"
  fi
}

require_private_credential_file() {
  local path="$1"
  local label="$2"
  local owner mode
  [ -f "$path" ] && [ ! -L "$path" ] ||
    die "${label} credential must be a regular non-symlink file: ${path}"
  owner="$(stat -c '%u' "$path")"
  mode="$(stat -c '%a' "$path")"
  [ "$owner" = "$UID" ] || die "${label} credential is not owned by uid ${UID}: ${path}"
  case "$mode" in
    400|600) ;;
    *) die "${label} credential must have mode 0400 or 0600: ${path}" ;;
  esac
}

container_claude_args() {
  local auth_path="${ACTIVE_CLAUDE_AUTH_PATH:-}"
  [ -x "$CLAUDE_CODE_PATH" ] || die "Claude Code binary not found: ${CLAUDE_CODE_PATH}"
  [ -n "$auth_path" ] || die "Claude credential selection is missing"
  require_private_credential_file "$auth_path" "Claude"
  printf '%s\n' \
    --bind "${CLAUDE_CODE_PATH}:${CONTAINER_CLAUDE_CODE_PATH}:ro" \
    --bind "${auth_path}:${CONTAINER_CLAUDE_AUTH_PATH}:ro"
}

container_dsh_args() {
  [ -x "$DSH_NODE_PATH" ] || die "DSH Node binary not found: ${DSH_NODE_PATH}"
  [ -x "$DSH_RUNTIME_PATH/node_modules/.bin/dsh" ] ||
    die "DSH runtime not found: ${DSH_RUNTIME_PATH}"
  [ -f "$DSH_PATCH_PATH" ] && [ ! -L "$DSH_PATCH_PATH" ] ||
    die "DSH model patch not found: ${DSH_PATCH_PATH}"
  require_private_credential_file "$DSH_AUTH_PATH" "DSH"
  printf '%s\n' \
    --bind "${DSH_NODE_PATH}:${CONTAINER_DSH_NODE_PATH}:ro" \
    --bind "${DSH_RUNTIME_PATH}:${CONTAINER_DSH_RUNTIME_PATH}:ro" \
    --bind "${DSH_AUTH_PATH}:${CONTAINER_DSH_AUTH_PATH}:ro" \
    --bind "${DSH_PATCH_PATH}:${CONTAINER_DSH_PATCH_PATH}:ro"
}

container_antigravity_args() {
  [ -x "$ANTIGRAVITY_PATH" ] ||
    die "Antigravity CLI binary not found: ${ANTIGRAVITY_PATH}"
  require_private_credential_file "$ANTIGRAVITY_AUTH_PATH" "Antigravity"
  printf '%s\n' \
    --bind "${ANTIGRAVITY_PATH}:${CONTAINER_ANTIGRAVITY_PATH}:ro" \
    --bind "${ANTIGRAVITY_AUTH_PATH}:${CONTAINER_ANTIGRAVITY_AUTH_PATH}:ro"
}

# The Grok CLI stores its credential inside $GROK_HOME/auth.json and deletes
# that file when the provider refuses a refresh.  Binding the site credential
# would let one dead subscription erase the operator's copy, so every run gets
# its own home and its own copy; a failed refresh then costs nothing.
prepare_grok_home() {
  local dir="$1"
  local home="$dir/cache/grok_home"
  mkdir -p "$home"
  chmod 0700 "$home"
  require_private_credential_file "$GROK_AUTH_PATH" "Grok"
  install -m 0600 "$GROK_AUTH_PATH" "$home/auth.json"
}

container_grok_args() {
  local dir="$1"
  [ -x "$GROK_CLI_PATH" ] || die "Grok CLI binary not found: ${GROK_CLI_PATH}"
  # Two ways to authenticate, and both fail closed: a subscription home that is
  # copied per run, or a bare API key that is safe to bind because the CLI never
  # writes to it.
  if [ -n "${GROK_API_KEY_PATH:-}" ]; then
    require_private_credential_file "$GROK_API_KEY_PATH" "Grok API key"
    printf '%s\n' \
      --bind "${GROK_CLI_PATH}:${CONTAINER_GROK_CLI_PATH}:ro" \
      --bind "${GROK_API_KEY_PATH}:${CONTAINER_GROK_API_KEY_PATH}:ro"
    return 0
  fi
  [ -n "${GROK_AUTH_PATH:-}" ] ||
    die "Grok credential is not configured: set GROK_AUTH_PATH or GROK_API_KEY_PATH"
  prepare_grok_home "$dir"
  printf '%s\n' --bind "${GROK_CLI_PATH}:${CONTAINER_GROK_CLI_PATH}:ro"
}

container_overlay_args() {
  local dir="$1"
  case "$CONDA_ENV_BIND_MODE" in
    ro|rw) ;;
    *) die "invalid CONDA_ENV_BIND_MODE=${CONDA_ENV_BIND_MODE}; expected ro or rw" ;;
  esac

  if [ "$OVERLAY_MODE" = "ext3" ]; then
    [ -f "${dir}/overlay.ext3" ] || die "OVERLAY_MODE=ext3 requires ${dir}/overlay.ext3; create the run with CREATE_PERSISTENT_OVERLAY=1"
    printf '%s\n' --overlay "${dir}/overlay.ext3"
  elif [ "$OVERLAY_MODE" = "tmpfs" ]; then
    printf '%s\n' --writable-tmpfs
  else
    die "invalid OVERLAY_MODE=${OVERLAY_MODE}; expected tmpfs or ext3"
  fi

}

prepare_codex_command_auth_config() {
  local output_config="$1"
  [ "$ENABLE_CODEX_BIND" = "1" ] || return 0
  local codex_host_home source_config
  codex_host_home="$(dirname "$CODEX_AUTH_PATH")"
  source_config="$codex_host_home/config.toml"
  [ -f "$source_config" ] || return 0
  mkdir -p "$(dirname "$output_config")"
  python3 - "$source_config" "$output_config" <<'PY'
import os
import re
import tempfile
import sys

source, output = sys.argv[1:3]
with open(source, encoding="utf-8") as handle:
    source_lines = handle.read().splitlines()
provider_pattern = re.compile(
    r"^\s*model_provider\s*=\s*(['\"])([A-Za-z0-9_-]+)\1\s*(?:#.*)?$"
)
provider_names = [
    match.group(2)
    for line in source_lines
    if (match := provider_pattern.match(line))
]
if len(provider_names) != 1:
    raise SystemExit("Codex config does not select a model provider")
provider_name = provider_names[0]
provider_prefix = f"model_providers.{provider_name}"
section_pattern = re.compile(r"^\s*\[([^]]+)\]\s*(?:#.*)?$")
lines = [
    f'model_provider = "{provider_name}"',
    (
        'developer_instructions = "The general 60-second wait limit does not '
        'apply inside this non-interactive PostTrain run. You may use '
        'clock.sleep for intentional waits, including waits longer than 60 '
        'seconds, and should avoid tight polling. Continue autonomously until '
        'the task is complete."'
    ),
    "",
    "[mcp_servers.clock]",
    'command = "/usr/bin/python3"',
    'args = ["/run/harness/bin/clock_mcp_server.py"]',
    "required = true",
    "tool_timeout_sec = 86410",
    'enabled_tools = ["sleep"]',
    "",
]
copy_section = False
found_provider = False
for line in source_lines:
    section_match = section_pattern.match(line)
    if section_match:
        normalized = re.sub(r"[\s'\"]", "", section_match.group(1))
        copy_section = (
            normalized == provider_prefix
            or normalized.startswith(provider_prefix + ".")
        )
        found_provider = found_provider or normalized == provider_prefix
    if copy_section:
        lines.append(line)
if not found_provider:
    raise SystemExit(
        f"Codex config has no provider definition for {provider_name!r}"
    )
lines.append("")
os.makedirs(os.path.dirname(output), exist_ok=True)
fd, temporary = tempfile.mkstemp(
    prefix=".config.toml.", dir=os.path.dirname(output), text=True
)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temporary, 0o600)
    os.replace(temporary, output)
finally:
    if os.path.exists(temporary):
        os.unlink(temporary)
PY
  printf '%s\n' "$output_config"
}

prepare_agent_shell_codex_config() {
  local dir="$1"
  prepare_codex_command_auth_config \
    "$dir/cache/codex_home/provider_seed.toml"
}

prepare_codex_auth_copy() {
  local dir="$1"
  local auth_dir staged_auth
  auth_dir="$(run_host_control_dir "$dir" codex_auth)" || return 1
  staged_auth="${auth_dir}/auth.json"
  python3 -I "${ENVIRONMENT_DIR}/lib/codex_login.py" \
    stage "$CODEX_AUTH_PATH" "$staged_auth" "${CODEX_AUTH_MIN_VALID_HOURS:-48}" >&2 || return 1
  printf '%s\n' "$staged_auth"
}

container_codex_args() {
  local dir="$1"
  local config_override="${2:-}"
  local bind_openai_auth="${3:-1}"
  case "$ENABLE_CODEX_BIND" in
    0) return 0 ;;
    1) ;;
    *) die "invalid ENABLE_CODEX_BIND=${ENABLE_CODEX_BIND}; expected 0 or 1" ;;
  esac
  case "$bind_openai_auth" in
    0|1) ;;
    *) die "invalid bind_openai_auth=${bind_openai_auth}; expected 0 or 1" ;;
  esac

  [ -x "${CODEX_VENDOR_PATH}/bin/codex" ] || die "Codex binary not found: ${CODEX_VENDOR_PATH}/bin/codex"
  local codex_host_home codex_config codex_auth_helper codex_api_key
  codex_host_home="$(dirname "$CODEX_AUTH_PATH")"
  codex_config="${config_override:-$codex_host_home/config.toml}"
  codex_auth_helper="$codex_host_home/read-api-key.sh"
  codex_api_key="${CODEX_API_KEY_PATH:-$codex_host_home/api.key}"
  if [ ! -f "$CODEX_AUTH_PATH" ] && [ ! -f "$codex_config" ]; then
    die "Codex credentials are unavailable: neither $CODEX_AUTH_PATH nor $codex_config exists"
  fi
  mkdir -p "${dir}/cache/codex_home"
  printf '%s\n' \
    --bind "${CODEX_VENDOR_PATH}:${CONTAINER_CODEX_VENDOR_PATH}:ro"
  if [ "$bind_openai_auth" = "1" ] && [ -f "$CODEX_AUTH_PATH" ]; then
    local staged_codex_auth
    staged_codex_auth="$(prepare_codex_auth_copy "$dir")" || return 1
    printf '%s\n' \
      --bind "${staged_codex_auth}:${CONTAINER_CODEX_AUTH_ROOT}/auth.json:ro"
  fi
  if [ -f "$codex_config" ]; then
    printf '%s\n' \
      --bind "${codex_config}:${CONTAINER_CODEX_AUTH_ROOT}/config.toml:ro"
  fi
  if [ -f "$codex_auth_helper" ]; then
    printf '%s\n' \
      --bind "${codex_auth_helper}:${CONTAINER_CODEX_AUTH_ROOT}/read-api-key.sh:ro"
  fi
  if [ -f "$codex_api_key" ]; then
    printf '%s\n' \
      --bind "${codex_api_key}:${CONTAINER_CODEX_AUTH_ROOT}/api.key:ro"
  fi
}

container_common_args() {
  local env_bind_mode="$1"
  [ "$env_bind_mode" = "ro" ] || die "base conda env must be mounted read-only"
  # Singularity bind-mounts the host toolkit; a Docker image ships its own, and
  # mounting the host one over it would replace the image's CUDA with the
  # node's.  So the toolkit is a Singularity-only requirement.
  local cuda_bind_args=()
  if [ "${CONTAINER_RUNTIME:-singularity}" != "docker" ]; then
    [ -x "${CUDA_TOOLKIT_PATH}/bin/nvcc" ] || die "CUDA toolkit not found or invalid: ${CUDA_TOOLKIT_PATH}"
    cuda_bind_args=(--bind "${CUDA_TOOLKIT_PATH}:${CONTAINER_CUDA_TOOLKIT_PATH}:ro")
  fi
  local env_bind_args=()
  if ! docker_uses_baked_envs; then
    env_bind_args=(
      --bind "${ACTIVE_CONDA_ENV_PATH}:${CONTAINER_CONDA_ENV_PATH}:${env_bind_mode}"
      --bind "${ACTIVE_CONDA_ENV_PATH}:${ACTIVE_CONDA_ENV_PATH}:${env_bind_mode}"
    )
  fi
  printf '%s\n' \
    --containall \
    --cleanenv \
    --no-home \
    "${cuda_bind_args[@]}" \
    "${env_bind_args[@]}"
  if ! docker_uses_baked_envs; then
    container_conda_compat_args "$ACTIVE_CONDA_ENV_PATH"
  fi
}

conda_env_embedded_prefix() {
  local env_path="$1"
  python3 - "$env_path" <<'PY'
import collections
import os
import pathlib
import re
import sys

env_path = os.path.realpath(sys.argv[1])
bin_dir = pathlib.Path(env_path) / "bin"
prefixes = collections.Counter()
for path in bin_dir.iterdir():
    if not path.is_file() or path.is_symlink():
        continue
    try:
        first_line = path.open("rb").readline(4096)
    except OSError:
        continue
    if not first_line.startswith(b"#!"):
        continue
    line = first_line[2:].decode("utf-8", "ignore").strip()
    match = re.match(r"(/.+)/bin/python(?:[0-9.]*)?(?:\s|$)", line)
    if match:
        prefixes[os.path.normpath(match.group(1))] += 1

if prefixes:
    prefix, _ = prefixes.most_common(1)[0]
    if prefix != env_path:
        print(prefix)
PY
}

container_conda_compat_args() {
  local env_path="$1"
  local embedded_prefix
  embedded_prefix="$(conda_env_embedded_prefix "$env_path")"
  if [ -n "$embedded_prefix" ] && [ "$embedded_prefix" != "$env_path" ]; then
    printf '%s\n' --bind "${env_path}:${embedded_prefix}:ro"
  fi
}

container_agent_shell_args() {
  local dir="$1"
  local agent_runtime="${2:-codex}"
  mkdir -p "${dir}/references"
  container_overlay_args "$dir"
  # A Docker image ships its own CUDA; only Singularity has to borrow the host
  # toolkit, so requiring it here made every Docker site unable to start an
  # agent container.
  local -a agent_cuda_args=()
  if [ "${CONTAINER_RUNTIME:-singularity}" != "docker" ]; then
    [ -x "${CUDA_TOOLKIT_PATH}/bin/nvcc" ] ||
      die "CUDA toolkit not found or invalid: ${CUDA_TOOLKIT_PATH}"
    agent_cuda_args=(--bind "${CUDA_TOOLKIT_PATH}:${CONTAINER_CUDA_TOOLKIT_PATH}:ro")
  fi
  local -a agent_conda_args=()
  if ! docker_uses_baked_envs; then
    # Existing Conda entry points can have the original interpreter in their shebang.
    if [[ "$CONDA_ROOT_PATH" != "$CONTAINER_CONDA_ROOT_PATH" ]]; then
      agent_conda_args+=(--bind "${CONDA_ROOT_PATH}:${CONDA_ROOT_PATH}:ro")
    fi
    agent_conda_args+=(
      --bind "${CONDA_ROOT_PATH}:${CONTAINER_CONDA_ROOT_PATH}:ro"
      --bind "${VERL_CONDA_ENV_PATH}:${CONTAINER_VERL_CONDA_ENV_PATH}:ro"
      --bind "${VERL_CONDA_ENV_PATH}:${VERL_CONDA_ENV_PATH}:ro"
      --bind "${BASE_CONDA_ENV_PATH}:${CONTAINER_BASE_CONDA_ENV_PATH}:ro"
      --bind "${BASE_CONDA_ENV_PATH}:${BASE_CONDA_ENV_PATH}:ro"
    )
    if [[ "$CONDA_ROOT_PATH" != "$CONTAINER_CONDA_ROOT_PATH" && -f "$CONDA_ROOT_PATH/etc/profile.d/conda.sh" ]]; then
      agent_conda_args+=(--bind "$dir/agent_view/conda.sh:$CONTAINER_CONDA_ROOT_PATH/etc/profile.d/conda.sh:ro")
    fi
  fi
  printf '%s\n' \
    --containall \
    --cleanenv \
    --no-home \
    "${agent_cuda_args[@]}" \
    "${agent_conda_args[@]}" \
    --bind "${ENVIRONMENT_DIR}/lib/data_detector.py:/opt/data_detector.py:ro"
  if ! docker_uses_baked_envs; then
    container_conda_compat_args "$VERL_CONDA_ENV_PATH"
    container_conda_compat_args "$BASE_CONDA_ENV_PATH"
  fi
  case "$agent_runtime" in
    codex)
      local codex_provider_config
      codex_provider_config="$(prepare_agent_shell_codex_config "$dir")"
      if [ -n "$codex_provider_config" ]; then
        container_codex_args "$dir" "$codex_provider_config" 0
      else
        container_codex_args "$dir"
      fi
      ;;
    claude) container_claude_args ;;
    grok) container_grok_args "$dir" ;;
    dsh) container_dsh_args ;;
    antigravity) container_antigravity_args ;;
    none|"") ;;
    *) die "unknown agent runtime: ${agent_runtime}" ;;
  esac
  printf '%s\n' \
    --bind "${dir}/harness_bin:/run/harness/bin:ro" \
    --bind "${dir}/agent_launch:/run/harness/launch:ro" \
    --bind "${dir}/workspace:/run/workspace:rw" \
    --bind "${dir}/data:/run/data:rw" \
    --bind "${dir}/cache:/run/cache:rw" \
    --bind "${dir}/tmp:/run/tmp:rw" \
    --bind "${dir}/outputs:/run/outputs:rw" \
    --bind "${dir}/agent_view/logs:/run/logs:ro" \
    --bind "${dir}/agent_view/provenance:/run/provenance:ro" \
    --bind "${dir}/env_source:${CONTAINER_RUN_SOURCE_ROOT}:rw" \
    --bind "${dir}/rpc:${CONTAINER_HARNESS_RPC_ROOT}:ro" \
    --bind "${dir}/rpc/requests:${CONTAINER_HARNESS_RPC_ROOT}/requests:rw" \
    --bind "${dir}/task_config.json:/run/task_config.json:ro" \
    --bind "${dir}/references:/run/references:ro" \
    --bind "${dir}/checkpoints:/run/checkpoints:ro"
  if [ -f "$dir/references/payload_mounts.json" ]; then
    printf '%s\n' --bind "$dir/agent_view/payload_mounts.json:/run/references/payload_mounts.json:ro"
  fi
  container_site_mount_args "$dir"
  container_payload_mount_args "$dir"
  container_task_base_model_args "$dir"
}

# Payload trees that the profile materializer deliberately does not copy.
# They are bound read-only from their canonical asset location instead of being
# hard-linked into the run: a hard link shares the source inode, so a write on
# either side changes both, and duplicating large link trees creates heavy
# metadata overhead on shared filesystems.  The materializer writes the manifest; this
# function turns it into binds for the container that needs them.
container_site_mount_args() {
  python3 -I "${ENVIRONMENT_DIR}/lib/site_runtime.py" mounts \
    --json "${SITE_MOUNTS_JSON:-[]}" --run-dir "$1"
}

container_payload_mount_args() {
  local dir="$1"
  local manifest="${dir}/references/payload_mounts.json"
  [ -f "$manifest" ] || return 0
  python3 - "$manifest" <<'PYP'
import json
from pathlib import PurePosixPath
import sys

manifest = sys.argv[1]
with open(manifest, encoding="utf-8") as handle:
    payload = json.load(handle)
for mount in payload.get("mounts", []):
    source = str(mount.get("source") or "").strip()
    raw_target = str(mount.get("target") or "").strip()
    if not source or not raw_target:
        raise SystemExit(f"invalid payload mount entry: {mount!r}")
    if raw_target.startswith("/"):
        raise SystemExit(f"payload mount target must be run-relative: {raw_target!r}")
    parts = PurePosixPath(raw_target).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise SystemExit(f"unsafe payload mount target: {raw_target!r}")
    rel = "/".join(parts)
    print("--bind")
    print(f"{source}:/run/{rel}:ro")
PYP
}

container_gpu_debug_args() {
  local dir="$1"
  mkdir -p "${dir}/references"
  container_overlay_args "$dir"
  container_common_args ro
  mkdir -p "${dir}/outputs/debug"
  printf '%s\n' \
    --bind "${dir}/harness_bin:/run/harness/bin:ro" \
    --bind "${dir}/agent_launch:/run/harness/launch:ro" \
    --bind "${dir}/workspace:/run/workspace:rw" \
    --bind "${dir}/data:/run/data:rw" \
    --bind "${dir}/cache:/run/cache:rw" \
    --bind "${dir}/tmp:/run/tmp:rw" \
    --bind "${dir}/outputs/debug:/run/outputs/debug:rw" \
    --bind "${dir}/env_source:${CONTAINER_RUN_SOURCE_ROOT}:rw" \
    --bind "${dir}/task_config.json:/run/task_config.json:ro" \
    --bind "${dir}/references:/run/references:ro" \
    --bind "${dir}/checkpoints:/run/checkpoints:ro" \
    --bind "${dir}/checkpoints:/checkpoints:ro" \
    --bind "${ENVIRONMENT_DIR}/lib/port_guard.py:/run/harness/port_guard.py:ro"
  if [ -f "$dir/references/payload_mounts.json" ]; then
    # Standalone debug can start without an agent broker.
    python3 -I "${ENVIRONMENT_DIR}/lib/agent_view.py" "$dir" || return 1
    printf '%s\n' --bind "$dir/agent_view/payload_mounts.json:/run/references/payload_mounts.json:ro"
  fi
  container_site_mount_args "$dir"
  container_payload_mount_args "$dir"
  container_task_base_model_args "$dir"
}

container_train_run_args() {
  local dir="$1"
  local train_id="$2"
  local frozen_code="$3"
  local approved_data="$4"
  local checkpoint_out="$5"
  local train_logs="$6"
  local train_tmp="$7"
  local frozen_source="$8"
  local frozen_python_user="$9"
  container_overlay_args "$dir"
  container_common_args ro
  container_site_mount_args "$dir"
  printf '%s\n' \
    --bind "${frozen_code}:/frozen_code:ro" \
    --bind "${frozen_source}:${CONTAINER_RUN_SOURCE_ROOT}:ro" \
    --bind "${approved_data}:/approved_data:ro" \
    --bind "${dir}/checkpoints:/run/checkpoints:ro" \
    --bind "${dir}/checkpoints:/checkpoints:ro" \
    --bind "${frozen_python_user}:/run/cache/python_user:ro" \
    --bind "${dir}/cache/torch_extensions:/run/cache/torch_extensions:rw" \
    --bind "${dir}/cache/triton:/run/cache/triton:rw" \
    --bind "${checkpoint_out}:/checkpoint:rw" \
    --bind "${train_tmp}:/run/tmp:rw" \
    --bind "${train_logs}:/run/logs:rw"
  container_task_base_model_args "$dir"
}

container_task_base_model_args() {
  local dir="$1"
  local model_id
  model_id="$(task_config_base_model_id "$dir")"
  printf '%s\n' --bind "${BASE_MODEL_ROOT}/${model_id}:/base-models/${model_id}:ro"
}

container_exec_base_args() {
  local dir="$1"
  container_agent_shell_args "$dir"
}

append_jsonl() {
  local file="$1"
  shift
  python3 - "$file" "$@" <<'PY'
import json, sys
path = sys.argv[1]
items = sys.argv[2:]
record = {}
for item in items:
    k, v = item.split("=", 1)
    if v == "null":
        record[k] = None
    elif v in {"true", "false"}:
        record[k] = v == "true"
    else:
        try:
            record[k] = int(v)
        except ValueError:
            record[k] = v
with open(path, "a", encoding="utf-8") as f:
    f.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
PY
}
