#!/usr/bin/env bash
# One GPU step, assembled and launched the same way from every command.
#
# A step is a stack of wrappers around the container:
#
#   run_allocated_step          the GPU lease, so queue time is not billed
#   run_isolated_gpu_container  exactly the one card this run owns
#   container + `bash -lc`      the work
#
# `accounted` and `isolated` are independent decisions: a run can be billed
# without being isolated (the backend handed it its own allocation) and isolated
# without being billed (an operator gpu-debug).  Spelled as four branches at
# each call site, the same argv was written out six times; spelled as two flags
# here, it is written once and the call sites differ only in what they pass.
#
# The caller supplies `die`, `ENVIRONMENT_DIR`, `IMAGE_PATH`, `PHYSICAL_GPU_NODE`,
# `PHYSICAL_CUDA_VISIBLE_DEVICES`, `GPU_STEP_NAME`, `GPU_TYPE`, `ALLOCATION_GPUS`
# and the launch helpers (`container_prefix`, `scheduler_run`,
# `write_physical_gpu_script`, `write_isolated_physical_gpu_script`,
# `launch_physical_gpu_script`).

# gpu_container_args <out-array> <use-nv 0|1> <network-text> -- <bind args...>
#
# The two container argvs a step needs: bare, and with the GPU devices attached.
# `CONTAINER_GPU_DEVICES` is what the runtime is told to attach, so it is set
# here instead of being exported as a side effect of the launch path.
gpu_container_args() {
  local -n _out="$1"
  shift
  local use_nv="$1" network="$2"
  shift 2
  if [ "${1:-}" = "--" ]; then
    shift
  fi
  local text
  if ! text="$(
    CONTAINER_GPU_DEVICES="${PHYSICAL_CUDA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" \
      container_prefix "$IMAGE_PATH" "$use_nv" "$network" -- "$@"
  )"; then
    return 2
  fi
  _out=()
  [ -z "$text" ] || mapfile -t _out <<<"$text"
}

# gpu_step_argv <out> <accounted> <isolated> <identity> <op> <gpus> <metadata>
#               <run-dir> <command> <bare-container-args> <gpu-container-args>
#
# <command> stays one argument: `bash -lc` is handed the whole script, newlines
# and all, and nothing here quotes or re-splits it.
#
# <bare-container-args> is used when the isolation wrapper binds the device
# itself, so the container must not also be handed every GPU.
#
# <identity> adds `--require-slurm-identity` when the backend can prove which
# step this is (scheduler_requires_slurm_identity).
gpu_step_argv() {
  local -n _out="$1"
  local accounted="$2" isolated="$3" identity="$4" op="$5" gpus="$6"
  local metadata="$7" run_dir="$8" command="$9"
  local bare_name="${10}" gpu_name="${11}"
  local -n _bare="$bare_name"
  local -n _gpu="$gpu_name"
  local -a argv=()
  if [ "$isolated" = "1" ]; then
    argv=(bash "${ENVIRONMENT_DIR}/lib/run_isolated_gpu_container.sh" \
      --device "$PHYSICAL_CUDA_VISIBLE_DEVICES" -- "${_bare[@]}" bash -lc "$command")
  else
    argv=("${_gpu[@]}" bash -lc "$command")
  fi
  if [ "$accounted" = "1" ]; then
    local -a identity_args=()
    [ "$identity" != "1" ] || identity_args=(--require-slurm-identity)
    argv=(bash "${ENVIRONMENT_DIR}/lib/run_allocated_step.sh" \
      --quota-tool "${ENVIRONMENT_DIR}/lib/gpu_quota.py" \
      --run-dir "$run_dir" \
      --op "$op" \
      --gpus "$gpus" \
      --metadata "$metadata" \
      "${identity_args[@]}" \
      -- "${argv[@]}")
  fi
  if [ "${SITE_GPU_PHYSICAL_LOCK:-}" = 0 ] && [ "${SITE_BACKEND:-}" = slurm ]; then
    argv=(bash "${ENVIRONMENT_DIR}/lib/require_scheduler_gpus.sh" "$gpus" -- "${argv[@]}")
  fi
  _out=("${argv[@]}")
}

# launch_gpu_step <step-argv> <isolated> <node-script> <session-file> <launcher>
#                 <allocation-job-id> <gpus> <cpus> <mem-mb>
#
# A run bound to a physical card goes through a node-side script: the card's
# lock belongs on the node that owns it, and the script records the srun session
# id before the step starts.  A run that owns its own allocation -- or has no
# scheduler at all -- hands the same argv straight to the seam.
#
# The caller waits: this starts the step in the background and leaves its pid in
# GPU_SRUN_PID, so cleanup can still terminate it.
launch_gpu_step() {
  local -n _argv="$1"
  local isolated="$2" node_script="$3" session_file="$4" launcher="$5"
  local job_id="$6" gpus="$7" cpus="$8" mem_mb="$9"
  if [ -n "$PHYSICAL_GPU_NODE" ]; then
    if [ "$isolated" = "1" ]; then
      write_isolated_physical_gpu_script "$node_script" \
        "$PHYSICAL_CUDA_VISIBLE_DEVICES" "${_argv[@]}"
    else
      write_physical_gpu_script "$node_script" \
        "$PHYSICAL_CUDA_VISIBLE_DEVICES" "${_argv[@]}"
    fi
    launch_physical_gpu_script "$PHYSICAL_GPU_NODE" "$node_script" \
      "$session_file" "$launcher" "$job_id" "$gpus" "$cpus" "$mem_mb"
    return $?
  fi
  scheduler_run "$job_id" "$GPU_STEP_NAME" "$GPU_TYPE" "$gpus" "$cpus" "$mem_mb" \
    -- "${_argv[@]}" &
  GPU_SRUN_PID=$!
}

# The node half of a physical-GPU step.
#
# The script is written into the run directory rather than kept in the harness:
# the run then records exactly what ran on the node, and the argv does not have
# to survive a second round of quoting.  What it must contain is small, and it is
# composed here so the two kinds of step differ only in the lock.

# gpu_script_prologue
#
# Singularity may only be on PATH after the module system has been loaded, and
# a compute node starts without it.
gpu_script_prologue() {
  cat <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if ! command -v singularity >/dev/null 2>&1; then
  if [ -r /etc/profile.d/modules.sh ]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh
  fi
  if command -v module >/dev/null 2>&1; then
    module load singularity/4.2.1 >/dev/null 2>&1 || module load singularity >/dev/null 2>&1 || true
  fi
fi
EOF
}

# gpu_script_device_env <device> <with-nvidia 0|1>
#
# Every runtime reads its device list from its own variable, and a Docker run
# started from this script reads none of them, so all three are set to the same
# card.  `--nv` needs the NVIDIA_* pair as well; the isolation wrapper binds the
# device itself and unsets them.
gpu_script_device_env() {
  local device="$1"
  local with_nvidia="${2:-0}"
  local prefix
  for prefix in \
    CUDA_VISIBLE_DEVICES \
    SINGULARITYENV_CUDA_VISIBLE_DEVICES \
    APPTAINERENV_CUDA_VISIBLE_DEVICES; do
    printf 'export %s=%s\n' "$prefix" "${device@Q}"
  done
  [ "$with_nvidia" = "1" ] || return 0
  for prefix in \
    NVIDIA_VISIBLE_DEVICES \
    SINGULARITYENV_NVIDIA_VISIBLE_DEVICES \
    APPTAINERENV_NVIDIA_VISIBLE_DEVICES; do
    printf 'export %s=%s\n' "$prefix" "${device@Q}"
  done
}

# write_physical_gpu_script <out> <device> <command...>
#
# The run owns the whole card, so the runtime is handed the device and `--nv`
# attaches it.
write_physical_gpu_script() {
  local out="$1"
  local cvd="$2"
  shift 2
  local command_q
  printf -v command_q '%q ' "$@"
  {
    gpu_script_prologue
    gpu_script_device_env "$cvd" 1
    printf 'export POSTTRAIN_PHYSICAL_GPU_DEVICES=%s\n' "${cvd@Q}"
    printf '%s\n' "$command_q"
  } >"$out"
  chmod 0700 "$out"
}

# write_isolated_physical_gpu_script <out> <device> <command...>
#
# Also takes the card's lock on the node that owns it.  Locking there -- not on
# the login node alone -- is what keeps two runs that both see the card idle from
# entering the container together.
write_isolated_physical_gpu_script() {
  local out="$1"
  local cvd="$2"
  shift 2
  local command_q
  printf -v command_q '%q ' "$@"
  {
    gpu_script_prologue
    cat <<EOF
command -v flock >/dev/null 2>&1 || {
  printf 'physical GPU isolation requires flock on the compute node\n' >&2
  exit 69
}
physical_gpu_node_lock_dir=${PHYSICAL_GPU_NODE_LOCK_DIR@Q}
case "\$physical_gpu_node_lock_dir" in
  /*) ;;
  *)
    printf 'PHYSICAL_GPU_NODE_LOCK_DIR must be absolute\n' >&2
    exit 69
    ;;
esac
umask 077
mkdir -p "\$physical_gpu_node_lock_dir"
physical_gpu_node_lock="\$physical_gpu_node_lock_dir/physical-gpu-$(physical_gpu_lock_index "$cvd").flock"
exec {physical_gpu_node_lock_fd}>"\$physical_gpu_node_lock"
if ! flock -n "\$physical_gpu_node_lock_fd"; then
  printf 'physical GPU %s is busy on this compute node; waiting (no fallback)\n' ${cvd@Q} >&2
  flock "\$physical_gpu_node_lock_fd"
fi
EOF
    # Only this one device exists inside the container, so CUDA numbers it zero.
    gpu_script_device_env 0 0
    printf 'export PHYSICAL_GPU_DEVICE_ROOT=%s\n' "${PHYSICAL_GPU_DEVICE_ROOT@Q}"
    printf 'export POSTTRAIN_PHYSICAL_GPU_DEVICES=%s\n' "${cvd@Q}"
    printf '%s\n' "$command_q"
  } >"$out"
  chmod 0700 "$out"
}

# write_physical_gpu_launcher <out> <session-file> <node-script>
#
# srun's own session id is what `cleanup_physical_gpu_session` uses to find the
# step again when the client that started it is gone, so the launcher records it
# before it becomes the step.
write_physical_gpu_launcher() {
  local out="$1"
  local session_file="$2"
  local physical_script="$3"
  cat >"$out" <<EOF
#!/usr/bin/env bash
set -euo pipefail
session_file=${session_file@Q}
physical_script=${physical_script@Q}
session_id="\$(ps -o sid= -p "\$\$" | tr -d '[:space:]')"
case "\$session_id" in
  ''|*[!0-9]*) exit 70 ;;
esac
umask 077
printf '%s\n' "\$session_id" >"\${session_file}.tmp.\$\$"
mv -f "\${session_file}.tmp.\$\$" "\$session_file"
bash "\$physical_script"
EOF
  chmod 0700 "$out"
}

# launch_physical_gpu_script <node> <node-script> <session-file> <launcher>
#                           <allocation-job-id> <gpus> <cpus> <mem-mb>
launch_physical_gpu_script() {
  local node="$1"
  local physical_script="$2"
  local session_file="$3"
  local launcher="$4"
  local job_id="$5"
  local gpus="$6"
  local cpus="$7"
  local mem_mb="$8"
  rm -f "$session_file"
  write_physical_gpu_launcher "$launcher" "$session_file" "$physical_script"
  if ! require_host_control_file "$physical_script" || ! require_host_control_file "$launcher"; then
    printf 'refusing an unsafe GPU host control script\n' >&2
    return 70
  fi
  GPU_REMOTE_SESSION_FILE="$session_file"
  scheduler_node_script "$job_id" "$GPU_TYPE" "$(scheduler_allocation_gpus "$gpus")" \
    "$GPU_STEP_NAME" "$cpus" "$mem_mb" -- bash "$launcher" &
  GPU_SRUN_PID=$!
}
