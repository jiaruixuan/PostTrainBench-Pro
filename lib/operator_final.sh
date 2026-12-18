#!/usr/bin/env bash
# Host-only final scoring. No workspace, cache, env_source or RPC mounts.
container_operator_final_args() {
  local dir="$1" area="$2"
  container_common_args ro || return $?
  printf '%s\n' --writable-tmpfs \
    --bind "$area/scripts:/operator/scripts:ro" \
    --bind "$area/checkpoint:/operator/checkpoint:ro" \
    --bind "$area/output:/operator/output:rw" \
    --bind "$area/scripts/task_config.json:/run/task_config.json:ro"
  local mounts_file="$area/scripts/mounts.json"
  if [ -f "$mounts_file" ]; then
    python3 -I - "$mounts_file" <<'PY'
import json
import sys

mounts = json.loads(open(sys.argv[1], encoding="utf-8").read())
if not isinstance(mounts, list):
    raise SystemExit("operator mounts.json must be a list")
for item in mounts:
    if item.get("mode", "ro") != "ro":
        raise SystemExit("operator extra mounts must be read-only")
    print("--bind")
    print(f"{item['source']}:{item['target']}:ro")
PY
  else
    printf '%s\n' --bind "$dir/references/math/data:/run/references/math/data:ro"
  fi
}

# Run the scheduler client in the same gated process-group controller as agent
# steps, with an operator receipt instead of an agent quota lease.
launch_operator_gpu_step() {
  local -n operator_step="$1"
  local isolated="$2" area="$3" job_id="$4" gpus="$5" cpus="$6" memory="$7" timeout_seconds="$8" dir="$9"
  local options_text
  local -a command=("${operator_step[@]}") options=()
  if [ -n "$PHYSICAL_GPU_NODE" ]; then
    if [ "$isolated" = 1 ]; then
      write_isolated_physical_gpu_script "$area/physical.sh" "$PHYSICAL_CUDA_VISIBLE_DEVICES" "${command[@]}"
    else
      write_physical_gpu_script "$area/physical.sh" "$PHYSICAL_CUDA_VISIBLE_DEVICES" "${command[@]}"
    fi
    write_physical_gpu_launcher "$area/launcher.sh" "$area/physical.session" "$area/physical.sh"
    require_host_control_file "$area/physical.sh" && require_host_control_file "$area/launcher.sh" || return 70
    GPU_REMOTE_SESSION_FILE="$area/physical.session"
    command=(bash "$area/launcher.sh")
    options_text="$(scheduler_node_options "$job_id" "$GPU_TYPE" "$(scheduler_allocation_gpus "$gpus")" "$GPU_STEP_NAME" "$cpus" "$memory")" || return $?
  else
    options_text="$(scheduler_options "$job_id" "$GPU_STEP_NAME" "$GPU_TYPE" "$gpus" "$cpus" "$memory")" || return $?
  fi
  [ -z "$options_text" ] || mapfile -t options <<<"$options_text"
  scheduler_load_adapter || return $?
  if backend_needs_srun; then command=(srun "${options[@]}" "${command[@]}"); fi
  python3 -I "$ENVIRONMENT_DIR/lib/allocated_step.py" --operator-area "$area" \
    --scheduler-step-name "$GPU_STEP_NAME" --scheduler-backend "$(scheduler_backend)" \
    --timeout-seconds "$timeout_seconds" --run-dir "$dir" --op operator-final --gpus "$gpus" \
    --metadata "$area/process.env" -- "${command[@]}" &
  GPU_SRUN_PID=$!
}

operator_final_cancel_scheduler() {
  local dir="$1" area="$2" step_name="$3"
  [ "$(scheduler_backend)" = slurm ] || return 0
  python3 -I "$ENVIRONMENT_DIR/lib/operator_final.py" cancel-scheduler \
    --run-dir "$dir" --step-name "$step_name" >"$area/cancel.json" 2>"$area/cancel.error"
}

cmd_operator_final_stop() {
  local run_id="$1"
  shift
  require_run_id "$run_id"
  require_run "$run_id"
  [ "$#" = 2 ] && [ "$1" = --area ] || die "operator-final-stop RUN --area HOST_EVALUATION_DIR"
  python3 -I "$ENVIRONMENT_DIR/lib/operator_final.py" stop --run-dir "$(run_dir "$run_id")" --area "$2"
}

cmd_operator_final() (
  local run_id="$1"
  shift
  require_run_id "$run_id"
  require_run "$run_id"
  local dir submission="" gpus=1 base_port=18123 timeout_seconds=86400 area
  dir="$(run_dir "$run_id")"
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --submission) submission="${2:-}"; shift 2 ;;
      --gpus) gpus="${2:-}"; shift 2 ;;
      --base-port) base_port="${2:-}"; shift 2 ;;
      --timeout-seconds) timeout_seconds="${2:-}"; shift 2 ;;
      *) die "unknown operator-final argument: $1" ;;
    esac
  done
  [ -n "$submission" ] || die "operator-final requires --submission <accepted manifest>"
  [[ "$gpus" =~ ^[1-9][0-9]*$ ]] || die "--gpus must be positive"
  [[ "$timeout_seconds" =~ ^[1-9][0-9]*$ ]] || die "--timeout-seconds must be positive"
  load_run_config "$dir"
  load_physical_gpu_override "$dir"
  select_physical_gpu_subset "$gpus"
  scheduler_check_gpus "$gpus"
  select_runtime_env "$RUNTIME_ENV_DEFAULT"
  require_image
  load_singularity
  local GPU_STEP_ATTACH=0
  acquire_gpu_operation_lock "$dir" "$run_id"
  area="$(python3 -I "$ENVIRONMENT_DIR/lib/operator_final.py" prepare --run-dir "$dir" \
    --submission "$submission" --gpus "$gpus" --base-port "$base_port")" || die "operator final preparation failed"
  GPU_STEP_ID="operator_${run_id}_$$"
  GPU_STEP_RECORD_DIR="$dir"
  GPU_OPERATION_KIND=operator-final
  begin_gpu_step_record "$dir" "$GPU_STEP_ID" operator-final "$gpus" "$area/launch.log" ""
  arm_gpu_operation_cleanup "$run_id" "" "$dir"
  GPU_STEP_NAME="pt_operator_${area##*/}"
  local final_recorded=0
  local scheduler_cancel_attempted=0 scheduler_cancel_code=0
  operator_cancel_once() {
    if [ "$scheduler_cancel_attempted" = 0 ]; then
      scheduler_cancel_attempted=1
      operator_final_cancel_scheduler "$dir" "$area" "$GPU_STEP_NAME" || scheduler_cancel_code=$?
    fi
    return "$scheduler_cancel_code"
  }
  operator_final_exit() {
    local exit_code="$1"
    trap - EXIT
    operator_cancel_once || true
    cleanup_gpu_operation exit
    if [ "$final_recorded" = 0 ]; then
      python3 -I "$ENVIRONMENT_DIR/lib/operator_final.py" finish --run-dir "$dir" --area "$area" --exit-code "$exit_code" || true
    fi
  }
  trap 'operator_final_exit $?' EXIT
  operator_final_signal() {
    local signal_code="$1" attempt
    trap '' TERM INT HUP
    operator_cancel_once || true
    cleanup_physical_gpu_session signal
    if [ -n "${GPU_SRUN_PID:-}" ]; then
      kill -TERM "$GPU_SRUN_PID" 2>/dev/null || true
      for attempt in $(seq 1 60); do
        kill -0 "$GPU_SRUN_PID" 2>/dev/null || break
        sleep 1
      done
      kill -KILL "$GPU_SRUN_PID" 2>/dev/null || true
      wait "$GPU_SRUN_PID" 2>/dev/null || true
    fi
    gpu_step_state finish --run-dir "$dir" --step-id "$GPU_STEP_ID" --exit-code "$signal_code" >/dev/null 2>&1 || true
    GPU_STEP_ID=""
    cleanup_gpu_operation exit
    python3 -I "$ENVIRONMENT_DIR/lib/operator_final.py" finish --run-dir "$dir" --area "$area" --exit-code "$signal_code" || true
    final_recorded=1
    exit "$signal_code"
  }
  trap 'operator_final_signal 143' TERM
  trap 'operator_final_signal 129' HUP
  trap 'operator_final_signal 130' INT
  local allocation_job_id network_text launch probe="" bind_text
  allocation_job_id="$(scheduler_allocation_job_id)"
  GPU_STEP_JOB_ID="$allocation_job_id"
  network_text="$(python3 "$ENVIRONMENT_DIR/lib/net_isolation.py" args \
    --runtime "$CONTAINER_RUNTIME" --isolation "$CONTAINER_NETWORK_ISOLATION")" || die "invalid final network isolation"
  if [ "$CONTAINER_NETWORK_ISOLATION" = isolated ]; then
    probe="$(python3 "$ENVIRONMENT_DIR/lib/net_isolation.py" probe-shell --interpreter "$CONTAINER_TRUSTED_PYTHON")" || exit 2
  fi
  launch="$(python3 -I "$ENVIRONMENT_DIR/lib/operator_final.py" command --run-dir "$dir")" || exit 2
  [ -z "$probe" ] || launch="$probe || exit 9
$launch"
  bind_text="$(container_operator_final_args "$dir" "$area")" || exit 2
  local -a binds=() bare=() gpu=() step=()
  mapfile -t binds <<<"$bind_text"
  if [ "${CONTAINER_RUNTIME:-singularity}" = "docker" ]; then
    if [ -n "${PHYSICAL_CUDA_VISIBLE_DEVICES:-}" ]; then
      export CONTAINER_GPU_DEVICES="$PHYSICAL_CUDA_VISIBLE_DEVICES"
    elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
      export CONTAINER_GPU_DEVICES="$CUDA_VISIBLE_DEVICES"
    else
      local idx dev_list=""
      for ((idx = 0; idx < gpus; idx++)); do
        dev_list="${dev_list:+${dev_list},}${idx}"
      done
      export CONTAINER_GPU_DEVICES="$dev_list"
    fi
  fi
  gpu_container_args bare 0 "$network_text" -- "${binds[@]}" || exit 2
  gpu_container_args gpu 1 "$network_text" -- "${binds[@]}" || exit 2
  local isolated=0
  [ "$RUN_PHYSICAL_GPU_ISOLATION_REQUIRED" != 1 ] || isolated=1
  gpu_step_argv step 0 "$isolated" 0 operator-final "$gpus" "" "$dir" "$launch" bare gpu
  local phase1_start
  phase1_start="$(date +%s)"
  launch_operator_gpu_step step "$isolated" "$area" "$allocation_job_id" "$gpus" \
    "$((gpus * DEFAULT_CPUS_PER_GPU))" "$((gpus * DEFAULT_MEM_PER_GPU_MB))" "$timeout_seconds" "$dir" \
    >"$area/launch.log" 2>&1 || die "operator final GPU step launch rejected"
  local code=0
  wait "$GPU_SRUN_PID" || code=$?
  GPU_SRUN_PID=""
  operator_cancel_once || code=2
  cleanup_physical_gpu_session exit
  if [ "$code" = 0 ] && [ -f "$area/scripts/request.json" ]; then
    local op_track
    op_track="$(python3 -I - "$area/scripts/request.json" <<'PYTRACK'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("track", ""))
PYTRACK
)"
    if [ "$op_track" = "tooluse" ] || [ "$op_track" = "joint" ]; then
      local now_ts elapsed_ts tau_timeout
      now_ts="$(date +%s)"
      elapsed_ts=$((now_ts - phase1_start))
      tau_timeout=$((timeout_seconds - elapsed_ts))
      if [ "$tau_timeout" -le 0 ]; then
        code=124
      else
        python3 -I "$ENVIRONMENT_DIR/lib/allocated_step.py" \
          --operator-area "$area" \
          --scheduler-step-name "pt_operator_tau_${area##*/}" \
          --scheduler-backend "$(scheduler_backend)" \
          --timeout-seconds "$tau_timeout" \
          --run-dir "$dir" \
          --op operator-final \
          --gpus 1 \
          --metadata "$area/tau_process.env" -- \
          python3 -I "$ENVIRONMENT_DIR/lib/tau_eval_runner.py" \
            --run-dir "$dir" \
            --model "$area/checkpoint" \
            --output-dir "$area/output/tau" \
            --label "operator_${area##*/}" \
            --operator-final >>"$area/launch.log" 2>&1 &
        GPU_SRUN_PID=$!
        wait "$GPU_SRUN_PID" || code=$?
        GPU_SRUN_PID=""
      fi
    fi
  fi
  python3 -I "$ENVIRONMENT_DIR/lib/operator_final.py" finish --run-dir "$dir" \
    --area "$area" --exit-code "$code" || code=2
  final_recorded=1
  gpu_step_state finish --run-dir "$dir" --step-id "$GPU_STEP_ID" --exit-code "$code" >/dev/null
  GPU_STEP_ID=""
  info "Operator final result: $area/result.json"
  exit "$code"
)
