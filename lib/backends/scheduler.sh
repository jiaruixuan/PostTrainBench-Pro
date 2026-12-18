#!/usr/bin/env bash
# Scheduler seam: the one place that knows how a step is submitted.
#
# A backend is a file in `lib/backends/adapters/<name>.sh` implementing the hooks
# below; nothing else in the tree names a backend.  Two adapters ship here --
# `slurm` (each operation creates its own allocation and may queue) and `local`
# (a bare-metal box with no scheduler) -- and a site that runs inside an
# allocation somebody else started adds its own adapter, which is why the seam
# asks the adapter rather than testing the backend's name.
#
#   backend_target_args <job_id>     flags that say where the step runs
#   backend_overlap_args             flags that let it share a running allocation
#   backend_needs_srun               return 0 when there is an srun to hand it to
#   backend_requires_identity        0 when the scheduler cannot vouch for the step
#   backend_node_name                the node a run records
#   backend_job_id                   the allocation a step runs inside, or empty
#   backend_find_job_id              optional: the same, best effort
#   backend_allocation_gpus <n>      how many GPUs to ask the scheduler for
#   backend_check_gpus <n>           optional: refuse a step this site cannot fit
#   backend_run_summary              optional: `key: value` lines for `status`
#   backend_apply_run_config <dir>   optional: apply facts a run recorded
#   backend_extend_run_config <out>  optional: add fields to a new record

scheduler_backend() {
  printf '%s' "${SITE_BACKEND:-slurm}"
}

# Where the adapters live.  Resolved from this file rather than from a variable a
# caller has to set, so the seam works in a test that sources it alone.
scheduler_adapter_dir() {
  if [ -z "${SCHEDULER_ADAPTER_DIR:-}" ]; then
    SCHEDULER_ADAPTER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/adapters"
  fi
  printf '%s' "$SCHEDULER_ADAPTER_DIR"
}

scheduler_adapter_path() {
  printf '%s/%s.sh' "$(scheduler_adapter_dir)" "$(scheduler_backend)"
}

scheduler_backend_known() {
  [ -f "$(scheduler_adapter_path)" ]
}

scheduler_load_adapter() {
  local path
  path="$(scheduler_adapter_path)"
  if [ ! -f "$path" ]; then
    printf 'unknown resource backend: %s\n' "$(scheduler_backend)" >&2
    return 2
  fi
  # Optional hooks belong to the selected adapter, not a previously sourced one.
  unset -f backend_find_job_id backend_check_gpus backend_run_summary \
    backend_apply_run_config backend_extend_run_config
  # shellcheck disable=SC1090
  source "$path"
}

# The options a full step needs.  Prints one argv element per line, in the order
# the caller should pass them to srun.
# scheduler_options <job_id> <step_name> <gpu_type> <gpus> <cpus> <mem_mb>
scheduler_options() {
  local job_id="${1:-}" step_name="${2:-}" gpu_type="${3:-}" gpus="${4:-}"
  local cpus="${5:-}" mem_mb="${6:-}"
  scheduler_load_adapter || return 2
  backend_target_args "$job_id" || return 2
  backend_needs_srun || return 0
  printf '%s\n' "--job-name=${step_name}" --exclusive
  scheduler_resource_args "$gpu_type" "$gpus" "$cpus" "$mem_mb"
}

# One node, one task, the GPUs and the memory this step was granted.
# scheduler_resource_args <gpu_type> <gpus> <cpus> <mem_mb>
scheduler_resource_args() {
  local gpu_type="${1:-}" gpus="${2:-}" cpus="${3:-}" mem_mb="${4:-}"
  scheduler_check_gpus "$gpus" || return 2
  printf '%s\n' \
    "--gres=gpu:${gpu_type}:${gpus}" \
    -N1 -n1 \
    "--cpus-per-task=${cpus}" \
    "--mem=${mem_mb}M"
}

# scheduler_run <job_id> <step_name> <gpu_type> <gpus> <cpus> <mem_mb> -- <cmd...>
scheduler_run() {
  local job_id="${1:-}" step_name="${2:-}" gpu_type="${3:-}" gpus="${4:-}"
  local cpus="${5:-}" mem_mb="${6:-}"
  shift 6
  if [ "${1:-}" = "--" ]; then
    shift
  fi
  local -a options=()
  local options_text
  if ! options_text="$(scheduler_options "$job_id" "$step_name" "$gpu_type" "$gpus" "$cpus" "$mem_mb")"; then
    return 2
  fi
  if [ -n "$options_text" ]; then
    mapfile -t options <<<"$options_text"
  fi
  scheduler_load_adapter || return 2
  if backend_needs_srun; then
    srun "${options[@]}" "$@"
  else
    "$@"
  fi
}

# Background services need their published PID to be the scheduler client (or
# the local command), so termination reaches it instead of an intermediate shell.
# Call only in a dedicated child: this deliberately replaces the calling process.
scheduler_exec() {
  local job_id="$1" step_name="$2" gpu_type="$3" gpus="$4" cpus="$5" mem_mb="$6"
  shift 6
  [ "${1:-}" != -- ] || shift
  local options_text
  local -a options=()
  options_text="$(scheduler_options "$job_id" "$step_name" "$gpu_type" "$gpus" "$cpus" "$mem_mb")" || return $?
  [ -z "$options_text" ] || mapfile -t options <<<"$options_text"
  scheduler_load_adapter || return $?
  if backend_needs_srun; then
    exec srun "${options[@]}" "$@"
  else
    exec "$@"
  fi
}

# The GPU inspection probes run on the node that owns the device: they share the
# scheduler but not the full step flags (no step name, one cpu, overlap where the
# backend has an allocation to share).  The timeout wraps `srun` itself.
# scheduler_probe <timeout> <job_id> <gpu_type> <gpus> <mem_mb> -- <cmd...>
scheduler_probe_options() {
  local job_id="${1:-}" gpu_type="${2:-}" gpus="${3:-}" mem_mb="${4:-}"
  scheduler_load_adapter || return 2
  backend_overlap_args || return 2
  backend_target_args "$job_id" || return 2
  backend_needs_srun || return 0
  scheduler_resource_args "$gpu_type" "$gpus" 1 "$mem_mb"
}

scheduler_probe() {
  local probe_timeout="${1:-75s}"
  local job_id="${2:-}" gpu_type="${3:-}" gpus="${4:-}" mem_mb="${5:-}"
  shift 5
  if [ "${1:-}" = "--" ]; then
    shift
  fi
  local -a options=()
  local options_text
  if ! options_text="$(scheduler_probe_options "$job_id" "$gpu_type" "$gpus" "$mem_mb")"; then
    return 2
  fi
  if [ -n "$options_text" ]; then
    mapfile -t options <<<"$options_text"
  fi
  scheduler_load_adapter || return 2
  if backend_needs_srun; then
    timeout "$probe_timeout" srun "${options[@]}" "$@"
  else
    "$@"
  fi
}

# The physical-GPU launcher: a named step that overlaps whatever allocation the
# process launching it already runs in, so the card's lock is taken where the
# card is.
# scheduler_node_script <job_id> <gpu_type> <gpus> <step_name> <cpus> <mem_mb> -- <cmd...>
scheduler_node_options() {
  local job_id="${1:-}" gpu_type="${2:-}" gpus="${3:-}" step_name="${4:-}"
  local cpus="${5:-}" mem_mb="${6:-}"
  scheduler_load_adapter || return 2
  backend_overlap_args || return 2
  backend_target_args "$job_id" || return 2
  backend_needs_srun || return 0
  printf '%s\n' "--job-name=${step_name}"
  scheduler_resource_args "$gpu_type" "$gpus" "$cpus" "$mem_mb"
}

scheduler_node_script() {
  local job_id="${1:-}" gpu_type="${2:-}" gpus="${3:-}" step_name="${4:-}"
  local cpus="${5:-}" mem_mb="${6:-}"
  shift 6
  if [ "${1:-}" = "--" ]; then
    shift
  fi
  local -a options=()
  local options_text
  if ! options_text="$(scheduler_node_options "$job_id" "$gpu_type" "$gpus" "$step_name" "$cpus" "$mem_mb")"; then
    return 2
  fi
  if [ -n "$options_text" ]; then
    mapfile -t options <<<"$options_text"
  fi
  scheduler_load_adapter || return 2
  if backend_needs_srun; then
    srun "${options[@]}" "$@"
  else
    "$@"
  fi
}

# Whether this backend can prove who owns a step from the scheduler itself.
scheduler_requires_slurm_identity() {
  scheduler_load_adapter || return 2
  backend_requires_identity
}

# The node a run actually used, in the spelling its backend records.
scheduler_node_name() {
  scheduler_load_adapter || return 2
  backend_node_name
}

# The allocation a step runs inside.  Only such a backend has one, and
# callers must not treat the empty string as a job id.
scheduler_allocation_job_id() {
  scheduler_load_adapter || return 2
  backend_job_id
}

# The allocation a step would use right now, or empty.  Cleanup and status call
# this: a lease that has moved on must not turn into a failed cancellation.
scheduler_find_allocation_job_id() {
  scheduler_load_adapter || return 0
  if declare -F backend_find_job_id >/dev/null; then
    backend_find_job_id || true
  fi
}

# How many GPUs to ask the scheduler for.  A step that reuses a site's existing
# allocation asks for the whole allocation (it is already ours, and the step is
# isolated by device rather than by grant); a step that gets its own allocation
# asks for the number it needs.  Reading a single global count here made a
# one-GPU step on a self-allocating site request a number that site never had.
scheduler_allocation_gpus() {
  local gpus="${1:-}"
  scheduler_load_adapter || return 2
  backend_allocation_gpus "$gpus"
}

# Refuse a step this site cannot fit before anything is staged.  A site with a
# fixed allocation has a ceiling; a self-allocating site does not.
scheduler_check_gpus() {
  local gpus="${1:-}"
  scheduler_load_adapter || return 2
  if declare -F backend_check_gpus >/dev/null; then
    backend_check_gpus "$gpus"
  fi
}

# `key: value` lines a backend wants `status` to print about a run.
scheduler_run_summary() {
  scheduler_load_adapter || return 0
  if declare -F backend_run_summary >/dev/null; then
    backend_run_summary
  fi
}

# Whether a persistent quota daemon is meaningful for this backend.
#
# The reconciler compares the lease ledger against the scheduler's view of the
# world; a bare-metal box has no such view, so requiring a daemon there would
# only make `local` unusable.
scheduler_needs_quota_daemon() {
  scheduler_load_adapter || return 2
  backend_needs_srun
}

# Hooks a backend may implement to read and write its own facts in a run record.
scheduler_apply_run_config() {
  local dir="$1"
  scheduler_load_adapter || return 0
  if declare -F backend_apply_run_config >/dev/null; then
    backend_apply_run_config "$dir"
  fi
}

scheduler_extend_run_config() {
  local out="$1"
  scheduler_load_adapter || return 0
  if declare -F backend_extend_run_config >/dev/null; then
    backend_extend_run_config "$out"
  fi
}

# Current scheduler step identifier (JOB.STEP when running inside a scheduler step), or empty.
scheduler_current_step_id() {
  if [[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_STEP_ID:-}" && "${SLURM_JOB_ID}" =~ ^[0-9]+$ && "${SLURM_STEP_ID}" =~ ^[0-9]+$ ]]; then
    printf '%s.%s\n' "${SLURM_JOB_ID}" "${SLURM_STEP_ID}"
  fi
}
