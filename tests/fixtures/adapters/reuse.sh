#!/usr/bin/env bash
# A minimal scheduler adapter for the seam tests: it puts a step inside an
# allocation the caller names instead of asking the scheduler for a new one.
#
# Nothing in lib/backends/adapters/ ships this file; the two generic backends are
# `slurm` and `local`.  It exists so the seam's optional hooks -- target flags,
# overlap, identity, capacity, run record, status summary -- are exercised
# without a cluster.

die() {
  printf '%s\n' "$*" >&2
  exit 1
}

backend_target_args() {
  printf '%s\n' "--jobid=${1:-}"
}

backend_overlap_args() {
  printf '%s\n' --overlap
}

backend_needs_srun() {
  return 0
}

backend_requires_identity() {
  return 0
}

backend_node_name() {
  printf '%s' "${REUSE_NODE:-}"
}

backend_job_id() {
  printf '%s' "${REUSE_JOB_ID:-}"
}

backend_find_job_id() {
  printf '%s' "${REUSE_JOB_ID:-}"
}

backend_allocation_gpus() {
  printf '%s' "${REUSE_GPUS:-${1:-}}"
}

backend_check_gpus() {
  local gpus="${1:-}"
  [ -z "${REUSE_GPUS:-}" ] || [ "$gpus" -le "$REUSE_GPUS" ] ||
    die "requested ${gpus} GPUs exceeds this site's allocation (${REUSE_GPUS})"
}

backend_run_summary() {
  [ -z "${REUSE_NODE:-}" ] || printf 'reuse_node: %s\n' "$REUSE_NODE"
}

backend_extend_run_config() {
  local out="$1"
  python3 - "$out" <<'PY'
import json, os, sys
path = sys.argv[1]
cfg = json.load(open(path, encoding="utf-8"))
if os.environ.get("REUSE_JOB_ID"):
    cfg["reused_job_id"] = os.environ["REUSE_JOB_ID"]
with open(path, "w", encoding="utf-8") as handle:
    json.dump(cfg, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY
}

backend_apply_run_config() {
  local dir="$1" path="${dir}/provenance/run_config.json" value
  [ -f "$path" ] || return 0
  value="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("reused_job_id", ""))' "$path")" || return 0
  [ -n "$value" ] || return 0
  REUSE_JOB_ID="$value"
  export REUSE_JOB_ID
}
