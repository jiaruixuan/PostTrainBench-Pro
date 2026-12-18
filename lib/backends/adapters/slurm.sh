#!/usr/bin/env bash
# Backend: this operation creates its own slurm allocation and waits for it.

backend_target_args() {
  printf '%s\n' \
    "--partition=${SITE_PARTITION:?site partition is required for backend=slurm}"
  [ -z "${PHYSICAL_GPU_NODE:-}" ] || printf '%s\n' "--nodelist=${PHYSICAL_GPU_NODE}"
}

backend_overlap_args() {
  :
}

backend_needs_srun() {
  return 0
}

backend_requires_identity() {
  return 0
}

backend_node_name() {
  printf '%s' "${SLURMD_NODENAME:-}"
}

backend_job_id() {
  printf '%s' ""
}

backend_allocation_gpus() {
  printf '%s' "${1:-}"
}

backend_check_gpus() {
  local requested="${1:?GPU count required}"
  local capacity="${SITE_GRES:-}"
  [ -n "${SITE_GRES:-}" ] || return 0
  capacity="${capacity##*:}"
  if [ "$requested" -gt "$capacity" ]; then
    printf 'requested %s GPUs exceeds site GRES capacity %s\n' "$requested" "$capacity" >&2
    return 2
  fi
}

# Informational: the step asks the site for its partition again at submit time,
# but a record should say what the run was initialised for.
backend_extend_run_config() {
  local out="$1"
  [ -n "${SITE_PARTITION:-}" ] || return 0
  python3 - "$out" <<'PY'
import json, os, sys
path = sys.argv[1]
cfg = json.load(open(path, encoding="utf-8"))
cfg["scheduler_partition"] = os.environ["SITE_PARTITION"]
with open(path, "w", encoding="utf-8") as handle:
    json.dump(cfg, handle, indent=2, sort_keys=True)
    handle.write("\n")
PY
}
