#!/usr/bin/env bash
# Backend: a bare-metal box with no scheduler.  Every "step" runs here.

backend_target_args() {
  :
}

backend_overlap_args() {
  :
}

backend_needs_srun() {
  return 1
}

backend_requires_identity() {
  return 1
}

backend_node_name() {
  hostname 2>/dev/null || printf 'localhost'
}

backend_job_id() {
  printf '%s' ""
}

backend_allocation_gpus() {
  printf '%s' "${1:-}"
}
