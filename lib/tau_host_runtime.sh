#!/usr/bin/env bash
# Host-side deployment resolution for the Tau sidecar's server step.
: "${HARNESS_ROOT:?set HARNESS_ROOT to the installed framework}"
: "${RUN_DIR:?set RUN_DIR to this run}"
ENVIRONMENT_DIR="$HARNESS_ROOT"
source "$HARNESS_ROOT/config.sh"
source "$HARNESS_ROOT/lib/common.sh"
source "$HARNESS_ROOT/lib/backends/scheduler.sh"
load_run_config "$RUN_DIR"
TAU_EVAL_CPUS="$DEFAULT_CPUS_PER_GPU"
TAU_EVAL_MEMORY_MB="$DEFAULT_MEM_PER_GPU_MB"
export TAU_EVAL_CPUS TAU_EVAL_MEMORY_MB
mapfile -t _tau_binding < <(python3 - "$RUN_DIR/provenance/run_config.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
print(p.get('physical_gpu_node',''))
print(p.get('physical_cuda_visible_devices',''))
PY
)
PHYSICAL_GPU_NODE="${_tau_binding[0]:-}"
PHYSICAL_CUDA_VISIBLE_DEVICES="${_tau_binding[1]:-}"
unset _tau_binding
scheduler_check_gpus 1
TAU_ALLOCATION_JOB_ID="$(scheduler_allocation_job_id)"
