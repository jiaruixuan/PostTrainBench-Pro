#!/usr/bin/env bash
# Executed inside the scheduler allocation, before starting the Tau endpoint.
set -euo pipefail
harness="$1"; control_dir="$2"; python="$3"; model="$4"; tokenizer="$5"
parser="$6"; model_len="$7"; served="$8"; port="$9"; host_file="${10}"
physical_node="${11}"; device="${12}"; lock_dir="${13}"
export PATH="$(dirname "$python"):$PATH"
export HF_HOME="$control_dir/cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY='*' no_proxy='*' CUDA_DEVICE_ORDER=PCI_BUS_ID
gate="$control_dir/vllm"
mkdir -p "$gate"
touch "$gate/step_started"
if [ "$physical_node" = "__docker__" ]; then
  [[ "$device" =~ ^[0-9]+$ && "$lock_dir" == /* ]] || exit 69
  mkdir -p "$lock_dir"
  exec {device_lock_fd}>>"$lock_dir/physical-gpu-${device}.flock"
  flock -n "$device_lock_fd" || { printf "Tau physical GPU is busy; retry later\n" >&2; exit 75; }
  gpu_count="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -c '[^[:space:]]' || true)"
  if [ "$gpu_count" != "1" ]; then
    printf 'Docker Tau container must expose exactly one GPU (saw %s)\n' "$gpu_count" >&2
    exit 69
  fi
  inventory_args=()
elif [ -n "$physical_node" ]; then
  [[ "$device" =~ ^[0-9]+$ && "$lock_dir" == /* ]] || exit 69
  mkdir -p "$lock_dir"
  exec {device_lock_fd}>>"$lock_dir/physical-gpu-${device}.flock"
  flock -n "$device_lock_fd" || { printf "Tau physical GPU is busy; retry later\n" >&2; exit 75; }
  export CUDA_VISIBLE_DEVICES="$device"
  inventory_args=(-i "$device")
else
  # CUDA_VISIBLE_DEVICES alone cannot prove device isolation: inspect the cgroup.
  bash "$harness/lib/require_scheduler_gpus.sh" 1 -- true
  : "${CUDA_VISIBLE_DEVICES:?scheduler did not provide CUDA_VISIBLE_DEVICES}"
  inventory_args=(-i "$CUDA_VISIBLE_DEVICES")
fi
# Signal only after acquiring the physical lock or verifying the scheduler grant.
if [[ -f "$gate/require_quota" ]]; then
  source "$harness/lib/backends/scheduler.sh"
  _step_id="$(scheduler_current_step_id || true)"
  if [[ -n "$_step_id" ]]; then
    printf '%s\n' "$_step_id" > "$gate/scheduler_step_id"
  fi
  touch "$gate/allocated"
  for _ in {1..600}; do
    [[ ! -f "$gate/authorized" ]] || break
    sleep 0.1
  done
  [[ -f "$gate/authorized" ]] || { echo "Tau quota authorization timed out" >&2; exit 75; }
fi
active_pids="$(nvidia-smi "${inventory_args[@]}" --query-compute-apps=pid --format=csv,noheader,nounits)"
if [[ -n "${active_pids//[[:space:]]/}" ]]; then
  printf 'allocated Tau GPU is already occupied: %s\n' "$active_pids" >&2
  exit 3
fi
nvidia-smi "${inventory_args[@]}" --query-gpu=index,pci.bus_id,uuid,memory.used,memory.total --format=csv,noheader
# Recheck the private snapshot on the execution node before any model code loads.
python3 -I "$harness/lib/tau_candidate.py" --verify-area "$control_dir"
[ "$model" = "$control_dir/model" ] && [ "$tokenizer" = "$control_dir/tokenizer" ] || exit 69
"$python" - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA unavailable after allocation audit'
assert torch.cuda.device_count() == 1, 'Tau requires exactly one visible GPU'
PY
"$python" -I "$harness/lib/port_guard.py" --port "$port"
hostname -f > "$host_file.tmp.$$"
mv "$host_file.tmp.$$" "$host_file"
template=()
[ ! -f "$tokenizer/chat_template.jinja" ] || template=(--chat-template "$tokenizer/chat_template.jinja")
exec "$python" -m vllm.entrypoints.openai.api_server \
  --model "$model" --tokenizer "$tokenizer" "${template[@]}" \
  --served-model-name "$served" --host 0.0.0.0 --port "$port" \
  --dtype bfloat16 --max-model-len "$model_len" \
  --enforce-eager --gpu-memory-utilization 0.88 --disable-log-stats \
  --enable-auto-tool-choice --tool-call-parser "$parser"
