#!/usr/bin/env bash
# The physical-GPU lock: one claim per card, held for the life of a step.
#
# Two runs on the same node must not train on the same card; each card lock is
# keyed directly by its numeric physical GPU index.
#
# The caller supplies `die` (lib/common.sh) and POSTTRAIN_ROOT.  Keeping this in
# its own file is what lets the tests exercise the real functions instead of a
# copy of them: a test that slices a function out of bin/posttrainctl can pass
# while the shipping code does something else.

PHYSICAL_GPU_LOCK_FD=""
PHYSICAL_GPU_LOCK_PATH=""

# physical_gpu_lock_index <device-as-the-run-sees-it>
#
physical_gpu_lock_index() {
  printf '%s' "$(( $1 ))"
}

# acquire_physical_gpu_lock <node> <device>
#
# Blocks until this run owns the card.  There is no fallback: waiting is the
# contract (a run that needs a card waits for it), and the caller has already
# decided that waiting is acceptable before it gets here.
acquire_physical_gpu_lock() {
  local node="$1"
  local device="$2"
  local lock_dir="${POSTTRAIN_ROOT}/.locks"
  [[ "$device" =~ ^[0-9]+$ ]] ||
    die "physical GPU lock requires exactly one device"
  local lock_path="${lock_dir}/physical-gpu-${node}-$(physical_gpu_lock_index "$device").flock"
  mkdir -p "$lock_dir"
  # flock only needs an open descriptor. Do not truncate the shared lock inode:
  # storage may reject truncation even when opening and locking it still work.
  exec {PHYSICAL_GPU_LOCK_FD}>>"$lock_path"
  if ! flock -n "$PHYSICAL_GPU_LOCK_FD"; then
    printf 'physical GPU %s on %s is reserved by another run; waiting (no fallback)\n' \
      "$device" "$node" >&2
    flock "$PHYSICAL_GPU_LOCK_FD"
  fi
  PHYSICAL_GPU_LOCK_PATH="$lock_path"
}

# release_physical_gpu_lock
#
# Idempotent: a launch path may release a lock it failed to take.
release_physical_gpu_lock() {
  if [ -n "${PHYSICAL_GPU_LOCK_FD:-}" ]; then
    flock -u "$PHYSICAL_GPU_LOCK_FD" >/dev/null 2>&1 || true
    exec {PHYSICAL_GPU_LOCK_FD}>&-
    PHYSICAL_GPU_LOCK_FD=""
  fi
  PHYSICAL_GPU_LOCK_PATH=""
}
