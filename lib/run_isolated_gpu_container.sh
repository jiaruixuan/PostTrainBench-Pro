#!/usr/bin/env bash

set -euo pipefail

die() {
  printf 'isolated GPU container: %s\n' "$*" >&2
  exit 2
}

device=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --device)
      device="${2:-}"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

[[ "$device" =~ ^[0-9]+$ ]] || die "--device requires one GPU index"
[ "$#" -ge 1 ] || die "expected: -- <command...>"

# On Docker the device is already pinned by `--device /dev/nvidiaN` in the
# launch argv, and the container has no visibility of the other GPUs, so this
# wrapper has nothing left to do.  It exists because Singularity's `--nv` hands
# the whole host GPU set to the container.
if [ "${CONTAINER_RUNTIME:-singularity}" = "docker" ]; then
  exec "$@"
fi

[ "$#" -ge 3 ] || die "expected: -- singularity exec [ARGS...]"
singularity_bin="$1"
shift
[ "$1" = "exec" ] || die "only singularity exec is supported"
shift

device_root="${PHYSICAL_GPU_DEVICE_ROOT:-/dev}"
case "$device_root" in
  /*) ;;
  *) die "PHYSICAL_GPU_DEVICE_ROOT must be absolute" ;;
esac

declare -a gpu_binds=()
declare -A seen_binds=()
declare -a driver_library_dirs=()
declare -A seen_driver_library_dirs=()

add_bind() {
  local source="$1"
  local destination="${2:-$1}"
  local mode="${3:-ro}"
  local key="${source}:${destination}:${mode}"
  [ -e "$source" ] || return 0
  [ -z "${seen_binds[$key]:-}" ] || return 0
  seen_binds["$key"]=1
  if [ "$mode" = "rw" ]; then
    gpu_binds+=(--bind "${source}:${destination}")
  else
    gpu_binds+=(--bind "${source}:${destination}:ro")
  fi
}

add_driver_library_dir() {
  local directory="$1"
  [ -d "$directory" ] || return 0
  [ -z "${seen_driver_library_dirs[$directory]:-}" ] || return 0
  seen_driver_library_dirs["$directory"]=1
  driver_library_dirs+=("$directory")
}

physical_device="$device"
if [ -n "${SLURM_STEP_GPUS:-}" ]; then
  IFS=',' read -r -a allocated_devices <<<"$SLURM_STEP_GPUS"
  for allocated_device in "${allocated_devices[@]}"; do
    [[ "$allocated_device" =~ ^[0-9]+$ ]] ||
      die "invalid SLURM_STEP_GPUS value: ${SLURM_STEP_GPUS}"
  done
  if ! printf '%s\n' "${allocated_devices[@]}" | grep -Fxq "$device"; then
    [ "$device" -lt "${#allocated_devices[@]}" ] ||
      die "logical GPU ${device} is outside SLURM_STEP_GPUS=${SLURM_STEP_GPUS}"
    physical_device="${allocated_devices[$device]}"
  fi
fi

target_device="${device_root}/nvidia${physical_device}"
[ -e "$target_device" ] ||
  die "bound physical GPU device does not exist: ${target_device}"
add_bind "$target_device" "/dev/nvidia${physical_device}" rw
for shared_device in nvidiactl nvidia-uvm nvidia-uvm-tools; do
  add_bind "${device_root}/${shared_device}" "/dev/${shared_device}" rw
done
add_bind "${device_root}/nvidia-caps" "/dev/nvidia-caps" rw

nvliblist=""
sysconfdir="$("$singularity_bin" buildcfg 2>/dev/null |
  sed -n 's/^SYSCONFDIR=//p' | head -n1 || true)"
if [ -n "$sysconfdir" ] &&
  [ -f "$sysconfdir/singularity/nvliblist.conf" ]; then
  nvliblist="$sysconfdir/singularity/nvliblist.conf"
fi

ldconfig_inventory="$(ldconfig -p 2>/dev/null || true)"
resolve_driver_library() {
  local name="$1"
  awk -v name="$name" '
    $1 == name || index($1, name ".") == 1 {print $NF}
  ' <<<"$ldconfig_inventory"
}

declare -a nv_entries=(libcuda.so libnvidia-ml.so nvidia-smi)
if [ -n "$nvliblist" ]; then
  mapfile -t nv_entries < <(
    sed -e 's/#.*$//' -e '/^[[:space:]]*$/d' "$nvliblist"
  )
fi

for entry in "${nv_entries[@]}"; do
  if [[ "$entry" == *".so"* ]]; then
    while IFS= read -r library_path; do
      if [ -n "$library_path" ]; then
        add_bind "$library_path"
        add_driver_library_dir "$(dirname "$library_path")"
      fi
    done < <(resolve_driver_library "$entry")
  else
    binary_path="$(command -v "$entry" 2>/dev/null || true)"
    [ -n "$binary_path" ] && add_bind "$binary_path"
  fi
done

if [ "${#driver_library_dirs[@]}" -gt 0 ]; then
  driver_library_path="$(IFS=:; printf '%s' "${driver_library_dirs[*]}")"
  export SINGULARITYENV_LD_LIBRARY_PATH="${driver_library_path}${SINGULARITYENV_LD_LIBRARY_PATH:+:${SINGULARITYENV_LD_LIBRARY_PATH}}"
  export APPTAINERENV_LD_LIBRARY_PATH="${driver_library_path}${APPTAINERENV_LD_LIBRARY_PATH:+:${APPTAINERENV_LD_LIBRARY_PATH}}"
fi

# Slurm reindexes the allocation's devices for nvidia-smi while SLURM_STEP_GPUS
# retains their host minor numbers. Select the resolved host ordinal; CUDA
# then exposes that one selected device to the process as logical cuda:0.
export CUDA_VISIBLE_DEVICES=0
export SINGULARITYENV_CUDA_VISIBLE_DEVICES=0
export APPTAINERENV_CUDA_VISIBLE_DEVICES=0
unset NVIDIA_VISIBLE_DEVICES
unset SINGULARITYENV_NVIDIA_VISIBLE_DEVICES
unset APPTAINERENV_NVIDIA_VISIBLE_DEVICES

exec "$singularity_bin" exec --contain "${gpu_binds[@]}" "$@"
