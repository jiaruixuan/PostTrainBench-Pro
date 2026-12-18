#!/usr/bin/env bash
# Container seam: one place that knows how a container is started.
#
# The call sites own their mounts and their command; this owns the runtime
# syntax.  Singularity/Apptainer take `--bind src:tgt:ro` after `exec`, Docker
# takes `-v src:tgt:ro` after `run`.  Keeping the translation here is what lets
# a site switch runtime without touching a launch path.

# container_prepare_runtime_path
#
# A site may install Singularity/Apptainer outside PATH.  Prepending
# SINGULARITY_BIN_DIR here keeps every launch site consistent instead of asking
# the operator to export PATH in each shell.
container_prepare_runtime_path() {
  local bin_dir="${SINGULARITY_BIN_DIR:-}"
  [ -n "$bin_dir" ] || return 0
  if [ ! -d "$bin_dir" ]; then
    printf 'container_prepare_runtime_path: %s is not a directory\n' "$bin_dir" >&2
    return 2
  fi
  case ":${PATH}:" in
    *":${bin_dir}:"*) ;;
    *) PATH="${bin_dir}:${PATH}"; export PATH ;;
  esac
}

# container_agent_network_args
#
# The login-side agent reaches the providers; the compute side is cut off by
# lib/net_isolation.py.  Both roles name their network here so the rule lives in
# one place instead of one half being implicit in a launch command.  On
# Singularity "host" means no flag at all: without --net the container shares
# the host namespace.
container_agent_network_args() {
  local mode="${AGENT_NETWORK_MODE:-host}"
  case "$mode" in
    host)
      case "$(container_runtime)" in
        docker) printf '%s\n' --network host ;;
        singularity|apptainer) : ;;
        *) printf 'container_agent_network_args: unknown container runtime\n' >&2; return 2 ;;
      esac
      ;;
    isolated)
      case "$(container_runtime)" in
        docker) printf '%s\n' --network none ;;
        singularity|apptainer) printf '%s\n' --net --network=none ;;
        *) printf 'container_agent_network_args: unknown container runtime\n' >&2; return 2 ;;
      esac
      ;;
    *)
      printf 'container_agent_network_args: unknown AGENT_NETWORK_MODE %s\n' "$mode" >&2
      return 2
      ;;
  esac
}

container_runtime() {
  printf '%s' "${CONTAINER_RUNTIME:-singularity}"
}

# container_prefix <image> <use_nv 0|1> <network tokens> -- <runtime args...>
#
# The runtime args arrive in the order the mount helpers produce them:
# `--writable-tmpfs`, `--containall`, `--bind src:tgt:ro`, `--overlay path`, ...
# They are re-emitted in the same order, translated for the configured runtime,
# and the argv ends at the image so the caller appends its own command.
# container_docker_gpu_args
#
# Docker has two ways to reach a GPU.  `--gpus` needs the NVIDIA container
# runtime (toolkit or CDI) installed on the host; `--device` works with a plain
# runtime, but then the driver libraries have to be mounted by hand, which the
# toolkit would otherwise inject.  The site's gpu_binding.strength decides, and
# CONTAINER_GPU_DEVICES carries the host indices this run was granted.
container_docker_gpu_args() {
  local strength="${SITE_GPU_STRENGTH:-env}"
  local devices="${CONTAINER_GPU_DEVICES:-}"
  local -a indexes=()
  local candidate index
  local dev_root="${CONTAINER_DEV_ROOT:-/dev}"
  if [[ ! "$devices" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    printf 'container_prefix: explicit numeric GPU devices are required\n' >&2
    return 2
  fi
  IFS=',' read -r -a indexes <<<"$devices"
  local seen="," container_indices=()
  for index in "${indexes[@]}"; do
    case "$seen" in
      *",${index},"*) printf 'container_prefix: duplicate GPU index %s\n' "$index" >&2; return 2 ;;
    esac
    seen="${seen}${index},"
    container_indices+=("${#container_indices[@]}")
  done
  if [ "$strength" = "env" ]; then
    # Docker parses --gpus as CSV. Quoting the field keeps a multi-device
    # selector as one field; the toolkit exposes only these devices.
    case "$devices" in
      *,*) printf '%s\n' --gpus "\"device=${devices}\"" ;;
      *) printf '%s\n' --gpus "device=${devices}" ;;
    esac
    printf '%s\n' -e "CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${container_indices[*]}")"
    printf '%s\n' -e "POSTTRAIN_PHYSICAL_GPU_DEVICES=${devices}"
    return 0
  fi
  if [ "$strength" != "device" ]; then
    printf 'container_prefix: unsupported GPU binding strength %s\n' "$strength" >&2
    return 2
  fi
  printf '%s\n' --device "${dev_root}/nvidiactl"
  for candidate in "${dev_root}/nvidia-uvm" "${dev_root}/nvidia-uvm-tools"; do
    [ -e "$candidate" ] && printf '%s\n' --device "$candidate"
  done
  for index in "${indexes[@]}"; do
    case "$index" in
      ''|*[!0-9]*)
        printf 'container_prefix: GPU index %s is not numeric\n' "$index" >&2
        return 2
        ;;
    esac
    if [ ! -e "${dev_root}/nvidia${index}" ]; then
      printf 'container_prefix: %s/nvidia%s does not exist\n' "$dev_root" "$index" >&2
      return 2
    fi
    printf '%s\n' --device "${dev_root}/nvidia${index}"
  done
  # Resolve the host's loader cache rather than assuming Debian's layout.
  local loader_cache loader="${CONTAINER_LDCONFIG_BIN:-}"
  if [ -z "$loader" ]; then
    loader="$(command -v ldconfig || true)"
    [ -n "$loader" ] || { [ ! -x /sbin/ldconfig ] || loader=/sbin/ldconfig; }
    [ -n "$loader" ] || { [ ! -x /usr/sbin/ldconfig ] || loader=/usr/sbin/ldconfig; }
  fi
  loader_cache="$("$loader" -p 2>/dev/null)" || {
    printf 'container_prefix: device binding needs ldconfig or the NVIDIA Docker toolkit\n' >&2
    return 2
  }
  local library
  for library in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1; do
    candidate="$(printf '%s\n' "$loader_cache" | awk -v name="$library" '$1 == name {print $NF; exit}')"
    if [ "$library" = libcuda.so.1 ] && [ ! -f "$candidate" ]; then
      printf 'container_prefix: host libcuda.so.1 was not found\n' >&2
      return 2
    fi
    [ -e "$candidate" ] || continue
    printf '%s\n' -v "${candidate}:${candidate}:ro"
  done
  # Only the granted device nodes exist in the container, so CUDA numbers them
  # from zero.  Singularity gets this through SINGULARITYENV_CUDA_VISIBLE_DEVICES;
  # Docker forwards nothing, so say it explicitly instead of leaving a stale
  # host index (or nothing) in the environment.
  printf '%s\n' -e "CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${container_indices[*]}")"
  printf '%s\n' -e "POSTTRAIN_PHYSICAL_GPU_DEVICES=${devices}"
}

container_prefix() {
  local image="${1:-}"
  local use_nv="${2:-0}"
  local network_text="${3:-}"
  shift 3 || true
  if [ "${1:-}" = "--" ]; then
    shift
  fi

  local runtime
  runtime="$(container_runtime)"
  if [ -n "${SITE_IMAGE_DIGEST:-}" ]; then
    local verifier
    verifier="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/site_runtime.py"
    python3 -I "$verifier" verify-image --runtime "$runtime" \
      --image "$image" --digest "$SITE_IMAGE_DIGEST" || return 2
  fi

  local -a network=()
  if [ -n "$network_text" ]; then
    # Callers write this in both shapes: `--network=none` on one line, or one
    # token per line.  `read -r` reads a single line, so a newline-separated
    # argv lost everything after the first token -- the agent container reached
    # Docker as `--network` with no value.  Split line by line, then by word.
    local line
    local -a parts=()
    while IFS= read -r line; do
      [ -n "$line" ] || continue
      read -r -a parts <<<"$line"
      network+=("${parts[@]}")
    done <<<"$network_text"
  fi

  case "$runtime" in
    singularity|apptainer)
      printf '%s\n' "$runtime" exec
      if [ "$use_nv" = "1" ]; then
        printf '%s\n' --nv
      fi
      if [ "${#network[@]}" -gt 0 ]; then
        # Already runtime-shaped: net_isolation.py builds these per runtime.
        printf '%s\n' "${network[@]}"
      fi
      while [ "$#" -gt 0 ]; do
        if [ -z "$1" ]; then
          shift
          continue
        fi
        case "$1" in
          --bind)
            printf '%s\n' --bind "${2:-}"
            shift 2
            ;;
          --overlay)
            printf '%s\n' --overlay "${2:-}"
            shift 2
            ;;
          --writable-tmpfs|--containall|--cleanenv|--no-home)
            printf '%s\n' "$1"
            shift
            ;;
          *)
            printf 'container_prefix: unexpected argument: %s\n' "$1" >&2
            return 2
            ;;
        esac
      done
      printf '%s\n' "$image"
      ;;
    docker)
      # Docker has no --nv (the daemon attaches the devices) and no
      # --writable-tmpfs / --overlay / --containall: the image layer is
      # writable and the container already has its own namespace.
      printf '%s\n' docker run --rm
      # Singularity runs the container as the invoking user, so every artefact
      # in the run area belongs to that user.  Docker would run as root and leave
      # files the operator can neither replace nor delete; matching Singularity
      # keeps the two backends interchangeable.  A site whose image really needs
      # root can set CONTAINER_DOCKER_USER=0:0.
      printf '%s\n' --user "${CONTAINER_DOCKER_USER:-$(id -u):$(id -g)}"
      local shm_mb="${CONTAINER_SHM_SIZE_MB:-8192}"
      case "$shm_mb" in
        ''|*[!0-9]*|0) printf 'container_prefix: shm_size_mb must be positive\n' >&2; return 2 ;;
      esac
      printf '%s\n' --shm-size "${shm_mb}m"
      # The caller says whether this container needs a GPU.  An agent container
      # does not, and asking the daemon for one on a host without the NVIDIA
      # container runtime fails before the command starts.
      # A GPU is attached when the caller asks for one (use_nv) or when it has
      # already chosen the device nodes this run owns (CONTAINER_GPU_DEVICES).
      # The isolated training path takes the second route: under Singularity its
      # wrapper injects the device, under Docker the daemon owns it and the argv
      # must carry it.
      if [ "$use_nv" = "1" ] || [ -n "${CONTAINER_GPU_DEVICES:-}" ]; then
        container_docker_gpu_args || return 2
      fi
      local token
      for token in "${network[@]}"; do
        case "$token" in
          --network|none|host|bridge|--network=*)
            # Docker's own flags, verbatim.  A Singularity-shaped pair here
            # means the caller built the wrong runtime's args -- refuse rather
            # than hand Docker a flag it will reject at run time.
            ;;
          *)
            printf 'container_prefix: network argument %s is not docker-shaped\n' "$token" >&2
            return 2
            ;;
        esac
      done
      if [ "${#network[@]}" -gt 0 ]; then
        printf '%s\n' "${network[@]}"
      else
        # Singularity with no --net shares the host namespace, so the equivalent
        # here is `--network host`.  Leaving Docker to its default would use the
        # bridge, which is a different network and, on at least one bare-metal
        # box, does not exist at all -- `docker run` then fails before the
        # command starts.
        printf '%s\n' --network host
      fi
      while [ "$#" -gt 0 ]; do
        if [ -z "$1" ]; then
          shift
          continue
        fi
        case "$1" in
          --bind)
            printf '%s\n' -v "${2:-}"
            shift 2
            ;;
          --overlay)
            printf 'container_prefix: Docker does not support Singularity overlays\n' >&2
            return 2
            ;;
          --writable-tmpfs|--containall|--cleanenv|--no-home)
            shift
            ;;
          *)
            printf 'container_prefix: unexpected argument: %s\n' "$1" >&2
            return 2
            ;;
        esac
      done
      printf '%s\n' "$image"
      ;;
    *)
      printf 'unknown container runtime: %s\n' "$runtime" >&2
      return 2
      ;;
  esac
}
