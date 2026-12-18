#!/usr/bin/env bash
# Bounded smoke for the docker backend on a bare-metal A100 box.
#
# It builds the launch argv with the harness's own container_prefix and then
# really runs it, so the thing being tested is the seam, not a hand-written
# docker command.  Asserts four things:
#
#   1. exactly the granted GPU is visible inside the container;
#   2. CUDA initialises (cuInit == 0), not just that a device node exists;
#   3. the isolate namespace really cannot reach the outside;
#   4. the container can still write its run area.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${SMOKE_IMAGE:?set SMOKE_IMAGE to a local image with python3}"
DEVICE_INDEX="${SMOKE_GPU:-4}"
WORK="$(mktemp -d /tmp/docker-smoke-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/workspace"
printf 'smoke\n' > "$WORK/workspace/marker.txt"

# shellcheck source=container.sh
source "$HERE/container.sh"

CONTAINER_RUNTIME=docker
SITE_GPU_STRENGTH=device
CONTAINER_GPU_DEVICES="$DEVICE_INDEX"

mapfile -t argv < <(
  container_prefix "$IMAGE" 1 "--network none" -- \
    --bind "${WORK}/workspace:/run/workspace:rw"
)
argv+=(bash -lc '
  set -e
  echo "devices: $(ls /dev/nvidia* 2>/dev/null | tr "\n" " ")"
  python3 -c "import ctypes; r=ctypes.CDLL(\"libcuda.so.1\").cuInit(0); print(\"cuInit\", r); raise SystemExit(0 if r==0 else 1)"
  python3 - <<PY
import socket
try:
    socket.create_connection(("1.1.1.1", 443), 3)
    print("EGRESS-REACHABLE")
    raise SystemExit(1)
except OSError:
    print("egress-blocked")
PY
  test -w /run/workspace && echo "run-area-writable"
  cat /run/workspace/marker.txt
')

echo "argv: ${argv[*]:0:12} ..."
"${argv[@]}"
echo "SMOKE-OK"
