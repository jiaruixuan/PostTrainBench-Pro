#!/usr/bin/env bash
# Keep the public wrapper contract; the controller owns process identity and cleanup.
set -euo pipefail
controller_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -I "${controller_dir}/allocated_step.py" "$@"
