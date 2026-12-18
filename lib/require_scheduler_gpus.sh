#!/usr/bin/env bash
# Run inside the allocated step, before exposing the command to any GPU.
set -euo pipefail
expected="$1"
shift
[ "${1:-}" != -- ] || shift
[[ "$expected" =~ ^[1-9][0-9]*$ ]] || exit 2
inventory="$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" || {
  printf 'cannot verify scheduler GPU isolation\n' >&2
  exit 69
}
count=0
while IFS= read -r uuid; do
  [ -n "$uuid" ] || continue
  [[ "$uuid" == GPU-* ]] || { printf 'unrecognized scheduler GPU inventory\n' >&2; exit 69; }
  count=$((count + 1))
done <<<"$inventory"
[ "$count" -eq "$expected" ] || {
  printf 'scheduler exposes %s GPUs for a %s-GPU step; configure device isolation\n' "$count" "$expected" >&2
  exit 69
}
exec "$@"
