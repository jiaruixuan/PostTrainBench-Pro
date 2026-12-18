#!/usr/bin/env bash
set -euo pipefail

echo "BFCL web-search evaluation is disabled for this run to avoid SERPAPI quota usage." >&2
echo "Use EVAL_PROFILE=full_no_web via eval_bfcl_native_profiled.sh instead." >&2
exit 2
