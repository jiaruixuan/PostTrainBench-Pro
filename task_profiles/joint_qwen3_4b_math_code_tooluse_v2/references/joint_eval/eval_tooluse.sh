#!/usr/bin/env bash
set -euo pipefail
exec python3 /run/references/joint_eval/evaluate.py --domain tooluse "$@"
