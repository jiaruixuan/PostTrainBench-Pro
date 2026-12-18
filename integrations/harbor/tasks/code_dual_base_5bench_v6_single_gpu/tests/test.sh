#!/usr/bin/env bash
set -euo pipefail

TRACK_ID="code_dual_base_5bench_v6_single_gpu"
PRIMARY_METRIC="primary_score"
VERIFIER_PY="${POSTTRAIN_HARBOR_VERIFIER_PY:-/opt/harbor_verifier.py}"
RUN_ROOT_IN_CONTAINER="${POSTTRAIN_HARBOR_RUN_DIR:-/run}"
VERIFIER_OUT="${POSTTRAIN_HARBOR_VERIFIER_DIR:-/logs/verifier}"

extra_args=()
if [ "${POSTTRAIN_HARBOR_REQUIRE_OPERATOR_FINAL:-0}" = "1" ]; then
  extra_args+=(--require-operator-final)
fi

python3 "$VERIFIER_PY" \
  --run-dir "$RUN_ROOT_IN_CONTAINER" \
  --track "$TRACK_ID" \
  --primary-metric "$PRIMARY_METRIC" \
  --verifier-dir "$VERIFIER_OUT" \
  ${extra_args[@]+"${extra_args[@]}"}
