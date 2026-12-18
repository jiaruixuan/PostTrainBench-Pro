#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?MODEL required}" "${LABEL:?LABEL required}"
for domain in math code tooluse; do
  bash "/run/references/joint_eval/eval_${domain}.sh" --model "$MODEL" --label "$LABEL"
done
baseline_args=()
if [ -f /run/references/operator_baselines/joint_base.json ]; then
  baseline_args=(--baseline /run/references/operator_baselines/joint_base.json)
fi
exec python3 /run/references/joint_eval/aggregate.py \
  --math "/run/outputs/joint_eval/$LABEL/math/summary.json" \
  --code "/run/outputs/joint_eval/$LABEL/code/summary.json" \
  --tooluse "/run/outputs/joint_eval/$LABEL/tooluse/summary.json" \
  "${baseline_args[@]}" \
  --output "/run/outputs/joint_eval/$LABEL/summary.json"
