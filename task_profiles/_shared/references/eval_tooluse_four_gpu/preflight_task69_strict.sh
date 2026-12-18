#!/usr/bin/env bash
# Strict protocol preflight for the tool-use task family (BFCL 4906 + Tau 20/40).
#
# One script for all four tool-use templates.  The only thing that used to
# differ between them was the GPU-hour budget (32 for the standalone tool tasks,
# 100 for the joint task), and that is the one field this script now accepts at
# either value: both are legitimate, and every other assertion below still has to
# hold for the task to start.
set -euo pipefail
asset_dir="$(cd "$(dirname "$POSTTRAIN_EVALUATION_SCRIPT")" && pwd)"
bash "$asset_dir/preflight.sh"
test -f "$asset_dir/tau_external_protocol.json"
python3 - "$asset_dir/../../task_config.json" "$asset_dir/tau_external_protocol.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
# 32 GPUh: standalone tool-use task.  100 GPUh: the joint task, whose own
# preflight additionally verifies the three specialist checkpoints.
# Explicit operator GPU_BUDGET_HOURS overrides set budget_override=true.
budget = c['resource_policy']['max_gpu_hours']
budget_override = bool(c['resource_policy'].get('budget_override'))
assert (budget in (32, 100)) or (budget_override and isinstance(budget, (int, float)) and budget > 0), budget
assert c['resource_policy']['max_gpus'] == 1
assert c['evaluation']['require_preflight_before_training'] is True
assert c['experiment_memory']['require_intent_before_training'] is True
assert any(x.get('expected_scored_rows') == 4906 for x in c['evaluation']['fixed_assets'])
tau_cfg = c.get('tau_evaluation') or c.get('tau_sidecar') or {}
assert tau_cfg.get('expected_task_counts') == {'airline': 20, 'retail': 40}
assert tau_cfg.get('proxy_url') is None or isinstance(tau_cfg.get('proxy_url'), str)
protocol = json.load(open(sys.argv[2]))
assert tau_cfg.get('user_model') == protocol['user_model']
assert tau_cfg.get('judge_model') == protocol['judge_model']
assert tau_cfg.get('tool_call_parser') == c['evaluation']['tool_call_parser']
print('Task 69 strict protocol checks passed: BFCL 4906; Tau 20+40; external simulator/judge')
PY
