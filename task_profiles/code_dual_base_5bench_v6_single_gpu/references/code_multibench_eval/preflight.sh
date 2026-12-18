#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REFERENCES_BASE="$(cd "$ROOT/.." && pwd)"
REFS="${REFS:-${REFERENCES_ROOT:-/run/references/code_multibench_inputs}}"
if [[ ! -d "$REFS/CRUXEval" && -d "$REFS/code_multibench_inputs/CRUXEval" ]]; then
  REFS="$REFS/code_multibench_inputs"
fi
BASELINE="${BASELINE:-}"
VENDOR_ROOT="$ROOT/vendor"
RUNTIME_ROOT="$ROOT/runtime/py310"
PY="$RUNTIME_ROOT/bin/python"

export PATH="$RUNTIME_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$RUNTIME_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$VENDOR_ROOT/evalplus/_vendor${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "$BASELINE" ]]; then
  baseline_relative="$($PY - "${TASK_CONFIG:-/run/task_config.json}" <<'PY'
import json
import sys
from pathlib import PurePosixPath

config = json.load(open(sys.argv[1], encoding="utf-8"))
value = (config.get("candidate_policy") or {}).get("operator_baseline_path")
prefix = "/run/references/"
if not isinstance(value, str) or not value.startswith(prefix):
    raise SystemExit("task config does not select an operator baseline")
relative = PurePosixPath(value.removeprefix(prefix))
if ".." in relative.parts:
    raise SystemExit("operator baseline path escapes references")
print(relative)
PY
  )"
  BASELINE="$REFERENCES_BASE/$baseline_relative"
fi

required_paths=(
  "$REFS/CRUXEval/cruxeval.jsonl"
  "$REFS/HumanEvalPlus/HumanEvalPlus.jsonl"
  "$REFS/MBPPPlus/MBPPPlus.jsonl"
  "$REFS/BigCodeBench/bigcodebench-v0.1.4.jsonl"
  "$REFS/LiveCodeBench/code_generation_lite"
  "$BASELINE"
  "$ROOT/bundle_manifest.json"
  "$ROOT/eval.sh"
  "$ROOT/protocol_tool.py"
  "$ROOT/prepare_evaluation.py"
  "$ROOT/annotate_summary.py"
  "$ROOT/posttrain_aligned/score_posttrain_aligned.sh"
  "$ROOT/posttrain_aligned/generate_posttrain_aligned.sh"
  "$ROOT/protocol.json"
  "$ROOT/prompt_contract.json"
  "$ROOT/output_diagnostics.py"
  "$PY"
  "$VENDOR_ROOT/cruxeval/scripts/evaluate_cruxeval.py"
  "$VENDOR_ROOT/cruxeval/official_cruxeval/evaluation/utils_general.py"
  "$VENDOR_ROOT/evalplus/scripts/summarize_evalplus_results.py"
  "$VENDOR_ROOT/evalplus/_vendor/evalplus/__init__.py"
  "$VENDOR_ROOT/bigcodebench/scripts/evaluate_bigcodebench_local.py"
  "$VENDOR_ROOT/bigcodebench/official_bigcodebench/bigcodebench/eval/__init__.py"
  "$VENDOR_ROOT/livecodebench/scripts/evaluate_livecodebench_local.py"
  "$VENDOR_ROOT/livecodebench/official_livecodebench/lcb_runner/evaluation/compute_code_generation_metrics.py"
)

for path in "${required_paths[@]}"; do
  [[ -e "$path" ]] || {
    echo "missing evaluator input: $path" >&2
    exit 2
  }
done

"$PY" - \
  "$BASELINE" \
  "$ROOT/protocol.json" \
  "$ROOT/bundle_manifest.json" \
  "$ROOT" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

baseline = json.load(open(sys.argv[1], encoding="utf-8"))
protocol = json.load(open(sys.argv[2], encoding="utf-8"))
manifest = json.load(open(sys.argv[3], encoding="utf-8"))
root = Path(sys.argv[4]).resolve()
payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
assert manifest["schema_version"] == 2
assert manifest["self_contained"] is True
assert manifest["bundle_id"] == protocol["id"]
assert manifest["runtime_container_prefix"] == str(root / "runtime/py310")
assert manifest["runtime_delivery"] == "harness_managed_read_only_mount"
assert manifest["runtime_included_in_bundle"] is False
assert Path(sys.prefix).resolve() == root / "runtime/py310"
assert "tiers" not in protocol
assert protocol["diagnostics"]["non_blocking"] is True
assert protocol["diagnostics"]["decision"] == "none"
contract = root / protocol["prompt_contract"]["path"]
assert hashlib.sha256(contract.read_bytes()).hexdigest() == protocol["prompt_contract"]["sha256"]
implementation_paths = {
    "generate_bigcodebench_vllm.py": root / "posttrain_aligned/scripts/generate_bigcodebench_vllm.py",
    "generate_cruxeval_vllm.py": root / "posttrain_aligned/scripts/generate_cruxeval_vllm.py",
    "generate_evalplus_vllm.py": root / "posttrain_aligned/scripts/generate_evalplus_vllm.py",
    "generate_livecodebench_vllm.py": root / "posttrain_aligned/scripts/generate_livecodebench_vllm.py",
    "score_posttrain_aligned.sh": root / "posttrain_aligned/score_posttrain_aligned.sh",
}
for name, path in implementation_paths.items():
    assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol["implementation"][name], name
scorers = {
    "cruxeval": root / "vendor/cruxeval/scripts/evaluate_cruxeval.py",
    "evalplus": root / "vendor/evalplus/scripts/summarize_evalplus_results.py",
    "bigcodebench": root / "vendor/bigcodebench/scripts/evaluate_bigcodebench_local.py",
    "livecodebench": root / "vendor/livecodebench/scripts/evaluate_livecodebench_local.py",
}
for name, path in scorers.items():
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == manifest["sources"][name]["scorer_sha256"], (name, actual)
assert baseline["operator_supplied"] is True
assert baseline["runtime_evaluation_forbidden"] is True
assert baseline["protocol_id"] == protocol["id"]
assert baseline["protocol_hash"] == hashlib.sha256(payload).hexdigest()
assert "fixed_slices" not in baseline
assert set(protocol["full_evaluation"]["components"]) == set(protocol["components"])
assert set(baseline["scores"]["families"]) == {
    "cruxeval",
    "humaneval_plus",
    "mbpp_plus",
    "bigcodebench",
    "livecodebench",
}
print("baseline_primary_score=" + str(baseline["scores"]["primary_score"]))
PY

"$PY" - "$VENDOR_ROOT" <<'PY'
import sys
from pathlib import Path

vendor = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(vendor / "cruxeval/official_cruxeval/evaluation"))
import utils_general  # noqa: F401

import evalplus  # noqa: F401

sys.path.insert(0, str(vendor / "bigcodebench/official_bigcodebench"))
from bigcodebench import eval as bigcodebench_eval  # noqa: F401

sys.path.insert(0, str(vendor / "livecodebench/official_livecodebench"))
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics  # noqa: F401

print("bundled_scorer_imports=ok")
PY

echo "evaluator_preflight=ok"
