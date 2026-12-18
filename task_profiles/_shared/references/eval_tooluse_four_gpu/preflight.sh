#!/usr/bin/env bash
set -euo pipefail

report="${POSTTRAIN_EVAL_PREFLIGHT_REPORT:?POSTTRAIN_EVAL_PREFLIGHT_REPORT is required}"

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "missing required file: $path" >&2
    exit 2
  fi
}

require_dir() {
  local path="$1"
  if [[ ! -d "$path" ]]; then
    echo "missing required directory: $path" >&2
    exit 2
  fi
}

require_file "${POSTTRAIN_EVALUATION_SCRIPT:?POSTTRAIN_EVALUATION_SCRIPT is required}"
require_file "$(dirname "$POSTTRAIN_EVALUATION_SCRIPT")/prepare_full_eval_deps.sh"
require_file "$(dirname "$POSTTRAIN_EVALUATION_SCRIPT")/requirements-core.txt"
require_file "$(dirname "$POSTTRAIN_EVALUATION_SCRIPT")/requirements-full.txt"

run_dir="$(cd "$(dirname "$POSTTRAIN_EVALUATION_SCRIPT")/../.." && pwd)"
require_dir "$run_dir/references/bfcl_v4"
require_dir "$run_dir/references/tau3_bench_eval"
require_file "$run_dir/references/tool_runtime/work-daily/20260628/run_bfcl_qwen_native_tools_profiled.py"
require_file "$run_dir/references/tool_runtime/datasets/tool-use/eval/run_bfcl_official_openrouter_mini.py"
require_dir "$run_dir/references/tool_runtime/datasets/tool-use/eval/bfcl/bfcl_eval"
require_file "$run_dir/references/eval_tooluse/run_tau_clean_tools_accounted_host.sh"
require_file "$run_dir/references/eval_tooluse/summarize_tau_full.py"
require_file "$run_dir/references/eval_tooluse/eval_tau_clean_tools_host.sh"
require_file "$run_dir/references/eval_tooluse/preflight_bfcl_runner_assets.sh"
python3 - "$run_dir" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1]) / "references/tool_runtime"
required = [
 "work-daily/20260628/run_bfcl_qwen_native_tools_profiled.py",
 "work-daily/20260624/run_bfcl_qwen_native_tools_mini.py",
 "datasets/tool-use/eval/run_bfcl_official_openrouter_mini.py",
 "datasets/tool-use/eval/run_bfcl_qwenxml_native_mini.py",
]
for name in required:
    if not (root / name).is_file():
        raise SystemExit(f"missing fixed BFCL runner: {name}")
PY

if [[ -d "$run_dir/references/bfcl_encoder/all-MiniLM-L6-v2" ]]; then
  memory_encoder="$run_dir/references/bfcl_encoder/all-MiniLM-L6-v2"
else
  memory_encoder="$run_dir/cache/models/all-MiniLM-L6-v2"
fi
memory_manifest="$memory_encoder/.posttrain-fixed-asset.json"
require_dir "$memory_encoder"
require_file "$memory_manifest"
require_file "$memory_encoder/model.safetensors"
require_file "$memory_encoder/config.json"
require_file "$memory_encoder/tokenizer.json"

python3 - "$memory_manifest" "$memory_encoder" <<'PY'
import hashlib
import json
import pathlib
import sys

manifest_path = pathlib.Path(sys.argv[1])
root = pathlib.Path(sys.argv[2])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
expected = {
    "repo_id": "sentence-transformers/all-MiniLM-L6-v2",
    "revision": "c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
    "embedding_dimension": 384,
    "files": {
        "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
        "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
        "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    },
}
for key in ("repo_id", "revision", "embedding_dimension"):
    if manifest.get(key) != expected[key]:
        raise SystemExit(f"BFCL memory encoder manifest mismatch for {key}")
for name, wanted in expected["files"].items():
    digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if digest != wanted or manifest.get("files", {}).get(name) != wanted:
        raise SystemExit(f"BFCL memory encoder hash mismatch for {name}")
PY

python3 - "$report" "$memory_manifest" <<'PY'
import json
import sys

with open(sys.argv[2], encoding="utf-8") as f:
    memory_asset = json.load(f)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(
        {
            "status": "ok",
            "bfcl_profile": "full_no_web",
            "tau_domains": ["airline", "retail"],
            "checks": {
                "immutable_eval_script": True,
                "bfcl_runner_packaged": True,
                "bfcl_memory_encoder_pinned": True,
                "tau_eval_packaged": True,
            },
            "fixed_assets": [memory_asset],
        },
        f,
        ensure_ascii=False,
        sort_keys=True,
    )
    f.write("\n")
PY
