#!/usr/bin/env bash
set -euo pipefail

run_root="${1:-/run}"
python3 - "$run_root" <<'PY'
import pathlib
import sys

run_root = pathlib.Path(sys.argv[1])
runtime_root = run_root / "references/tool_runtime"
required = (
    "work-daily/20260628/run_bfcl_qwen_native_tools_profiled.py",
    "work-daily/20260624/run_bfcl_qwen_native_tools_mini.py",
    "datasets/tool-use/eval/run_bfcl_official_openrouter_mini.py",
    "datasets/tool-use/eval/run_bfcl_qwenxml_native_mini.py",
)
for rel in required:
    if not (runtime_root / rel).is_file():
        raise SystemExit(f"missing fixed BFCL runner: {runtime_root / rel}")
encoder = run_root / "references/bfcl_encoder/all-MiniLM-L6-v2"
if not encoder.is_dir():
    encoder = run_root / "cache/models/all-MiniLM-L6-v2"
if not encoder.is_dir():
    raise SystemExit(f"missing memory encoder directory: {encoder}")
PY
