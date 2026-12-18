#!/usr/bin/env bash

forbid_base_model_eval() {
  local model="${1:-}"
  local control_python="${2:-}"
  local task_config="${3:-/run/task_config.json}"

  [[ -n "$model" ]] || {
    echo "MODEL is required; implicit Base-model evaluation is forbidden" >&2
    return 2
  }
  [[ -x "$control_python" ]] || {
    echo "bundled evaluator Python is required for Base-model protection" >&2
    return 2
  }
  [[ -f "$task_config" ]] || {
    echo "task_config.json is required for Base-model protection: $task_config" >&2
    return 2
  }

  "$control_python" - "$task_config" "$model" <<'PY'
import json
import os
import re
import sys

config_path, model = sys.argv[1:]
try:
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
except (OSError, json.JSONDecodeError) as exc:
    raise SystemExit(f"cannot read task_config.json for Base-model protection: {exc}")

model_id = config.get("base_model", {}).get("id")
if not isinstance(model_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", model_id):
    raise SystemExit("task_config.json has an invalid base_model.id")


def is_within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath((path, root)) == root
    except ValueError:
        return False


model_paths = {
    os.path.abspath(os.path.normpath(model)),
    os.path.realpath(model),
}
base_roots = {
    f"/run/checkpoints/base_models/{model_id}",
    f"/checkpoints/base_models/{model_id}",
    f"/run/models/{model_id}",
    f"/models/{model_id}",
    f"/base-models/{model_id}",
}
base_paths = {
    candidate
    for root in base_roots
    for candidate in (os.path.abspath(root), os.path.realpath(root))
}

parts = [part for part in os.path.normpath(model).split(os.sep) if part]
names_base_tree = any(
    parts[index : index + 2] == ["base-models", model_id]
    for index in range(max(0, len(parts) - 1))
)
for model_path in model_paths:
    if model == model_id or names_base_tree or any(
        is_within(model_path, root) for root in base_paths
    ):
        raise SystemExit(
            "Base-model evaluation is forbidden; use the operator-supplied baseline"
        )
PY
}
