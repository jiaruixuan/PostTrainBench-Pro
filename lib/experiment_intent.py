#!/usr/bin/env python3
"""Validate a minimal, decision-relevant experiment intent before training."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
MAX_INTENT_BYTES = 64 * 1024
MAX_TASK_CONFIG_BYTES = 4 * 1024 * 1024


def intent_template() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "hypothesis": "REPLACE with the testable hypothesis",
        "intervention": {"material_change": "REPLACE with the intervention"},
        "decision_use": {
            "uncertainty": "REPLACE with the uncertainty this experiment resolves",
            "if_supported": "REPLACE with the action if supported",
            "if_refuted": "REPLACE with a different action if refuted",
            "if_inconclusive": "REPLACE with the action if inconclusive",
        },
        "budget": {
            "max_total_gpu_hours": 1.0,
            "includes": ["training", "adaptive evaluation"],
        },
    }


class IntentError(Exception):
    pass


def read_object(path: Path, label: str, max_bytes: int = MAX_INTENT_BYTES) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise IntentError(f"{label} is missing: {path}") from exc
    if size > max_bytes:
        raise IntentError(f"{label} exceeds {max_bytes} bytes")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise IntentError(f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise IntentError(f"{label} must be a JSON object")
    return value


def nonempty_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IntentError(f"{field} must be a non-empty string")
    return value.strip()


def nonempty_value(value: Any, field: str) -> Any:
    if value is None or value == "" or value == [] or value == {}:
        raise IntentError(f"{field} must describe a material intervention")
    return value


def policy_enabled(config: dict[str, Any]) -> bool:
    memory = config.get("experiment_memory")
    if memory is None:
        return False
    if not isinstance(memory, dict):
        raise IntentError("task_config experiment_memory must be a JSON object")
    required = memory.get("require_intent_before_training", False)
    if not isinstance(required, bool):
        raise IntentError(
            "experiment_memory.require_intent_before_training must be boolean"
        )
    return required


def validate_intent(value: dict[str, Any]) -> dict[str, Any]:
    if value.get("schema_version") != SCHEMA_VERSION:
        raise IntentError(
            f"experiment_intent schema_version must be {SCHEMA_VERSION}"
        )
    nonempty_text(value.get("hypothesis"), "hypothesis")
    nonempty_value(value.get("intervention"), "intervention")

    decision = value.get("decision_use")
    if not isinstance(decision, dict):
        raise IntentError("decision_use must be a JSON object")
    nonempty_text(decision.get("uncertainty"), "decision_use.uncertainty")
    actions = [
        nonempty_text(decision.get(field), f"decision_use.{field}")
        for field in ("if_supported", "if_refuted", "if_inconclusive")
    ]
    if len({action.casefold() for action in actions}) < 2:
        raise IntentError(
            "experiment is not decision-relevant: all outcome branches take the same action"
        )

    budget = value.get("budget")
    if not isinstance(budget, dict):
        raise IntentError("budget must be a JSON object")
    maximum = budget.get("max_total_gpu_hours")
    if (
        isinstance(maximum, bool)
        or not isinstance(maximum, (int, float))
        or not math.isfinite(float(maximum))
        or float(maximum) <= 0
    ):
        raise IntentError("budget.max_total_gpu_hours must be a positive number")
    includes = budget.get("includes")
    if (
        not isinstance(includes, list)
        or not includes
        or not all(isinstance(item, str) and item.strip() for item in includes)
    ):
        raise IntentError("budget.includes must be a non-empty string list")
    return value


def validate_run(run_dir: Path) -> dict[str, Any] | None:
    run_dir = run_dir.resolve()
    config = read_object(
        run_dir / "task_config.json", "task_config", MAX_TASK_CONFIG_BYTES
    )
    if not policy_enabled(config):
        return None
    intent = run_dir / "workspace/experiment_intent.json"
    if intent.is_symlink():
        raise IntentError("experiment_intent.json must not be a symlink")
    return validate_intent(read_object(intent, "experiment_intent.json"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("template", "validate"))
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    if args.action == "template":
        print(json.dumps(intent_template(), indent=2, sort_keys=True))
        return 0
    try:
        value = validate_run(Path(args.run_dir))
    except IntentError as exc:
        parser.exit(2, f"experiment intent error: {exc}\n")
    print(
        "experiment intent policy disabled"
        if value is None
        else "experiment intent ready"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
