#!/usr/bin/env python3
"""Import labeled cross-run context into a target task configuration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from run_evidence import public_value


MAX_EVIDENCE_BYTES = 256 * 1024
MAX_REPORT_BYTES = 64 * 1024


def load_bounded_json(path: Path, limit: int, label: str, required: bool):
    if not path.is_file():
        if required:
            raise SystemExit(f"{label} not found: {path}")
        return {}
    size = path.stat().st_size
    if size > limit:
        raise SystemExit(f"{label} exceeds {limit} byte import limit: {size}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{label} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise SystemExit(f"{label} must be a JSON object")
    return value


def labeled_claim(report: dict, key: str):
    value = report.get(key, [])
    if value is None:
        return []
    if not isinstance(value, (list, dict)):
        raise SystemExit(f"run report {key} must be a list or object")
    return value


def import_context(
    target_config_path: Path,
    source_run_dir: Path,
    evidence_path: Path,
    report_path: Path,
):
    target = load_bounded_json(
        target_config_path,
        MAX_EVIDENCE_BYTES,
        "target task config",
        required=True,
    )
    evidence = load_bounded_json(
        evidence_path,
        MAX_EVIDENCE_BYTES,
        "source run evidence",
        required=True,
    )
    if evidence.get("artifact_type") != "host_observed_run_evidence":
        raise SystemExit("source run evidence has an unexpected artifact_type")
    observed = evidence.get("observed_facts")
    if not isinstance(observed, dict):
        raise SystemExit("source run evidence has no observed_facts object")

    report = load_bounded_json(
        report_path,
        MAX_REPORT_BYTES,
        "source run report",
        required=False,
    )
    context = {
        "observed_facts": observed,
        "diagnoses_and_inferences": labeled_claim(
            report, "diagnoses_and_inferences"
        ),
        "untested_recommendations": labeled_claim(
            report, "untested_recommendations"
        ),
    }
    target["prior_run_context"] = public_value(source_run_dir, context)

    temporary = target_config_path.with_name(target_config_path.name + ".tmp")
    temporary.write_text(
        json.dumps(target, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target_config_path)
    return target["prior_run_context"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-config", required=True)
    parser.add_argument("--source-run-dir", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    context = import_context(
        Path(args.target_config),
        Path(args.source_run_dir).resolve(),
        Path(args.evidence),
        Path(args.report),
    )
    print(json.dumps(context, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
