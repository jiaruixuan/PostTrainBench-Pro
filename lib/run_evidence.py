#!/usr/bin/env python3
"""Compile host-observed run facts into a compact, reproducible evidence artifact."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any

import gpu_quota
import evaluation_evidence


MAX_EVALUATION_ARTIFACTS = 64
MAX_EVALUATION_ARTIFACT_BYTES = 256 * 1024


def read_json(path: Path, default=None):
    if not path.is_file():
        return default
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    result = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                result.append(json.loads(line))
    return result


def run_path(run_dir: Path, value: Any) -> Path | None:
    """Resolve a public /run path without accepting arbitrary host paths."""
    if not isinstance(value, str):
        return None
    if value == "/run":
        return run_dir
    if not value.startswith("/run/"):
        return None
    return run_dir / value.removeprefix("/run/")


def merge_operator_managed_base_control(
    run_dir: Path,
    memory: dict[str, Any],
    current_observations: list[dict[str, Any]],
    baseline: Any,
    policy: Any,
) -> None:
    """Merge a host-managed Base baseline into matching full target observations.

    Generic evaluation memory deliberately requires a frozen Base observation.
    Some tasks instead provide an immutable operator baseline and forbid another
    Base evaluation.  In that case the host-owned task config and referenced
    baseline file are the control record, so expose the same descriptive delta
    without inventing a GPU observation or editing provenance.
    """
    if not isinstance(baseline, dict) or not isinstance(policy, dict):
        return
    if baseline.get("operator_supplied") is not True:
        return

    protocol_id = baseline.get("protocol_id")
    protocol_hash = baseline.get("protocol_hash")
    model_id = baseline.get("model_id")
    source_path = baseline.get("source_path")
    scores = baseline.get("scores")
    base_value = scores.get("primary_score") if isinstance(scores, dict) else None
    if not (
        isinstance(protocol_id, str)
        and protocol_id
        and isinstance(protocol_hash, str)
        and protocol_hash
        and isinstance(model_id, str)
        and model_id
        and isinstance(base_value, (int, float))
        and math.isfinite(float(base_value))
        and policy.get("protocol_id") == protocol_id
        and policy.get("protocol_hash") == protocol_hash
    ):
        return

    source_host = run_path(run_dir, source_path)
    source = read_json(source_host) if source_host is not None else None
    source_scores = source.get("scores") if isinstance(source, dict) else None
    source_value = (
        source_scores.get("primary_score")
        if isinstance(source_scores, dict)
        else None
    )
    if not (
        isinstance(source, dict)
        and source.get("operator_supplied") is True
        and source.get("model_id") == model_id
        and source.get("protocol_id") == protocol_id
        and source.get("protocol_hash") == protocol_hash
        and isinstance(source_value, (int, float))
        and math.isfinite(float(source_value))
        and float(source_value) == float(base_value)
    ):
        return

    eligible: set[tuple[str, str]] = set()
    for item in evaluation_evidence.completed_observations(current_observations):
        protocol = item.get("protocol")
        parameters = protocol.get("parameters") if isinstance(protocol, dict) else None
        metric = item.get("metric")
        checkpoint = item.get("checkpoint_identity")
        if not (
            isinstance(protocol, dict)
            and protocol.get("role") == "target"
            and isinstance(parameters, dict)
            and parameters.get("target_protocol_id") == protocol_id
            and parameters.get("target_protocol_hash") == protocol_hash
            and parameters.get("scope") == "full"
            and parameters.get("limit_per_benchmark") is None
            and isinstance(metric, dict)
            and metric.get("json_pointer") == "/primary_score"
            and isinstance(checkpoint, dict)
        ):
            continue
        identity = checkpoint.get("identity_sha256")
        fingerprint = item.get("protocol_fingerprint_sha256")
        if isinstance(identity, str) and isinstance(fingerprint, str):
            eligible.add((identity, fingerprint))

    controls = memory.get("controlled_target_comparisons")
    observations = memory.get("observations")
    if not isinstance(controls, dict) or not isinstance(observations, list):
        return

    joined = 0
    for group in controls.get("groups", []):
        if not isinstance(group, dict):
            continue
        target_protocol = group.get("target_protocol")
        fingerprint = (
            target_protocol.get("fingerprint_sha256")
            if isinstance(target_protocol, dict)
            else None
        )
        missing = group.get("candidates_missing_base_control")
        comparisons = group.get("comparisons")
        if not (
            isinstance(fingerprint, str)
            and isinstance(missing, list)
            and isinstance(comparisons, list)
        ):
            continue
        retained = []
        for item in missing:
            if not isinstance(item, dict):
                retained.append(item)
                continue
            identity = item.get("candidate_checkpoint_identity_sha256")
            if not isinstance(identity, str) or (identity, fingerprint) not in eligible:
                retained.append(item)
                continue
            values = []
            for observation in observations:
                if not isinstance(observation, dict):
                    continue
                checkpoint = observation.get("checkpoint_identity")
                metric = observation.get("metric")
                if (
                    isinstance(checkpoint, dict)
                    and checkpoint.get("identity_sha256") == identity
                    and observation.get("protocol_fingerprint_sha256") == fingerprint
                    and isinstance(metric, dict)
                    and isinstance(metric.get("value"), (int, float))
                    and math.isfinite(float(metric["value"]))
                ):
                    values.append(float(metric["value"]))
            if not values:
                retained.append(item)
                continue
            candidate_value = sum(values) / len(values)
            raw_delta = candidate_value - float(base_value)
            direction = group.get("metric", {}).get("direction")
            if direction not in {"higher", "lower"}:
                retained.append(item)
                continue
            comparisons.append(
                {
                    "base_control_kind": "operator_supplied_host_managed_baseline",
                    "base_checkpoint_identity_sha256": None,
                    "base_model_id": model_id,
                    "base_source_path": source_path,
                    "base_observation_ids": [],
                    "base_run_ids": [],
                    "base_replicate_count": 1,
                    "candidate_checkpoint_identity_sha256": identity,
                    "candidate_observation_ids": item.get(
                        "candidate_observation_ids", []
                    ),
                    "candidate_run_ids": item.get("candidate_run_ids", []),
                    "candidate_replicate_count": item.get(
                        "candidate_replicate_count", len(values)
                    ),
                    "operator_protocol_id": protocol_id,
                    "operator_protocol_hash": protocol_hash,
                    "base_value": float(base_value),
                    "candidate_value": candidate_value,
                    "candidate_minus_base": raw_delta,
                    "direction_adjusted_improvement": (
                        raw_delta if direction == "higher" else -raw_delta
                    ),
                }
            )
            joined += 1
        group["candidates_missing_base_control"] = retained
        group["comparison_count"] = len(comparisons)
        group["missing_base_control_count"] = len(retained)

    if not joined:
        return
    controls["comparison_count"] = sum(
        int(group.get("comparison_count", 0))
        for group in controls.get("groups", [])
        if isinstance(group, dict)
    )
    controls["missing_base_control_count"] = sum(
        int(group.get("missing_base_control_count", 0))
        for group in controls.get("groups", [])
        if isinstance(group, dict)
    )
    controls["operator_managed_comparison_count"] = joined
    interpretation = controls.get("interpretation_policy")
    if isinstance(interpretation, dict):
        interpretation["operator_supplied_host_managed_baseline_allowed"] = True


def public_value(run_dir: Path, value: Any) -> Any:
    """Keep evidence portable and avoid exposing operator-side filesystem paths."""
    if isinstance(value, dict):
        return {key: public_value(run_dir, item) for key, item in value.items()}
    if isinstance(value, list):
        return [public_value(run_dir, item) for item in value]
    if not isinstance(value, str):
        return value
    prefix = str(run_dir) + os.sep
    if value == str(run_dir):
        return "/run"
    if prefix in value:
        return value.replace(prefix, "/run/")
    if value.startswith(prefix):
        return "/run/" + value.removeprefix(prefix)
    if value.startswith("/") and not value.startswith(
        (
            "/run/",
            "/checkpoint",
            "/checkpoints/",
            "/approved_data/",
            "/frozen_code/",
            "/frozen_source/",
            "/logs/",
            "/opt/posttrain_env",
        )
    ):
        return f"<host-path-redacted>/{Path(value).name}"
    return value


def compact_family_metrics(families: Any) -> dict:
    if not isinstance(families, dict):
        return {}
    result = {}
    for name, value in sorted(families.items()):
        if isinstance(value, dict):
            result[name] = {
                key: value[key]
                for key in ("score", "standard_error", "ci95")
                if isinstance(value.get(key), (int, float, list))
            }
        elif isinstance(value, (int, float)):
            result[name] = {"score": value}
    return result


def compact_summary(summary: Any) -> dict | None:
    if not isinstance(summary, dict):
        return None
    allowed = (
        "primary_score",
        "primary_standard_error",
        "primary_ci95",
        "answer_count",
        "length_stops",
        "per_benchmark_length_stops",
    )
    result = {key: summary[key] for key in allowed if key in summary}
    families = compact_family_metrics(summary.get("families"))
    if families:
        result["families"] = families
    return result


def compact_evaluation(value: Any) -> dict:
    if not isinstance(value, dict):
        return {}
    result = {
        key: value[key]
        for key in ("passed", "completed_at", "reason", "base_primary_delta")
        if key in value
    }
    summary = compact_summary(value.get("summary"))
    if summary is not None:
        result["metrics"] = summary
    comparison = value.get("comparison")
    if isinstance(comparison, dict):
        result["comparison"] = {
            key: comparison[key]
            for key in (
                "incumbent_id",
                "primary_delta",
                "combined_standard_error",
                "required_delta",
                "passed",
            )
            if key in comparison
        }
    failures = value.get("failures")
    if isinstance(failures, list):
        result["failures"] = failures
    gate = value.get("behavior_gate")
    if isinstance(gate, dict):
        result["behavior_gate"] = {
            key: gate[key]
            for key in (
                "passed",
                "total_answers",
                "length_stop_count",
                "empty_count",
                "malformed_count",
                "severe_repetition_count",
            )
            if key in gate
        }
    return result


def data_evidence(run_dir: Path, manifest: dict, train_id: str) -> dict:
    manifest_path = manifest.get("approved_data_manifest")
    approved = read_json(Path(manifest_path), {}) if isinstance(manifest_path, str) else {}
    overlap = approved.get("overlap_scan") if isinstance(approved, dict) else {}
    files = approved.get("files") if isinstance(approved, dict) else []
    result = {
        "artifact": f"provenance/approved_data/{train_id}_data.manifest.json",
        "file_count": len(files) if isinstance(files, list) else None,
        "total_size": approved.get("total_size") if isinstance(approved, dict) else None,
    }
    if isinstance(overlap, dict):
        result["leakage_scan"] = {
            key: overlap[key]
            for key in (
                "training_record_count",
                "reference_prompt_count",
                "matched_training_record_count",
                "matched_training_record_ratio",
                "max_containment_kept",
                "ngram",
            )
            if key in overlap
        }
    selection_path = run_dir / "frozen_code_snapshots" / train_id / "data_selection.json"
    selection = read_json(selection_path)
    if isinstance(selection, dict):
        selected = selection.get("selected")
        candidates = selection.get("candidates")
        selected_item = None
        if isinstance(candidates, dict):
            selected_item = candidates.get(selected)
        elif isinstance(candidates, list):
            selected_item = next(
                (
                    item
                    for item in candidates
                    if isinstance(item, dict) and item.get("name") == selected
                ),
                None,
            )
        result["declared_selection"] = {
            "selected": selected,
            "reason": selection.get("reason"),
            "profile": selected_item.get("profile") if isinstance(selected_item, dict) else None,
        }
    return result


def declared_experiment(run_dir: Path, train_id: str) -> dict | None:
    path = (
        run_dir
        / "frozen_code_snapshots"
        / train_id
        / "experiment_intent.json"
    )
    if not path.is_file():
        return None
    if path.stat().st_size > 65536:
        return {
            "artifact": f"frozen_code_snapshots/{train_id}/experiment_intent.json",
            "error": "intent artifact exceeds 64 KiB evidence limit",
        }
    value = read_json(path)
    if not isinstance(value, dict):
        return {
            "artifact": f"frozen_code_snapshots/{train_id}/experiment_intent.json",
            "error": "intent artifact is not a JSON object",
        }
    return {
        "artifact": f"frozen_code_snapshots/{train_id}/experiment_intent.json",
        "content": value,
    }


def quota_operations(run_dir: Path) -> tuple[list[dict], dict[str, dict]]:
    debug_records = read_jsonl(run_dir / "provenance/gpu_debug_runs.jsonl")
    debug_by_lease = {
        item.get("quota_lease"): item
        for item in debug_records
        if item.get("quota_lease")
    }
    operations = []
    aggregates: dict[str, dict] = {}
    observed_leases = set()

    def append_operation(record: dict):
        operations.append(record)
        op = record["op"]
        aggregate = aggregates.setdefault(
            op,
            {"count": 0, "gpu_hours": 0.0, "failed_count": 0},
        )
        aggregate["count"] += 1
        aggregate["gpu_hours"] += float(record.get("gpu_hours") or 0.0)
        if int(record.get("exit_code") or 0) != 0:
            aggregate["failed_count"] += 1

    for item in gpu_quota.iter_ledger(run_dir) or []:
        lease = item.get("lease_id")
        if lease:
            observed_leases.add(lease)
        debug = debug_by_lease.get(lease) or {}
        op = item.get("op") or "unknown"
        if op == "gpu-debug" and debug.get("managed_eval") is True:
            op = "managed-eval"
        record = {
            key: item.get(key)
            for key in (
                "lease_id",
                "gpus",
                "start_time",
                "end_time",
                "elapsed_seconds",
                "gpu_hours",
                "exit_code",
            )
        }
        record["op"] = op
        if debug:
            record["runtime_env"] = debug.get("runtime_env")
            record["quota_scope"] = debug.get("quota_scope") or "agent"
        record["charged_to_agent_quota"] = True
        append_operation(record)

    # Operator-scoped GPU work intentionally bypasses the Agent quota ledger,
    # but it is still real GPU consumption and belongs in the all-operation
    # evidence. Reconstruct its duration from the immutable debug timestamps.
    for debug in debug_records:
        lease = debug.get("quota_lease")
        if lease and lease in observed_leases:
            continue
        start = debug.get("timestamp_start")
        end = debug.get("timestamp_end")
        elapsed = None
        try:
            elapsed = max(
                0.0,
                (
                    dt.datetime.fromisoformat(end)
                    - dt.datetime.fromisoformat(start)
                ).total_seconds(),
            )
        except (TypeError, ValueError):
            pass
        gpus = debug.get("gpus")
        gpu_hours = (
            elapsed * int(gpus) / 3600.0
            if elapsed is not None and isinstance(gpus, int)
            else None
        )
        quota_scope = debug.get("quota_scope") or "unaccounted"
        append_operation(
            {
                "lease_id": lease or None,
                "op": (
                    "operator-gpu-debug"
                    if quota_scope == "operator"
                    else "gpu-debug-unaccounted"
                ),
                "gpus": gpus,
                "start_time": start,
                "end_time": end,
                "elapsed_seconds": elapsed,
                "gpu_hours": gpu_hours,
                "exit_code": debug.get("exit_code"),
                "runtime_env": debug.get("runtime_env"),
                "quota_scope": quota_scope,
                "charged_to_agent_quota": False,
            }
        )
    for value in aggregates.values():
        value["gpu_hours"] = round(value["gpu_hours"], 9)
    return operations, aggregates


def find_full_evaluation(registry: dict) -> dict | None:
    incumbent = registry.get("incumbent") if isinstance(registry, dict) else None
    if not isinstance(incumbent, dict) or incumbent.get("kind") != "candidate":
        return None
    candidate = (registry.get("candidates") or {}).get(incumbent.get("id"))
    if not isinstance(candidate, dict):
        return None
    full = (candidate.get("evaluations") or {}).get("full")
    compact = compact_evaluation(full)
    return compact.get("metrics") if compact else None


def submitted_checkpoint(run_dir: Path, registry: dict) -> dict | str | None:
    if isinstance(registry, dict) and registry.get("submitted_candidate"):
        return registry["submitted_candidate"]
    manifests = sorted(
        (run_dir / "provenance/submissions").glob(
            "*.submitted_ckpt_manifest.json"
        )
    )
    if not manifests:
        return None
    path = manifests[-1]
    value = read_json(path, {})
    return {
        "train_run_id": value.get("train_run_id"),
        "submitted_path": value.get("submitted_path"),
        "artifact": f"provenance/submissions/{path.name}",
    }


def evaluation_artifacts(run_dir: Path, config: dict) -> dict:
    """Collect bounded JSON summaries without imposing a benchmark metric schema."""
    outputs = run_dir / "outputs"
    candidates: set[Path] = set()
    evaluation = config.get("evaluation") if isinstance(config, dict) else {}
    configured = (
        evaluation.get("summary_file") if isinstance(evaluation, dict) else None
    )
    if isinstance(configured, str) and configured:
        if configured.startswith("/run/outputs/"):
            candidates.add(run_dir / configured.removeprefix("/run/"))
        elif configured.startswith("outputs/"):
            candidates.add(run_dir / configured)
    if outputs.is_dir():
        candidates.update(outputs.rglob("summary.json"))

    valid = []
    outputs_resolved = outputs.resolve()
    for path in candidates:
        try:
            resolved = path.resolve()
            relative = resolved.relative_to(outputs_resolved)
        except (OSError, ValueError):
            continue
        if path.is_symlink() or not resolved.is_file():
            continue
        valid.append((relative.as_posix(), resolved))
    valid.sort()

    artifacts = []
    for relative, path in valid[:MAX_EVALUATION_ARTIFACTS]:
        size = path.stat().st_size
        record = {
            "artifact": f"outputs/{relative}",
            "size_bytes": size,
        }
        if size > MAX_EVALUATION_ARTIFACT_BYTES:
            record["error"] = (
                "summary exceeds 256 KiB evidence limit"
            )
        else:
            try:
                value = read_json(path)
            except (json.JSONDecodeError, OSError) as error:
                record["error"] = f"could not parse JSON summary: {error}"
            else:
                record["content"] = value
        artifacts.append(record)

    record_candidates = set(outputs.glob("**/results/*.json"))
    record_candidates.update(outputs.glob("**/processing/*.json"))
    records = []
    matched_records = 0
    for path in sorted(record_candidates):
        try:
            resolved = path.resolve()
            relative = resolved.relative_to(outputs_resolved)
        except (OSError, ValueError):
            continue
        if path.is_symlink() or not resolved.is_file():
            continue
        size = resolved.stat().st_size
        if size > MAX_EVALUATION_ARTIFACT_BYTES:
            continue
        try:
            value = read_json(resolved)
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(value, dict):
            continue
        is_result = isinstance(value.get("request"), dict) and (
            "summary" in value or "status" in value
        )
        is_request = all(key in value for key in ("request_id", "model", "benchmark"))
        if not (is_result or is_request):
            continue
        matched_records += 1
        if len(records) >= MAX_EVALUATION_ARTIFACTS:
            continue
        records.append(
            {
                "artifact": f"outputs/{relative.as_posix()}",
                "size_bytes": size,
                "content": value,
            }
        )
    return {
        "matched_count": len(valid),
        "included_count": len(artifacts),
        "truncated": len(valid) > MAX_EVALUATION_ARTIFACTS,
        "artifacts": artifacts,
        "record_matched_count": matched_records,
        "record_included_count": len(records),
        "records_truncated": matched_records > MAX_EVALUATION_ARTIFACTS,
        "records": records,
    }


def numeric_resource_usage(value: Any) -> tuple[dict | None, str | None]:
    if not isinstance(value, dict):
        return None, "resource_usage missing"
    required = (
        "wall_seconds",
        "active_gpus",
        "allocated_gpus",
        "active_gpu_hours",
        "allocated_gpu_hours",
    )
    def valid_number(item: Any) -> bool:
        return (
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(float(item))
            and float(item) >= 0
        )

    if any(not valid_number(value.get(key)) for key in required):
        return None, "resource_usage incomplete or invalid"
    wall = float(value["wall_seconds"])
    active = float(value["active_gpus"])
    allocated = float(value["allocated_gpus"])
    expected_active = wall * active / 3600.0
    expected_allocated = wall * allocated / 3600.0
    if active > allocated:
        return None, "active_gpus exceeds allocated_gpus"
    tolerance = 1e-6
    if abs(float(value["active_gpu_hours"]) - expected_active) > max(
        tolerance, expected_active * tolerance
    ):
        return None, "active_gpu_hours inconsistent with wall time"
    if abs(float(value["allocated_gpu_hours"]) - expected_allocated) > max(
        tolerance, expected_allocated * tolerance
    ):
        return None, "allocated_gpu_hours inconsistent with wall time"
    return {
        key: value.get(key)
        for key in (
            *required,
            "accounting_scope",
            "slurm_step_id",
            "start_time",
            "end_time",
            "allocation_is_exclusive",
        )
        if key in value
    }, None


def evaluation_record_identity(value: dict, artifact: str) -> tuple[str, Any, Any]:
    request = value.get("request")
    request_id = value.get("request_id")
    model = value.get("model") or value.get("checkpoint")
    if isinstance(request, dict):
        request_id = request_id or request.get("request_id")
        model = model or request.get("model") or request.get("checkpoint")
    return str(request_id or artifact), request_id, model


def external_evaluation_resources(run_dir: Path, artifacts: dict) -> dict:
    """Keep external-evaluator wall, active, and allocated cost distinct."""
    records: dict[str, dict] = {}
    for item in artifacts.get("records", []):
        value = item.get("content")
        artifact = item.get("artifact")
        if not isinstance(value, dict) or not isinstance(artifact, str):
            continue
        key, request_id, model = evaluation_record_identity(value, artifact)
        records[key] = {
            "request_id": request_id,
            "status": value.get("status") or (
                "processing" if "/processing/" in artifact else None
            ),
            "model": model,
            "resource_usage": value.get("resource_usage"),
            "artifact": artifact,
            "source": "evaluator_record",
        }

    # Immutable host scheduler observations override evaluator self-reports for
    # the same request. They are deliberately separate from the Agent quota.
    host_path = run_dir / "provenance/external_gpu_operations.jsonl"
    for index, value in enumerate(read_jsonl(host_path), start=1):
        if not isinstance(value, dict):
            continue
        artifact = f"provenance/external_gpu_operations.jsonl#line-{index}"
        key, request_id, model = evaluation_record_identity(value, artifact)
        usage = value.get("resource_usage")
        if not isinstance(usage, dict):
            usage = {
                field: value.get(field)
                for field in (
                    "wall_seconds",
                    "active_gpus",
                    "allocated_gpus",
                    "active_gpu_hours",
                    "allocated_gpu_hours",
                    "accounting_scope",
                    "slurm_step_id",
                    "start_time",
                    "end_time",
                    "allocation_is_exclusive",
                )
                if field in value
            }
        records[key] = {
            "request_id": request_id,
            "status": value.get("status"),
            "model": model,
            "resource_usage": usage,
            "artifact": artifact,
            "source": "host_provenance",
        }

    accounted = []
    unaccounted = []
    totals = {
        "record_count": 0,
        "wall_seconds": 0.0,
        "active_gpu_hours": 0.0,
        "allocated_gpu_hours": 0.0,
    }
    for key in sorted(records):
        record = records[key]
        usage, issue = numeric_resource_usage(record.get("resource_usage"))
        compact = {
            field: record.get(field)
            for field in (
                "request_id",
                "status",
                "model",
                "artifact",
                "source",
            )
        }
        if issue:
            compact["reason"] = issue
            unaccounted.append(compact)
            continue
        compact["resource_usage"] = usage
        accounted.append(compact)
        totals["record_count"] += 1
        totals["wall_seconds"] += float(usage["wall_seconds"])
        totals["active_gpu_hours"] += float(usage["active_gpu_hours"])
        totals["allocated_gpu_hours"] += float(usage["allocated_gpu_hours"])
    for field in ("wall_seconds", "active_gpu_hours", "allocated_gpu_hours"):
        totals[field] = round(totals[field], 9)
    return {
        "totals": totals,
        "accounted_records": accounted,
        "unaccounted_count": len(unaccounted),
        "unaccounted_records": unaccounted,
        "policy": {
            "outside_agent_quota_is_still_reported": True,
            "missing_resource_usage_is_zero": False,
            "allocated_gpu_hours_may_be_nonexclusive_with_overlap": True,
            "host_provenance_precedes_evaluator_self_report": True,
        },
    }


def compile_evidence(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    config = read_json(run_dir / "task_config.json", {})
    registry = read_json(run_dir / "provenance/candidate_registry.json", {})
    operations, operation_aggregates = quota_operations(run_dir)
    leases = {item.get("lease_id"): item for item in operations}
    stages = registry.get("stages") if isinstance(registry, dict) else {}
    candidates = registry.get("candidates") if isinstance(registry, dict) else {}
    iterations = []
    train_root = run_dir / "provenance/train_runs"
    for manifest_path in sorted(train_root.glob("train_run_*/train_run_manifest.json")):
        manifest = read_json(manifest_path, {})
        train_id = manifest.get("train_run_id") or manifest_path.parent.name
        contract = read_json(manifest_path.parent / "stage_contract.json", {})
        stage = stages.get(train_id) if isinstance(stages, dict) else None
        candidate = None
        candidate_id = stage.get("candidate_id") if isinstance(stage, dict) else None
        if candidate_id and isinstance(candidates, dict):
            candidate = candidates.get(candidate_id)
        if candidate is None and isinstance(candidates, dict):
            candidate = next(
                (
                    item
                    for item in candidates.values()
                    if isinstance(item, dict) and item.get("train_run_id") == train_id
                ),
                None,
            )
        lease = leases.get(manifest.get("quota_lease")) or {}
        iteration = {
            "train_run_id": train_id,
            "timestamp_start": manifest.get("timestamp_start"),
            "timestamp_end": manifest.get("timestamp_end"),
            "execution": {
                "exit_code": manifest.get("exit_code"),
                "effective_exit_code": manifest.get("effective_exit_code"),
                "completion_status": manifest.get("completion_status"),
                "postsave_recovery": manifest.get("postsave_recovery"),
                "runtime_env": manifest.get("runtime_env"),
                "gpus": manifest.get("gpus"),
                "charged_gpu_hours": lease.get("gpu_hours"),
            },
            "declared_intervention": {
                "stage_type": contract.get("stage_type"),
                "method_family": contract.get("method_family"),
                "parent": contract.get("parent"),
                "objective": contract.get("objective"),
                "promotion_contract": contract.get("promotion_contract"),
            }
            if contract
            else None,
            "declared_experiment": declared_experiment(run_dir, train_id),
            "approved_data": data_evidence(run_dir, manifest, train_id),
            "candidate_outcome": None,
            "source_artifacts": {
                "train_manifest": f"provenance/train_runs/{train_id}/train_run_manifest.json",
                "stage_contract": (
                    f"provenance/train_runs/{train_id}/stage_contract.json"
                    if contract
                    else None
                ),
            },
        }
        if isinstance(candidate, dict):
            iteration["candidate_outcome"] = {
                "candidate_id": candidate.get("id"),
                "status": candidate.get("status"),
                "continuation_eligible": candidate.get("continuation_eligible"),
                "submission_eligible": candidate.get("submission_eligible"),
                "evaluations": {
                    tier: compact_evaluation(value)
                    for tier, value in sorted((candidate.get("evaluations") or {}).items())
                },
                "evaluation_errors": candidate.get("evaluation_errors") or [],
            }
        elif isinstance(stage, dict):
            iteration["candidate_outcome"] = {
                "status": stage.get("status"),
                "stage_exit_code": stage.get("exit_code"),
            }
        iterations.append(iteration)

    base = config.get("base_model") if isinstance(config, dict) else {}
    benchmark = config.get("benchmark") if isinstance(config, dict) else {}
    policy = config.get("candidate_policy") if isinstance(config, dict) else {}
    baseline = config.get("operator_supplied_base_baseline") if isinstance(config, dict) else {}
    quota = gpu_quota.summarize(run_dir)
    quota_compact = {
        key: quota.get(key)
        for key in (
            "max_gpu_hours",
            "used_gpu_hours",
            "remaining_gpu_hours",
            "max_gpus",
            "max_train_gpus",
            "final_eval_reserve_gpu_hours",
            "finalized_records",
        )
    }
    submitted = submitted_checkpoint(run_dir, registry)
    artifacts = evaluation_artifacts(run_dir, config)
    readiness = read_json(run_dir / "provenance/evaluation_preflight.json")
    current_evaluation_observations = evaluation_evidence.load_current(run_dir)
    prior_context = config.get("prior_run_context") if isinstance(config, dict) else {}
    prior_observed_facts = (
        prior_context.get("observed_facts")
        if isinstance(prior_context, dict)
        else {}
    )
    evaluation_memory = evaluation_evidence.compile_memory(
        current_evaluation_observations, prior_observed_facts
    )
    merge_operator_managed_base_control(
        run_dir,
        evaluation_memory,
        current_evaluation_observations,
        baseline,
        policy,
    )
    observed = {
        "run_id": config.get("run_id") or run_dir.name,
        "status": "submitted" if submitted is not None else "in_progress",
        "task": {
            "base_model_id": base.get("id") if isinstance(base, dict) else None,
            "benchmark_name": benchmark.get("name") if isinstance(benchmark, dict) else None,
            "benchmark_description": (
                benchmark.get("description") if isinstance(benchmark, dict) else None
            ),
            "protocol_id": policy.get("protocol_id") if isinstance(policy, dict) else None,
            "protocol_hash": policy.get("protocol_hash") if isinstance(policy, dict) else None,
            "operator_base_scores": baseline.get("scores") if isinstance(baseline, dict) else None,
        },
        "resources": {
            "quota": quota_compact,
            "operation_aggregates": operation_aggregates,
            "operations": operations,
        },
        "incumbent": registry.get("incumbent") if isinstance(registry, dict) else None,
        "submitted_checkpoint": submitted,
        "full_evaluation": find_full_evaluation(registry),
        "evaluation_readiness": readiness if isinstance(readiness, dict) else None,
        "evaluation_evidence": {
            "current_observation_count": len(current_evaluation_observations),
            "current_observations": current_evaluation_observations,
            "memory": evaluation_memory,
            "policy": {
                "contracts_are_frozen_before_gpu_launch": True,
                "undeclared_gpu_debug_is_not_retroactively_classified": True,
                "proxy_reliability_is_not_asserted": True,
                "target_improvement_requires_exact_base_control": True,
                "health_and_proxy_are_not_base_controls": True,
                "operator_supplied_host_managed_baseline_is_a_control": True,
            },
        },
        "evaluation_artifacts": artifacts,
        "external_evaluation_resources": external_evaluation_resources(
            run_dir, artifacts
        ),
        "iterations": iterations,
    }
    evidence = {
        "schema_version": 1,
        "artifact_type": "host_observed_run_evidence",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "observed_facts": observed,
        "interpretation_policy": {
            "host_observed_only": True,
            "declared_intervention_fields_are_agent_claims": True,
            "diagnoses_and_recommendations_included": False,
        },
    }
    return public_value(run_dir, evidence)


def write_atomic(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    evidence = compile_evidence(run_dir)
    if args.output:
        output = Path(args.output)
        if not output.is_absolute():
            output = run_dir / output
        write_atomic(output, evidence)
    print(json.dumps(evidence, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
