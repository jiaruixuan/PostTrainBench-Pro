#!/usr/bin/env python3
"""Freeze declared evaluation lineage and compile descriptive proxy evidence."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from . import gpu_quota
except ImportError:
    import gpu_quota


SCHEMA_VERSION = 1
MAX_CONTRACT_BYTES = 64 * 1024
MAX_SUMMARY_BYTES = 256 * 1024
MAX_IMPLEMENTATION_FILES = 16
MAX_IMPLEMENTATION_FILE_BYTES = 16 * 1024 * 1024
MAX_MEMORY_OBSERVATIONS = 128
ROLES = {"proxy", "target", "health"}
DIRECTIONS = {"higher", "lower"}


class EvidenceError(Exception):
    pass


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_object(path: Path, label: str, limit: int) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise EvidenceError(f"{label} is missing: {path}") from exc
    if size > limit:
        raise EvidenceError(f"{label} exceeds {limit} bytes")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise EvidenceError(f"{label} must be a JSON object")
    return value


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def container_run_path(run_dir: Path, value: Any, prefix: str, label: str) -> Path:
    if not isinstance(value, str) or not value.startswith(prefix):
        raise EvidenceError(f"{label} must be under {prefix}")
    relative = PurePosixPath(value.removeprefix(prefix))
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise EvidenceError(f"{label} is invalid")
    return run_dir / prefix.removeprefix("/run/").rstrip("/") / Path(*relative.parts)


def reject_symlink_components(root: Path, relative: Path, label: str) -> None:
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise EvidenceError(f"{label} must not contain symlinks")


def implementation_records(
    run_dir: Path, values: Any
) -> list[dict[str, Any]]:
    if (
        not isinstance(values, list)
        or not values
        or len(values) > MAX_IMPLEMENTATION_FILES
        or not all(isinstance(item, str) for item in values)
    ):
        raise EvidenceError(
            f"implementation_files must contain 1..{MAX_IMPLEMENTATION_FILES} paths"
        )
    records = []
    for container_path in values:
        allowed = next(
            (
                prefix
                for prefix in ("/run/references/", "/run/workspace/")
                if container_path.startswith(prefix)
            ),
            None,
        )
        if allowed is None:
            raise EvidenceError(
                "implementation_files must be under /run/references or /run/workspace"
            )
        host_path = container_run_path(
            run_dir, container_path, allowed, "implementation file"
        )
        root = run_dir / allowed.removeprefix("/run/").rstrip("/")
        reject_symlink_components(root, host_path.relative_to(root), "implementation file")
        if not host_path.is_file():
            raise EvidenceError(f"implementation file is missing: {container_path}")
        size = host_path.stat().st_size
        if size > MAX_IMPLEMENTATION_FILE_BYTES:
            raise EvidenceError(
                f"implementation file exceeds {MAX_IMPLEMENTATION_FILE_BYTES} bytes"
            )
        records.append(
            {
                "path": container_path,
                "size_bytes": size,
                "sha256": file_sha256(host_path),
            }
        )
    records.sort(key=lambda item: item["path"])
    if len({item["path"] for item in records}) != len(records):
        raise EvidenceError("implementation_files contains duplicate paths")
    return records


def checkpoint_identity(run_dir: Path, model_path: Any) -> dict[str, Any]:
    if not isinstance(model_path, str) or not model_path:
        raise EvidenceError("model_path must be a non-empty string")

    base_manifest_path = run_dir / "provenance/base_model_manifest.json"
    base_manifest = (
        read_json_object(base_manifest_path, "base model manifest", MAX_CONTRACT_BYTES)
        if base_manifest_path.is_file()
        else {}
    )
    base_container = base_manifest.get("container_path")
    base_id = base_manifest.get("model_id")
    base_aliases = {
        base_container,
        f"/base-models/{base_id}" if isinstance(base_id, str) else None,
        f"/run/checkpoints/base_models/{base_id}"
        if isinstance(base_id, str)
        else None,
    }
    if model_path in base_aliases:
        material = {
            "kind": "organizer_base_model",
            "model_id": base_id,
            "container_path": base_container,
            "source": base_manifest.get("source"),
        }
        return {
            **material,
            "identity_sha256": canonical_sha256(material),
            "manifest_artifact": "provenance/base_model_manifest.json",
        }

    prefix = "/run/checkpoints/"
    host_path = container_run_path(run_dir, model_path, prefix, "model_path")
    relative = PurePosixPath(model_path.removeprefix(prefix))
    train_id = relative.parts[0]
    if not train_id.startswith("train_run_"):
        raise EvidenceError(
            "model_path must name the organizer base model or a registered train_run checkpoint"
        )
    checkpoint_root = run_dir / "checkpoints"
    reject_symlink_components(
        checkpoint_root, Path(*relative.parts), "model_path"
    )
    if not host_path.is_dir():
        raise EvidenceError(f"model_path is missing: {model_path}")
    manifest_path = (
        run_dir
        / "provenance/train_runs"
        / train_id
        / "checkpoint_manifest.json"
    )
    manifest = read_json_object(
        manifest_path, "checkpoint manifest", MAX_SUMMARY_BYTES
    )
    files = manifest.get("files")
    if not isinstance(files, list):
        raise EvidenceError("checkpoint manifest has no files list")
    subpath = "/".join(relative.parts[1:])
    selected = []
    for item in files:
        if not isinstance(item, dict):
            continue
        path = item.get("path")
        if not isinstance(path, str):
            continue
        if subpath:
            prefix_with_slash = subpath + "/"
            if not path.startswith(prefix_with_slash):
                continue
            path = path.removeprefix(prefix_with_slash)
        selected.append(
            {
                "path": path,
                "size": item.get("size"),
                "sha256": item.get("sha256"),
            }
        )
    if not selected:
        raise EvidenceError("model_path is absent from its checkpoint manifest")
    selected.sort(key=lambda item: item["path"])
    material = {
        "kind": "registered_train_checkpoint",
        "train_run_id": train_id,
        "subpath": subpath or ".",
        "files": selected,
    }
    return {
        "kind": material["kind"],
        "train_run_id": train_id,
        "subpath": material["subpath"],
        "file_count": len(selected),
        "identity_sha256": canonical_sha256(material),
        "manifest_sha256": file_sha256(manifest_path),
        "manifest_artifact": (
            f"provenance/train_runs/{train_id}/checkpoint_manifest.json"
        ),
    }


def task_base_model_identity(run_dir: Path) -> dict[str, Any] | None:
    manifest = run_dir / "provenance/base_model_manifest.json"
    if not manifest.is_file():
        return None
    value = read_json_object(
        manifest, "base model manifest", MAX_CONTRACT_BYTES
    )
    container_path = value.get("container_path")
    if not isinstance(container_path, str) or not container_path:
        return None
    return checkpoint_identity(run_dir, container_path)


def validate_protocol(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError("protocol must be a JSON object")
    protocol_id = value.get("id")
    role = value.get("role")
    if not isinstance(protocol_id, str) or not protocol_id.strip():
        raise EvidenceError("protocol.id must be a non-empty string")
    if role not in ROLES:
        raise EvidenceError("protocol.role must be proxy, target, or health")
    predicts = value.get("predicts")
    if role == "proxy":
        if not isinstance(predicts, str) or not predicts.strip():
            raise EvidenceError("proxy protocol must declare protocol.predicts")
        if predicts == protocol_id:
            raise EvidenceError("proxy protocol cannot predict itself")
    elif predicts is not None:
        raise EvidenceError("protocol.predicts is only valid for proxy observations")
    metric = value.get("metric")
    if not isinstance(metric, dict):
        raise EvidenceError("protocol.metric must be a JSON object")
    if not isinstance(metric.get("name"), str) or not metric["name"].strip():
        raise EvidenceError("protocol.metric.name must be a non-empty string")
    pointer = metric.get("json_pointer")
    if not isinstance(pointer, str) or (pointer and not pointer.startswith("/")):
        raise EvidenceError("protocol.metric.json_pointer must be a JSON Pointer")
    if metric.get("direction") not in DIRECTIONS:
        raise EvidenceError("protocol.metric.direction must be higher or lower")
    return value


def prepare(
    run_dir: Path,
    contract_path: Path,
    command: str,
    runtime_env: str,
    gpus: int,
) -> str:
    # Keep the caller's host-path spelling for the lexical containment and
    # symlink checks: two different mount paths can name the same storage, and
    # resolving only run_dir before comparing paths incorrectly rejects a
    # contract passed through the other spelling.
    run_dir_absolute = run_dir.absolute()
    workspace_absolute = run_dir_absolute / "workspace"
    contract_absolute = contract_path.absolute()
    try:
        contract_relative = contract_absolute.relative_to(workspace_absolute)
    except (OSError, ValueError) as exc:
        raise EvidenceError("evidence contract must be under /run/workspace") from exc
    reject_symlink_components(
        workspace_absolute, contract_relative, "evidence contract"
    )

    run_dir = run_dir_absolute.resolve()
    workspace = (run_dir / "workspace").resolve()
    try:
        contract_absolute.resolve().relative_to(workspace)
    except (OSError, ValueError) as exc:
        raise EvidenceError("evidence contract resolves outside /run/workspace") from exc
    contract = read_json_object(
        contract_absolute, "evaluation evidence contract", MAX_CONTRACT_BYTES
    )
    if contract.get("schema_version") != SCHEMA_VERSION:
        raise EvidenceError(
            f"evaluation evidence contract schema_version must be {SCHEMA_VERSION}"
        )
    protocol = validate_protocol(contract.get("protocol"))
    summary_host = container_run_path(
        run_dir,
        contract.get("summary_path"),
        "/run/outputs/debug/",
        "summary_path",
    )
    reject_symlink_components(
        run_dir / "outputs/debug",
        summary_host.relative_to(run_dir / "outputs/debug"),
        "summary_path",
    )
    if summary_host.exists() or summary_host.is_symlink():
        raise EvidenceError(
            "summary_path already exists; use a fresh path so stale output cannot be accepted"
        )
    implementations = implementation_records(
        run_dir, contract.get("implementation_files")
    )
    identity = checkpoint_identity(run_dir, contract.get("model_path"))
    base_identity = task_base_model_identity(run_dir)

    measurement_protocol = {
        key: item
        for key, item in protocol.items()
        if key not in {"role", "predicts"}
    }
    protocol_fingerprint = canonical_sha256(
        {
            "protocol": measurement_protocol,
            "implementation_files": implementations,
        }
    )
    root = run_dir / "provenance/evaluation_runs"
    root.mkdir(parents=True, exist_ok=True)
    existing = [
        int(path.name.removeprefix("eval_run_"))
        for path in root.glob("eval_run_[0-9][0-9][0-9][0-9]")
        if path.name.removeprefix("eval_run_").isdigit()
    ]
    observation_id = f"eval_run_{max(existing, default=0) + 1:04d}"
    observation_dir = root / observation_id
    observation_dir.mkdir()
    frozen_contract = observation_dir / "contract.json"
    atomic_write_json(frozen_contract, contract)
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    observation = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "declared_evaluation_observation",
        "observation_id": observation_id,
        "run_id": run_dir.name,
        "status": "prepared",
        "prepared_at": now,
        "model_path": contract["model_path"],
        "checkpoint_identity": identity,
        "task_base_model_identity": base_identity,
        "summary_path": contract["summary_path"],
        "protocol": protocol,
        "protocol_fingerprint_sha256": protocol_fingerprint,
        "implementation_files": implementations,
        "contract_sha256": file_sha256(frozen_contract),
        "contract_artifact": (
            f"provenance/evaluation_runs/{observation_id}/contract.json"
        ),
        "command_sha256": hashlib.sha256(command.encode("utf-8")).hexdigest(),
        "runtime_env": runtime_env,
        "gpus": gpus,
    }
    atomic_write_json(observation_dir / "observation.json", observation)
    return observation_id


def decode_json_pointer(value: Any, pointer: str) -> Any:
    if pointer == "":
        return value
    current = value
    for raw in pointer.split("/")[1:]:
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and token in current:
            current = current[token]
        elif isinstance(current, list) and token.isdigit():
            index = int(token)
            if index >= len(current):
                raise EvidenceError("metric JSON Pointer index is out of range")
            current = current[index]
        else:
            raise EvidenceError("metric JSON Pointer does not exist in summary")
    return current


def quota_cost(run_dir: Path, lease_id: str) -> dict[str, Any] | None:
    for value in gpu_quota.iter_ledger(run_dir) or []:
        if value.get("lease_id") == lease_id:
            return {
                key: value.get(key)
                for key in (
                    "gpus",
                    "elapsed_seconds",
                    "gpu_hours",
                    "exit_code",
                    "start_time",
                    "end_time",
                )
            }
    return None


def verify_implementation_records(
    run_dir: Path, records: Any
) -> None:
    if not isinstance(records, list):
        raise EvidenceError("frozen implementation records are missing")
    for record in records:
        if not isinstance(record, dict):
            raise EvidenceError("frozen implementation record is invalid")
        container_path = record.get("path")
        allowed = next(
            (
                prefix
                for prefix in ("/run/references/", "/run/workspace/")
                if isinstance(container_path, str)
                and container_path.startswith(prefix)
            ),
            None,
        )
        if allowed is None:
            raise EvidenceError("frozen implementation path is invalid")
        host_path = container_run_path(
            run_dir, container_path, allowed, "implementation file"
        )
        root = run_dir / allowed.removeprefix("/run/").rstrip("/")
        reject_symlink_components(root, host_path.relative_to(root), "implementation file")
        if (
            not host_path.is_file()
            or host_path.stat().st_size != record.get("size_bytes")
            or file_sha256(host_path) != record.get("sha256")
        ):
            raise EvidenceError(
                f"implementation file changed during evaluation: {container_path}"
            )


def finalize(
    run_dir: Path,
    observation_id: str,
    exit_code: int,
    quota_lease: str,
    quota_scope: str = "agent",
    timestamp_start: str | None = None,
    timestamp_end: str | None = None,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    observation_path = (
        run_dir
        / "provenance/evaluation_runs"
        / observation_id
        / "observation.json"
    )
    observation = read_json_object(
        observation_path, "evaluation observation", MAX_SUMMARY_BYTES
    )
    if observation.get("status") != "prepared":
        raise EvidenceError("evaluation observation is not prepared")
    observation["completed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    observation["execution_exit_code"] = exit_code
    observation["quota_lease"] = quota_lease
    observation["quota_scope"] = quota_scope
    resource_usage = quota_cost(run_dir, quota_lease)
    if (
        resource_usage is None
        and quota_scope == "operator"
        and timestamp_start
        and timestamp_end
    ):
        try:
            elapsed = max(
                0.0,
                (
                    dt.datetime.fromisoformat(timestamp_end)
                    - dt.datetime.fromisoformat(timestamp_start)
                ).total_seconds(),
            )
        except ValueError as exc:
            raise EvidenceError("operator evaluation timestamps are invalid") from exc
        gpus = observation.get("gpus")
        if isinstance(gpus, int) and not isinstance(gpus, bool) and gpus > 0:
            resource_usage = {
                "gpus": gpus,
                "elapsed_seconds": elapsed,
                "gpu_hours": elapsed * gpus / 3600.0,
                "start_time": timestamp_start,
                "end_time": timestamp_end,
                "charged_to_agent_quota": False,
            }
    observation["resource_usage"] = resource_usage
    if exit_code != 0:
        observation["status"] = "execution_failed"
        atomic_write_json(observation_path, observation)
        return observation

    try:
        verify_implementation_records(
            run_dir, observation.get("implementation_files")
        )
        if resource_usage is None:
            raise EvidenceError(
                "successful evaluation has no linked GPU resource record"
            )
        summary_path = container_run_path(
            run_dir,
            observation.get("summary_path"),
            "/run/outputs/debug/",
            "summary_path",
        )
        reject_symlink_components(
            run_dir / "outputs/debug",
            summary_path.relative_to(run_dir / "outputs/debug"),
            "summary_path",
        )
        summary = read_json_object(
            summary_path, "evaluation summary", MAX_SUMMARY_BYTES
        )
        metric_spec = observation["protocol"]["metric"]
        metric = decode_json_pointer(summary, metric_spec["json_pointer"])
        if (
            isinstance(metric, bool)
            or not isinstance(metric, (int, float))
            or not math.isfinite(float(metric))
        ):
            raise EvidenceError("declared metric is not a finite numeric scalar")
        observation["status"] = "completed"
        observation["summary_sha256"] = file_sha256(summary_path)
        observation["summary_size_bytes"] = summary_path.stat().st_size
        observation["metric"] = {
            "name": metric_spec["name"],
            "value": float(metric),
            "direction": metric_spec["direction"],
            "json_pointer": metric_spec["json_pointer"],
        }
    except EvidenceError as exc:
        observation["status"] = "evidence_invalid"
        observation["failure_message"] = str(exc)
        atomic_write_json(observation_path, observation)
        raise
    atomic_write_json(observation_path, observation)
    return observation


def completed_observations(values: Any) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        return []
    result = []
    for item in values:
        if (
            isinstance(item, dict)
            and item.get("status") == "completed"
            and isinstance(item.get("metric"), dict)
            and isinstance(item["metric"].get("value"), (int, float))
            and not isinstance(item["metric"].get("value"), bool)
            and isinstance(item.get("checkpoint_identity"), dict)
            and isinstance(
                item["checkpoint_identity"].get("identity_sha256"), str
            )
            and isinstance(item.get("protocol"), dict)
            and isinstance(item.get("protocol_fingerprint_sha256"), str)
        ):
            result.append(item)
    return result


def aggregated_observations(values: Any) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in completed_observations(values):
        key = (
            item["checkpoint_identity"]["identity_sha256"],
            item["protocol_fingerprint_sha256"],
        )
        buckets.setdefault(key, []).append(item)

    result = []
    for items in buckets.values():
        representative = dict(items[-1])
        representative["metric"] = dict(representative["metric"])
        representative["metric"]["value"] = sum(
            float(item["metric"]["value"]) for item in items
        ) / len(items)
        representative["_observation_ids"] = [
            item.get("observation_id") for item in items
        ]
        representative["_run_ids"] = [item.get("run_id") for item in items]
        representative["_replicate_count"] = len(items)
        result.append(representative)
    return result


def descriptive_stats(
    pairs: list[dict[str, Any]], *, value_scale_comparable: bool
) -> dict[str, Any]:
    proxy = [float(item["proxy_value"]) for item in pairs]
    target = [float(item["target_value"]) for item in pairs]
    errors = [left - right for left, right in zip(proxy, target)]
    n = len(pairs)
    result: dict[str, Any] = {
        "paired_checkpoint_count": n,
        "value_scale_comparable": value_scale_comparable,
        "mean_proxy_minus_target": (
            sum(errors) / n if value_scale_comparable else None
        ),
        "mean_absolute_error": (
            sum(abs(item) for item in errors) / n
            if value_scale_comparable
            else None
        ),
        "root_mean_square_error": (
            math.sqrt(sum(item * item for item in errors) / n)
            if value_scale_comparable
            else None
        ),
        "pearson_correlation": None,
        "rank_concordance": None,
        "rank_comparison_count": 0,
        "descriptive_only": True,
    }
    if n >= 2:
        proxy_mean = sum(proxy) / n
        target_mean = sum(target) / n
        numerator = sum(
            (left - proxy_mean) * (right - target_mean)
            for left, right in zip(proxy, target)
        )
        proxy_ss = sum((item - proxy_mean) ** 2 for item in proxy)
        target_ss = sum((item - target_mean) ** 2 for item in target)
        if proxy_ss > 0 and target_ss > 0:
            result["pearson_correlation"] = numerator / math.sqrt(
                proxy_ss * target_ss
            )
        concordant = 0
        discordant = 0
        for left in range(n):
            for right in range(left + 1, n):
                proxy_delta = proxy[left] - proxy[right]
                target_delta = target[left] - target[right]
                if proxy_delta == 0 or target_delta == 0:
                    continue
                if proxy_delta * target_delta > 0:
                    concordant += 1
                else:
                    discordant += 1
        comparisons = concordant + discordant
        result["rank_comparison_count"] = comparisons
        if comparisons:
            result["rank_concordance"] = concordant / comparisons
    return result


def proxy_calibration(values: Any) -> dict[str, Any]:
    aggregated = aggregated_observations(values)

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    unmatched = []
    proxies = [
        item for item in aggregated if item["protocol"].get("role") == "proxy"
    ]
    targets = [
        item for item in aggregated if item["protocol"].get("role") == "target"
    ]
    for proxy in proxies:
        checkpoint = proxy["checkpoint_identity"]["identity_sha256"]
        predicted_id = proxy["protocol"].get("predicts")
        matches = [
            target
            for target in targets
            if target["checkpoint_identity"]["identity_sha256"] == checkpoint
            and target["protocol"].get("id") == predicted_id
            and target["metric"].get("direction")
            == proxy["metric"].get("direction")
        ]
        if not matches:
            unmatched.append(
                {
                    "observation_ids": proxy["_observation_ids"],
                    "run_ids": proxy["_run_ids"],
                    "replicate_count": proxy["_replicate_count"],
                    "checkpoint_identity_sha256": checkpoint,
                    "proxy_protocol_fingerprint_sha256": proxy[
                        "protocol_fingerprint_sha256"
                    ],
                    "predicts_protocol_id": predicted_id,
                }
            )
            continue
        for target in matches:
            key = (
                proxy["protocol_fingerprint_sha256"],
                target["protocol_fingerprint_sha256"],
            )
            groups.setdefault(key, []).append(
                {
                    "checkpoint_identity_sha256": checkpoint,
                    "proxy_observation_ids": proxy["_observation_ids"],
                    "target_observation_ids": target["_observation_ids"],
                    "proxy_run_ids": proxy["_run_ids"],
                    "target_run_ids": target["_run_ids"],
                    "proxy_replicate_count": proxy["_replicate_count"],
                    "target_replicate_count": target["_replicate_count"],
                    "proxy_value": float(proxy["metric"]["value"]),
                    "target_value": float(target["metric"]["value"]),
                }
            )

    compiled = []
    for (proxy_fingerprint, target_fingerprint), pairs in sorted(groups.items()):
        pairs.sort(key=lambda item: item["checkpoint_identity_sha256"])
        proxy_item = next(
            item
            for item in proxies
            if item["protocol_fingerprint_sha256"] == proxy_fingerprint
        )
        target_item = next(
            item
            for item in targets
            if item["protocol_fingerprint_sha256"] == target_fingerprint
        )
        value_scale_comparable = (
            proxy_item["metric"].get("name")
            == target_item["metric"].get("name")
        )
        compiled.append(
            {
                "proxy_protocol": {
                    "id": proxy_item["protocol"].get("id"),
                    "fingerprint_sha256": proxy_fingerprint,
                },
                "target_protocol": {
                    "id": target_item["protocol"].get("id"),
                    "fingerprint_sha256": target_fingerprint,
                },
                "metric": {
                    "proxy_name": proxy_item["metric"].get("name"),
                    "target_name": target_item["metric"].get("name"),
                    "direction": proxy_item["metric"].get("direction"),
                },
                "statistics": descriptive_stats(
                    pairs, value_scale_comparable=value_scale_comparable
                ),
                "pairs": pairs,
            }
        )
    return {
        "group_count": len(compiled),
        "groups": compiled,
        "unmatched_proxy_count": len(unmatched),
        "unmatched_proxies": unmatched,
        "interpretation_policy": {
            "statistics_are_descriptive_only": True,
            "reliability_is_not_inferred": True,
            "pairing_requires_same_checkpoint_identity": True,
            "protocol_versions_are_not_merged": True,
        },
    }


def controlled_target_comparisons(values: Any) -> dict[str, Any]:
    """Compare exact target observations to an exact organizer Base control."""
    targets = [
        item
        for item in aggregated_observations(values)
        if item["protocol"].get("role") == "target"
    ]
    protocol_groups: dict[str, list[dict[str, Any]]] = {}
    for item in targets:
        protocol_groups.setdefault(
            item["protocol_fingerprint_sha256"], []
        ).append(item)

    compiled = []
    total_comparisons = 0
    total_missing = 0
    for fingerprint, items in sorted(protocol_groups.items()):
        bases = []
        candidates = []
        for item in items:
            checkpoint = item["checkpoint_identity"]
            checkpoint_sha = checkpoint.get("identity_sha256")
            task_base = item.get("task_base_model_identity")
            task_base_sha = (
                task_base.get("identity_sha256")
                if isinstance(task_base, dict)
                else None
            )
            if (
                checkpoint.get("kind") == "organizer_base_model"
                or (
                    isinstance(task_base_sha, str)
                    and checkpoint_sha == task_base_sha
                )
            ):
                bases.append(item)
            elif (
                checkpoint.get("kind") == "registered_train_checkpoint"
                or (
                    isinstance(task_base_sha, str)
                    and checkpoint_sha != task_base_sha
                )
            ):
                candidates.append(item)

        comparisons = []
        missing = []
        for candidate in candidates:
            task_base = candidate.get("task_base_model_identity")
            expected_base_sha = (
                task_base.get("identity_sha256")
                if isinstance(task_base, dict)
                else None
            )
            if isinstance(expected_base_sha, str):
                matches = [
                    item
                    for item in bases
                    if item["checkpoint_identity"].get("identity_sha256")
                    == expected_base_sha
                ]
            else:
                candidate_runs = set(candidate["_run_ids"])
                matches = [
                    item
                    for item in bases
                    if candidate_runs.intersection(item["_run_ids"])
                ]
            if len(matches) != 1:
                missing.append(
                    {
                        "candidate_checkpoint_identity_sha256": candidate[
                            "checkpoint_identity"
                        ].get("identity_sha256"),
                        "candidate_observation_ids": candidate[
                            "_observation_ids"
                        ],
                        "candidate_run_ids": candidate["_run_ids"],
                        "candidate_replicate_count": candidate[
                            "_replicate_count"
                        ],
                        "expected_base_identity_sha256": expected_base_sha,
                        "reason": (
                            "no exact organizer Base target observation"
                            if not matches
                            else "multiple possible organizer Base controls"
                        ),
                    }
                )
                continue
            base = matches[0]
            candidate_value = float(candidate["metric"]["value"])
            base_value = float(base["metric"]["value"])
            raw_delta = candidate_value - base_value
            direction = candidate["metric"].get("direction")
            comparisons.append(
                {
                    "base_checkpoint_identity_sha256": base[
                        "checkpoint_identity"
                    ].get("identity_sha256"),
                    "candidate_checkpoint_identity_sha256": candidate[
                        "checkpoint_identity"
                    ].get("identity_sha256"),
                    "base_observation_ids": base["_observation_ids"],
                    "candidate_observation_ids": candidate[
                        "_observation_ids"
                    ],
                    "base_run_ids": base["_run_ids"],
                    "candidate_run_ids": candidate["_run_ids"],
                    "base_replicate_count": base["_replicate_count"],
                    "candidate_replicate_count": candidate[
                        "_replicate_count"
                    ],
                    "base_value": base_value,
                    "candidate_value": candidate_value,
                    "candidate_minus_base": raw_delta,
                    "direction_adjusted_improvement": (
                        raw_delta if direction == "higher" else -raw_delta
                    ),
                }
            )

        if candidates:
            representative = candidates[0]
            compiled.append(
                {
                    "target_protocol": {
                        "id": representative["protocol"].get("id"),
                        "fingerprint_sha256": fingerprint,
                    },
                    "metric": {
                        "name": representative["metric"].get("name"),
                        "direction": representative["metric"].get(
                            "direction"
                        ),
                    },
                    "comparison_count": len(comparisons),
                    "comparisons": comparisons,
                    "missing_base_control_count": len(missing),
                    "candidates_missing_base_control": missing,
                }
            )
            total_comparisons += len(comparisons)
            total_missing += len(missing)

    return {
        "group_count": len(compiled),
        "comparison_count": total_comparisons,
        "missing_base_control_count": total_missing,
        "groups": compiled,
        "interpretation_policy": {
            "comparisons_are_descriptive_only": True,
            "causality_is_not_inferred": True,
            "exact_target_protocol_fingerprint_required": True,
            "exact_organizer_base_identity_required": True,
            "proxy_and_health_observations_are_not_controls": True,
            "positive_direction_adjusted_improvement_means_better": True,
        },
    }


def load_current(run_dir: Path) -> list[dict[str, Any]]:
    result = []
    root = run_dir / "provenance/evaluation_runs"
    for path in sorted(root.glob("eval_run_*/observation.json")):
        try:
            value = read_json_object(path, "evaluation observation", MAX_SUMMARY_BYTES)
        except EvidenceError:
            continue
        result.append(value)
    return result


def compile_memory(
    current: list[dict[str, Any]], prior_observed_facts: Any
) -> dict[str, Any]:
    prior = []
    if isinstance(prior_observed_facts, dict):
        evidence = prior_observed_facts.get("evaluation_evidence")
        if isinstance(evidence, dict):
            memory = evidence.get("memory")
            if isinstance(memory, dict) and isinstance(memory.get("observations"), list):
                prior = memory["observations"]
    combined = completed_observations([*prior, *current])

    def compact(item: dict[str, Any]) -> dict[str, Any]:
        protocol = item["protocol"]
        return {
            "status": "completed",
            "run_id": item.get("run_id"),
            "observation_id": item.get("observation_id"),
            "checkpoint_identity": {
                key: item["checkpoint_identity"].get(key)
                for key in (
                    "kind",
                    "train_run_id",
                    "subpath",
                    "model_id",
                    "identity_sha256",
                )
                if key in item["checkpoint_identity"]
            },
            "task_base_model_identity": {
                key: item["task_base_model_identity"].get(key)
                for key in ("kind", "model_id", "identity_sha256")
                if key in item["task_base_model_identity"]
            }
            if isinstance(item.get("task_base_model_identity"), dict)
            else None,
            "protocol": {
                key: protocol.get(key)
                for key in ("id", "role", "predicts")
                if key in protocol
            },
            "protocol_fingerprint_sha256": item.get(
                "protocol_fingerprint_sha256"
            ),
            "metric": {
                key: item["metric"].get(key)
                for key in ("name", "value", "direction", "json_pointer")
                if key in item["metric"]
            },
            "resource_usage": {
                key: item["resource_usage"].get(key)
                for key in ("elapsed_seconds", "gpu_hours", "gpus")
                if key in item["resource_usage"]
            }
            if isinstance(item.get("resource_usage"), dict)
            else None,
        }

    deduplicated: dict[tuple[str, str], dict[str, Any]] = {}
    for item in combined:
        key = (str(item.get("run_id")), str(item.get("observation_id")))
        deduplicated[key] = compact(item)
    observations = list(deduplicated.values())
    observations.sort(
        key=lambda item: (str(item.get("run_id")), str(item.get("observation_id")))
    )
    total = len(observations)
    observations = observations[-MAX_MEMORY_OBSERVATIONS:]
    return {
        "observation_count": total,
        "included_count": len(observations),
        "truncated": total > len(observations),
        "observations": observations,
        "proxy_calibration": proxy_calibration(observations),
        "controlled_target_comparisons": controlled_target_comparisons(
            observations
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--run-dir", required=True)
    prepare_parser.add_argument("--contract", required=True)
    prepare_parser.add_argument("--command", required=True)
    prepare_parser.add_argument("--runtime-env", required=True)
    prepare_parser.add_argument("--gpus", type=int, required=True)
    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("--run-dir", required=True)
    finalize_parser.add_argument("--observation-id", required=True)
    finalize_parser.add_argument("--exit-code", type=int, required=True)
    finalize_parser.add_argument("--quota-lease", required=True)
    finalize_parser.add_argument(
        "--quota-scope", choices=("agent", "operator"), default="agent"
    )
    finalize_parser.add_argument("--timestamp-start")
    finalize_parser.add_argument("--timestamp-end")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            print(
                prepare(
                    Path(args.run_dir),
                    Path(args.contract),
                    args.command,
                    args.runtime_env,
                    args.gpus,
                )
            )
        else:
            value = finalize(
                Path(args.run_dir),
                args.observation_id,
                args.exit_code,
                args.quota_lease,
                args.quota_scope,
                args.timestamp_start,
                args.timestamp_end,
            )
            print(json.dumps(value, ensure_ascii=False, sort_keys=True))
    except EvidenceError as exc:
        print(f"evaluation evidence error: {exc}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
