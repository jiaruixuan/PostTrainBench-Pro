#!/usr/bin/env python3
"""Create and verify host-owned evaluation-readiness attestations."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
MAX_REPORT_BYTES = 64 * 1024


class ReadinessError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def read_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ReadinessError(f"{label}_missing", f"{label} is missing") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReadinessError(f"{label}_invalid", f"{label} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise ReadinessError(f"{label}_invalid", f"{label} must be a JSON object")
    return value


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ReadinessError(
            "asset_unreadable", "evaluation readiness asset could not be read"
        ) from exc
    return digest.hexdigest()


def write_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def evaluation(config: dict[str, Any]) -> dict[str, Any]:
    value = config.get("evaluation")
    if not isinstance(value, dict):
        raise ReadinessError(
            "evaluation_config_invalid",
            "task_config evaluation must be a JSON object",
        )
    return value


def reference_asset(
    run_dir: Path, container_path: Any, field: str
) -> tuple[str, Path]:
    prefix = "/run/references/"
    if not isinstance(container_path, str) or not container_path:
        raise ReadinessError(f"{field}_missing", f"evaluation.{field} is required")
    if not container_path.startswith(prefix):
        raise ReadinessError(
            f"{field}_mutable",
            f"evaluation.{field} must be an immutable /run/references asset",
        )
    relative = Path(container_path.removeprefix(prefix))
    if relative.is_absolute() or ".." in relative.parts:
        raise ReadinessError(f"{field}_invalid", f"evaluation.{field} is invalid")
    references = (run_dir / "references").resolve()
    host_path = run_dir / "references" / relative
    cursor = run_dir / "references"
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ReadinessError(
                f"{field}_symlink",
                f"evaluation.{field} must not contain symlinks",
            )
    if not host_path.is_file():
        raise ReadinessError(f"{field}_missing", f"evaluation.{field} is missing")
    try:
        host_path.resolve().relative_to(references)
    except ValueError as exc:
        raise ReadinessError(
            f"{field}_outside_references",
            f"evaluation.{field} resolves outside /run/references",
        ) from exc
    return container_path, host_path


def current_material(run_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    eval_config = evaluation(config)
    eval_container, eval_host = reference_asset(
        run_dir, eval_config.get("script"), "script"
    )
    preflight_container, preflight_host = reference_asset(
        run_dir, eval_config.get("preflight_script"), "preflight_script"
    )
    declared = eval_config.get("attested_assets", [])
    if (
        not isinstance(declared, list)
        or len(declared) > 32
        or any(not isinstance(path, str) for path in declared)
        or len(set(declared)) != len(declared)
    ):
        raise ReadinessError(
            "attested_assets_invalid",
            "evaluation.attested_assets must be a list of at most 32 unique paths",
        )
    attested_assets = []
    for container_path in declared:
        container, host = reference_asset(
            run_dir, container_path, "attested_assets"
        )
        attested_assets.append({"path": container, "sha256": file_hash(host)})
    return {
        "attested_assets": attested_assets,
        "evaluation_config_sha256": canonical_hash(eval_config),
        "evaluation_script": {
            "path": eval_container,
            "sha256": file_hash(eval_host),
        },
        "preflight_script": {
            "path": preflight_container,
            "sha256": file_hash(preflight_host),
        },
        "protocol_contract_sha256": canonical_hash(
            config.get("candidate_policy")
        ),
        "_evaluation_host": eval_host,
        "_preflight_host": preflight_host,
    }


def public_material(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if not key.startswith("_")}


def make_failure(
    material: dict[str, Any] | None,
    code: str,
    message: str,
    *,
    exit_code: int | None = None,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    value = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "evaluation_readiness_attestation",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "failed",
        "failure_code": code,
        "failure_message": message,
    }
    if material:
        value.update(public_material(material))
    if exit_code is not None:
        value["exit_code"] = exit_code
    if report is not None:
        value["report"] = report
    return value


def run(run_dir: Path) -> dict[str, Any]:
    marker = run_dir / "provenance/evaluation_preflight.json"
    material = None
    try:
        config = read_object(run_dir / "task_config.json", "task_config")
        eval_config = evaluation(config)
        material = current_material(run_dir, config)
        timeout = eval_config.get("preflight_timeout_seconds", 120)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int)
            or not 1 <= timeout <= 600
        ):
            raise ReadinessError(
                "preflight_timeout_invalid",
                "evaluation.preflight_timeout_seconds must be an integer from 1 to 600",
            )
    except ReadinessError as exc:
        write_atomic(marker, make_failure(material, exc.code, str(exc)))
        raise

    descriptor, report_name = tempfile.mkstemp(
        dir=run_dir / "provenance", prefix=".evaluation_preflight_report."
    )
    os.close(descriptor)
    report_path = Path(report_name)
    report_path.unlink()
    env = os.environ.copy()
    env.update(
        {
            "POSTTRAIN_RUN_DIR": str(run_dir),
            "POSTTRAIN_REFERENCES": str(run_dir / "references"),
            "POSTTRAIN_TASK_CONFIG": str(run_dir / "task_config.json"),
            "POSTTRAIN_EVALUATION_SCRIPT": str(material["_evaluation_host"]),
            "POSTTRAIN_EVAL_PREFLIGHT_REPORT": str(report_path),
        }
    )
    try:
        completed = subprocess.run(
            ["bash", str(material["_preflight_host"])],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            timeout=timeout,
            check=False,
        )
        exit_code = completed.returncode
        failure_code = "preflight_exit_nonzero"
    except subprocess.TimeoutExpired:
        exit_code = 124
        failure_code = "preflight_timeout"

    report = None
    report_error = None
    try:
        if not report_path.is_file():
            raise ReadinessError(
                "preflight_report_missing",
                "evaluation preflight did not write its JSON report",
            )
        if report_path.stat().st_size > MAX_REPORT_BYTES:
            raise ReadinessError(
                "preflight_report_too_large",
                f"evaluation preflight report exceeds {MAX_REPORT_BYTES} bytes",
            )
        report = read_object(report_path, "preflight_report")
    except ReadinessError as exc:
        report_error = exc
    finally:
        report_path.unlink(missing_ok=True)

    if exit_code != 0 or report_error:
        if report_error:
            failure_code, message = report_error.code, str(report_error)
        else:
            message = (
                "evaluation preflight timed out"
                if failure_code == "preflight_timeout"
                else "evaluation preflight exited nonzero"
            )
        write_atomic(
            marker,
            make_failure(
                material, failure_code, message, exit_code=exit_code, report=report
            ),
        )
        raise ReadinessError(failure_code, message)

    attestation = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "evaluation_readiness_attestation",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "ready",
        "exit_code": 0,
        **public_material(material),
        "report": report,
    }
    write_atomic(marker, attestation)
    return attestation


def verify(run_dir: Path) -> dict[str, Any]:
    marker = read_object(
        run_dir / "provenance/evaluation_preflight.json",
        "evaluation_preflight",
    )
    if marker.get("schema_version") != SCHEMA_VERSION:
        raise ReadinessError(
            "attestation_schema_invalid",
            "evaluation readiness attestation schema is unsupported",
        )
    if marker.get("status") != "ready":
        raise ReadinessError(
            "attestation_not_ready",
            "evaluation readiness preflight has not passed",
        )
    current = public_material(
        current_material(
            run_dir, read_object(run_dir / "task_config.json", "task_config")
        )
    )
    for key in (
        "attested_assets",
        "evaluation_config_sha256",
        "evaluation_script",
        "preflight_script",
        "protocol_contract_sha256",
    ):
        if marker.get(key) != current[key]:
            raise ReadinessError(
                "attestation_stale",
                f"evaluation readiness attestation is stale: {key} changed",
            )
    return marker


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    try:
        value = (
            run(Path(args.run_dir).resolve())
            if args.mode == "run"
            else verify(Path(args.run_dir).resolve())
        )
    except ReadinessError as exc:
        print(f"EVAL PREFLIGHT FAIL [{exc.code}]: {exc}")
        return 2
    print(
        "EVAL PREFLIGHT READY"
        if args.mode == "run"
        else "EVAL PREFLIGHT ATTESTATION VERIFIED"
    )
    if args.mode == "run":
        print(json.dumps(value.get("report"), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
