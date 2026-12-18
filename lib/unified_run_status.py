#!/usr/bin/env python3
"""Render a compact operational summary from run provenance."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def active_gpu_records(run_dir: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted((run_dir / "provenance/gpu_quota_active").glob("*.json")):
        record = read_json(path)
        if record is not None:
            records.append(record)
    return records


def pid_alive(pid: object) -> bool:
    try:
        value = int(pid)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    if value <= 0:
        return False
    try:
        os.kill(value, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def active_gpu_step(run_dir: Path) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for path in sorted((run_dir / "provenance/gpu_steps").glob("*.json")):
        record = read_json(path)
        if not record or record.get("state") != "running":
            continue
        if best is None or float(record.get("started_epoch") or 0) > float(
            best.get("started_epoch") or 0
        ):
            best = record
    return best


def describe_gpu_step(run_dir: Path) -> str:
    """Name the step that is running now, with its age and log.

    `gpu_status` comes from the quota ledger, which only exists once the step
    has started; a call that is waiting to start leaves no trace there.  This
    handle is written when the step takes the per-run lock, so an agent whose
    client was cut can still tell running from dead.
    """
    record = active_gpu_step(run_dir)
    if record is None:
        return "none"
    try:
        started = float(record.get("started_epoch") or 0.0)
    except (TypeError, ValueError):
        started = 0.0
    elapsed = int(max(0.0, time.time() - started)) if started else 0
    state = "running" if pid_alive(record.get("pid")) else "stale"
    log = record.get("log") or ""
    suffix = f" log={log}" if log else ""
    return (
        f"{record.get('step_id')} {record.get('op')} {state} {elapsed}s{suffix}"
    )


def has_valid_checkpoint(run_dir: Path) -> bool:
    for path in (run_dir / "provenance/train_runs").glob(
        "*/checkpoint_manifest.json"
    ):
        checkpoint = read_json(path)
        if not checkpoint or checkpoint.get("valid") is not True:
            continue
        files = checkpoint.get("files")
        if not isinstance(files, list) or not files:
            continue
        train = read_json(path.parent / "train_run_manifest.json")
        if train and train.get("completion_status") in {
            "completed",
            "validated_postsave_sigbus",
        }:
            return True
    return False


def last_successful_operation(run_dir: Path, submitted: bool) -> str:
    if submitted:
        return "submit-ckpt"
    latest_timestamp = ""
    latest_operation = "init-run"
    gpu_log = run_dir / "provenance/gpu_debug_runs.jsonl"
    try:
        lines = gpu_log.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict) or record.get("exit_code") != 0:
            continue
        timestamp = str(record.get("timestamp_end") or "")
        if timestamp >= latest_timestamp:
            latest_timestamp = timestamp
            latest_operation = "gpu-debug"
    for path in (run_dir / "provenance/train_runs").glob(
        "*/train_run_manifest.json"
    ):
        record = read_json(path)
        if not record:
            continue
        if record.get("completion_status") not in {
            "completed",
            "validated_postsave_sigbus",
        }:
            continue
        timestamp = str(record.get("timestamp_end") or path.stat().st_mtime_ns)
        if timestamp >= latest_timestamp:
            latest_timestamp = timestamp
            latest_operation = "train-run"
    return latest_operation


def summarize(run_dir: Path) -> dict[str, str]:
    submitted = next(
        (run_dir / "provenance/submissions").glob(
            "*.submitted_ckpt_manifest.json"
        ),
        None,
    ) is not None
    active = active_gpu_records(run_dir)
    failure = read_json(run_dir / "provenance/supervisor_failure.json")
    ready = list(run_dir.glob("provenance/*_supervisor/ready.json"))

    if submitted:
        phase = "submitted"
    elif active:
        operations = {str(record.get("op") or "gpu-operation") for record in active}
        if operations == {"train-run"}:
            phase = "training"
        elif operations == {"gpu-debug"}:
            phase = "evaluating_or_debugging"
        else:
            phase = "gpu_operation"
    elif failure:
        phase = "failed"
    elif ready:
        phase = "agent_running"
    else:
        phase = "initialized"

    if active:
        operations = sorted(
            {str(record.get("op") or "gpu-operation") for record in active}
        )
        gpu_status = "active(" + ",".join(operations) + ")"
    else:
        gpu_status = "idle"

    valid_checkpoint = has_valid_checkpoint(run_dir)
    can_submit = valid_checkpoint and not submitted and not active
    if failure:
        blocking_reason = str(failure.get("reason") or "supervisor_failed")
    elif active:
        blocking_reason = "gpu_operation_in_progress"
    elif submitted:
        blocking_reason = "already_submitted"
    elif not valid_checkpoint:
        blocking_reason = "no_valid_checkpoint"
    else:
        blocking_reason = "none"

    return {
        "current_phase": phase,
        "last_successful_operation": last_successful_operation(
            run_dir, submitted
        ),
        "blocking_reason": blocking_reason,
        "gpu_status": gpu_status,
        "gpu_step": describe_gpu_step(run_dir),
        "can_submit": "yes" if can_submit else "no",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    for key, value in summarize(args.run_dir).items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
