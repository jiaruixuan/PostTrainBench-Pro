"""Fail-closed limits for long-running TauBench evaluations."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
from typing import Iterable


@dataclass(frozen=True)
class TauGuardLimits:
    """Operator-owned limits that bound one full TauBench request."""

    max_model_len: int = 32_768
    max_steps: int = 50
    task_timeout_seconds: int = 300
    max_retries: int = 1
    max_infrastructure_errors: int = 3
    max_wall_seconds: int = 10_800
    termination_grace_seconds: float = 30.0

    def __post_init__(self) -> None:
        positive = {
            "max_model_len": self.max_model_len,
            "max_steps": self.max_steps,
            "task_timeout_seconds": self.task_timeout_seconds,
            "max_infrastructure_errors": self.max_infrastructure_errors,
            "max_wall_seconds": self.max_wall_seconds,
            "termination_grace_seconds": self.termination_grace_seconds,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if self.max_retries < 0:
            invalid.append("max_retries")
        if invalid:
            raise ValueError(
                "Tau guard limits must be positive (max_retries may be zero): "
                + ", ".join(sorted(invalid))
            )

    def as_dict(self) -> dict[str, int | float]:
        return {
            "max_model_len": self.max_model_len,
            "max_steps": self.max_steps,
            "task_timeout_seconds": self.task_timeout_seconds,
            "max_retries": self.max_retries,
            "max_infrastructure_errors": self.max_infrastructure_errors,
            "max_wall_seconds": self.max_wall_seconds,
            "termination_grace_seconds": self.termination_grace_seconds,
        }


@dataclass(frozen=True)
class TauProgress:
    completed: int = 0
    infrastructure_errors: int = 0
    model_limit_failures: int = 0


def _is_model_limit_failure(simulation: dict[str, object]) -> bool:
    details = simulation.get("diagnostic")
    if not isinstance(details, dict):
        details = simulation.get("info")
    if not isinstance(details, dict):
        details = simulation
    error_type = str(details.get("error_type") or "").casefold()
    error = str(
        details.get("error_message") or details.get("error") or ""
    ).casefold()
    failure_category = str(details.get("failure_category") or "").casefold()
    return (
        failure_category == "context_overflow"
        or "contextwindowexceeded" in error_type
        or "maximum context length" in error
        or "context window" in error and "exceed" in error
    )


def read_tau_progress(paths: Iterable[Path]) -> TauProgress:
    """Read partial Tau result files without failing on atomic rewrites."""

    completed = 0
    infrastructure_errors = 0
    model_limit_failures = 0
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        simulations = payload.get("simulations")
        if not isinstance(simulations, list):
            continue
        valid = [item for item in simulations if isinstance(item, dict)]
        completed += len(valid)
        for item in valid:
            if item.get("termination_reason") != "infrastructure_error":
                continue
            if _is_model_limit_failure(item):
                model_limit_failures += 1
            else:
                infrastructure_errors += 1
    return TauProgress(
        completed=completed,
        infrastructure_errors=infrastructure_errors,
        model_limit_failures=model_limit_failures,
    )


def tau_guard_reason(
    *,
    elapsed_seconds: float,
    progress: TauProgress,
    limits: TauGuardLimits,
) -> str | None:
    """Return a stable failure reason once a request exceeds a hard limit."""

    if progress.infrastructure_errors >= limits.max_infrastructure_errors:
        return (
            "infrastructure_error limit reached: "
            f"{progress.infrastructure_errors}/{limits.max_infrastructure_errors}"
        )
    if elapsed_seconds >= limits.max_wall_seconds:
        return (
            "Tau evaluation wall-time limit reached: "
            f"{elapsed_seconds:.1f}/{limits.max_wall_seconds}s"
        )
    return None


def terminate_process_group(
    process: subprocess.Popen[object],
    *,
    grace_seconds: float,
) -> int | None:
    """Terminate a runner and all descendants, escalating after a grace period."""

    if process.poll() is not None:
        return process.returncode
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return process.poll()
    try:
        return process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return process.wait()
