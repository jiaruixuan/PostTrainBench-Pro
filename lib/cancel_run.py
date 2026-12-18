#!/usr/bin/env python3
"""Safely stop one PostTrain run without trusting stale PID metadata."""

from __future__ import annotations

from agent_harnesses import HARNESSES

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

from process_identity import same_process, verified_group, group_alive, SLURM_STEP_ID_RE


TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
STEP_ID_RE = SLURM_STEP_ID_RE
SUPERVISORS = {name: entry["supervisor"] for name, entry in HARNESSES.items()}
PROXIES = {
    "hf_cache_proxy": "hf_cache_proxy.py",
}


class CancellationError(RuntimeError):
    pass


def regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except FileNotFoundError:
        return False


def read_regular_text(path: Path, *, limit: int = 1024 * 1024) -> str | None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode):
        raise CancellationError(f"refusing non-regular cancellation metadata: {path}")
    if metadata.st_size > limit:
        raise CancellationError(f"cancellation metadata is too large: {path}")
    return path.read_text(encoding="utf-8")


def atomic_write(path: Path, content: str, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def mark_cancelled(run_dir: Path, run_id: str) -> bool:
    marker = run_dir / "provenance/operator_cancellation.json"
    intervention = run_dir / "workspace/operator_intervention.md"
    marker_text = read_regular_text(marker)
    intervention_text = read_regular_text(intervention)
    already_cancelled = False
    if marker_text is not None:
        try:
            record = json.loads(marker_text)
        except json.JSONDecodeError as error:
            raise CancellationError(f"invalid cancellation marker {marker}: {error}")
        if (
            not isinstance(record, dict)
            or record.get("schema_version") != 1
            or record.get("run_id") != run_id
            or record.get("reason") != "operator_cancel"
        ):
            raise CancellationError(f"cancellation marker does not match run: {marker}")
        already_cancelled = True
    else:
        record = {
            "schema_version": 1,
            "run_id": run_id,
            "reason": "operator_cancel",
            "cancelled_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        atomic_write(
            marker,
            json.dumps(record, indent=2, sort_keys=True) + "\n",
            0o444,
        )

    if intervention_text is None or not intervention_text.startswith(
        "# Operator cancellation\n"
    ):
        content = (
            "# Operator cancellation\n\n"
            f"Run `{run_id}` was cancelled by the operator. Stop immediately; "
            "do not retry, resume, or launch additional work.\n"
        )
        if intervention_text:
            content += "\n## Earlier operator note\n\n" + intervention_text
            if not content.endswith("\n"):
                content += "\n"
        atomic_write(intervention, content, 0o444)
    return already_cancelled


def process_alive(pid: int) -> bool:
    try:
        stat_fields = Path(f"/proc/{pid}/stat").read_text(
            encoding="utf-8"
        ).split()
        if len(stat_fields) >= 3 and stat_fields[2] == "Z":
            return False
        os.kill(pid, 0)
    except (FileNotFoundError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    return True


def read_pid(path: Path) -> int | None:
    text = read_regular_text(path, limit=64)
    if text is None:
        return None
    value = text.strip()
    if not value.isdecimal() or int(value) <= 1:
        raise CancellationError(f"invalid PID metadata: {path}")
    return int(value)


def cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, PermissionError):
        return []
    return [part.decode(errors="replace") for part in raw.split(b"\0") if part]


def has_option(arguments: list[str], option: str, value: str) -> bool:
    return any(
        arguments[index] == option and arguments[index + 1] == value
        for index in range(len(arguments) - 1)
    )


def run_path_variants(run_dir: Path) -> set[str]:
    return {
        os.path.abspath(run_dir),
        os.path.realpath(run_dir),
    }


def path_mentions_run(arguments: list[str], run_dir: Path) -> bool:
    variants = run_path_variants(run_dir)
    return any(
        argument == variant or argument.startswith(variant + os.sep)
        for argument in arguments
        for variant in variants
    )


def owned_process(
    pid: int,
    *,
    kind: str,
    run_dir: Path,
    run_id: str,
    executable: str,
) -> bool:
    arguments = cmdline(pid)
    if not arguments or not any(Path(value).name == executable for value in arguments):
        return False
    if kind == "broker":
        return has_option(arguments, "--run-id", run_id) and path_mentions_run(
            arguments, run_dir
        )
    if kind == "supervisor":
        return run_id in arguments and any(
            variant in arguments for variant in run_path_variants(run_dir)
        )
    if kind == "proxy":
        return path_mentions_run(arguments, run_dir)
    if kind == "lease":
        return run_id in arguments or path_mentions_run(arguments, run_dir)
    raise AssertionError(f"unknown ownership kind: {kind}")


def stop_pid(pid: int, grace_seconds: float) -> None:
    if not process_alive(pid):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_seconds
    while process_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    if not process_alive(pid):
        return
    try:
        if os.getsid(pid) == pid:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 2
    while process_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)


def stop_brokers(
    run_dir: Path, run_id: str, grace_seconds: float, warnings: list[str]
) -> int:
    stopped = 0
    candidates = [run_dir / "rpc/broker.pid"]
    roles = run_dir / "rpc_roles"
    if roles.is_dir() and not roles.is_symlink():
        candidates.extend(sorted(roles.glob("*/broker.pid")))
    for pid_file in candidates:
        pid = read_pid(pid_file)
        if pid is None:
            continue
        ready_file = pid_file.with_name("broker.ready.json")
        ready_text = read_regular_text(ready_file)
        try:
            ready = json.loads(ready_text) if ready_text is not None else None
        except json.JSONDecodeError:
            ready = None
        verified = (
            isinstance(ready, dict)
            and ready.get("pid") == pid
            and ready.get("run_id") == run_id
            and owned_process(
                pid,
                kind="broker",
                run_dir=run_dir,
                run_id=run_id,
                executable="rpc_broker.py",
            )
        )
        if process_alive(pid) and not verified:
            warnings.append(f"left unverified broker PID untouched: {pid_file} -> {pid}")
            continue
        if verified:
            stop_pid(pid, grace_seconds)
            if process_alive(pid):
                raise CancellationError(f"broker PID did not exit: {pid}")
            stopped += 1
        pid_file.unlink(missing_ok=True)
        ready_file.unlink(missing_ok=True)
    return stopped


def stop_supervisors(
    run_dir: Path, run_id: str, grace_seconds: float, warnings: list[str]
) -> int:
    stopped = 0
    for harness, executable in SUPERVISORS.items():
        pid_file = run_dir / f"host_control/supervisor/{harness}.pid"
        if not (run_dir / "host_control").exists():
            pid_file = run_dir / f"tmp/{harness}_supervisor.pid"
        pid = read_pid(pid_file)
        if pid is None:
            continue
        verified = owned_process(
            pid,
            kind="supervisor",
            run_dir=run_dir,
            run_id=run_id,
            executable=executable,
        )
        if process_alive(pid) and not verified:
            warnings.append(
                f"left unverified supervisor PID untouched: {pid_file} -> {pid}"
            )
            continue
        if verified:
            stop_pid(pid, grace_seconds)
            if process_alive(pid):
                raise CancellationError(f"supervisor PID did not exit: {pid}")
            stopped += 1
        pid_file.unlink(missing_ok=True)
        (run_dir / f"provenance/{harness}_supervisor/ready.json").unlink(
            missing_ok=True
        )
    return stopped


def expected_tmux_names(run_id: str, harness: str) -> set[str]:
    safe_run = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)
    if harness == "codex":
        suffix = hashlib.sha256(run_id.encode()).hexdigest()[:10]
        return {
            f"posttrain_{safe_run}_{suffix}",
            f"posttrain_codex_{suffix}",
        }
    suffix = hashlib.sha256(f"{harness}:{run_id}".encode()).hexdigest()[:10]
    return {
        f"posttrain_{harness}_{safe_run}_{suffix}",
        f"posttrain_{harness}_{suffix}",
    }


def stop_tmux_sessions(run_dir: Path, run_id: str, warnings: list[str]) -> int:
    stopped = 0
    for harness in SUPERVISORS:
        tmux_file = run_dir / f"host_control/supervisor/{harness}.tmux"
        if not (run_dir / "host_control").exists():
            tmux_file = run_dir / f"tmp/{harness}_supervisor.tmux"
        value = read_regular_text(tmux_file, limit=256)
        if value is None:
            continue
        name = value.strip()
        if name not in expected_tmux_names(run_id, harness):
            warnings.append(f"left unverified tmux session untouched: {tmux_file}")
            continue
        present = subprocess.run(
            ["tmux", "-L", name, "has-session", "-t", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0
        if present:
            completed = subprocess.run(
                ["tmux", "-L", name, "kill-session", "-t", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if completed.returncode:
                raise CancellationError(
                    f"could not stop tmux session {name}: {completed.stderr.strip()}"
                )
            stopped += 1
        tmux_file.unlink(missing_ok=True)
    return stopped


def stop_proxies(
    run_dir: Path, run_id: str, grace_seconds: float, warnings: list[str]
) -> int:
    stopped = 0
    for cache_name, executable in PROXIES.items():
        root = run_dir / f"cache/{cache_name}"
        pid_file = root / "proxy.pid"
        pid = read_pid(pid_file)
        if pid is None:
            continue
        verified = owned_process(
            pid,
            kind="proxy",
            run_dir=run_dir,
            run_id=run_id,
            executable=executable,
        )
        if process_alive(pid) and not verified:
            warnings.append(f"left unverified proxy PID untouched: {pid_file} -> {pid}")
            continue
        if verified:
            stop_pid(pid, grace_seconds)
            if process_alive(pid):
                raise CancellationError(f"proxy PID did not exit: {pid}")
            stopped += 1
        pid_file.unlink(missing_ok=True)
        (root / "ready.json").unlink(missing_ok=True)
    return stopped


def step_belongs_to_run(step_name: str, run_id: str) -> bool:
    prefix = re.sub(r"[^A-Za-z0-9_.-]", "_", f"pt_{run_id}_")
    if len(prefix) >= 120:
        return step_name == prefix[:120]
    suffix = step_name.removeprefix(prefix)
    return step_name.startswith(prefix) and suffix.isdecimal()


def cancel_steps(allocation_job_id: str, run_id: str) -> list[str]:
    if not allocation_job_id:
        return []
    if not allocation_job_id.isdecimal():
        raise CancellationError(f"invalid allocation job id: {allocation_job_id!r}")
    completed = subprocess.run(
        [
            "squeue",
            "--steps",
            "--job",
            allocation_job_id,
            "--noheader",
            "--format=%i|%j",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise CancellationError(
            f"cannot inspect Slurm steps for allocation {allocation_job_id}: "
            f"{completed.stderr.strip()}"
        )
    cancelled: list[str] = []
    for line in completed.stdout.splitlines():
        fields = line.split("|", 1)
        if len(fields) != 2:
            continue
        step_id, step_name = (field.strip() for field in fields)
        if not STEP_ID_RE.fullmatch(step_id) or not step_belongs_to_run(
            step_name, run_id
        ):
            continue
        result = subprocess.run(
            ["scancel", step_id],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if result.returncode:
            raise CancellationError(
                f"could not cancel Slurm step {step_id}: {result.stderr.strip()}"
            )
        cancelled.append(step_id)
    return cancelled


def finalize_leases(
    run_dir: Path,
    run_id: str,
    quota_tool: Path,
    grace_seconds: float,
    warnings: list[str],
    *, allow_partial: bool = False,
) -> list[str]:
    active_root = run_dir / "provenance/gpu_quota_active"
    if not active_root.exists():
        return []
    if active_root.is_symlink() or not active_root.is_dir():
        raise CancellationError(f"invalid active lease directory: {active_root}")
    finalized: list[str] = []
    for lease_path in sorted(active_root.glob("*.json")):
        text = read_regular_text(lease_path)
        if text is None:
            continue
        try:
            record = json.loads(text)
        except json.JSONDecodeError as error:
            raise CancellationError(f"invalid active lease {lease_path}: {error}")
        lease_id = record.get("lease_id")
        if not isinstance(lease_id, str) or lease_id != lease_path.stem:
            raise CancellationError(f"active lease identity mismatch: {lease_path}")
        owner = record.get("owner_pid")
        if owner is not None:
            if record.get("owner_host") == socket.gethostname() and same_process(owner, record.get("owner_start_ticks")):
                stop_pid(owner, grace_seconds)
            pgid = record.get("pgid")
            if pgid and record.get("owner_host") == socket.gethostname() and group_alive(pgid):
                if not verified_group(record):
                    warnings.append(f"active lease {lease_id}: unverified process group {pgid}, left untouched")
                    continue
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + grace_seconds
                while group_alive(pgid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                if group_alive(pgid):
                    os.killpg(pgid, signal.SIGKILL)
                    warnings.append(f"active lease {lease_id}: escalated_to_sigkill={pgid}")
                    deadline = time.monotonic() + 2
                    while group_alive(pgid) and time.monotonic() < deadline:
                        time.sleep(0.05)
                if group_alive(pgid):
                    warnings.append(f"active lease {lease_id}: process group {pgid} remains alive")
                    continue
            if record.get("owner_host") != socket.gethostname() and not record.get("slurm_step_id"):
                warnings.append(f"active lease {lease_id}: owner host cannot be verified here")
                continue
        step_id = record.get("slurm_step_id")
        if step_id:
            if not STEP_ID_RE.fullmatch(step_id):
                raise CancellationError(f"refusing non-step cancellation identity {step_id}")
            result = subprocess.run(["scancel", step_id], capture_output=True, text=True)
            if result.returncode:
                # Accounting reconciliation below decides whether an already
                # completed step can be finalized; a failed scancel is visible.
                warnings.append(f"scancel {step_id}: {result.stderr.strip()}")
        pid = record.get("pid")
        if owner is None and isinstance(pid, int) and not isinstance(pid, bool) and process_alive(pid):
            if owned_process(
                pid,
                kind="lease",
                run_dir=run_dir,
                run_id=run_id,
                executable=Path(cmdline(pid)[0]).name if cmdline(pid) else "",
            ):
                stop_pid(pid, grace_seconds)
            if process_alive(pid):
                warnings.append(
                    f"active lease {lease_id} still has unverified live PID {pid}"
                )
                continue
        completed = subprocess.run(
            [
                sys.executable,
                str(quota_tool),
                "finalize",
                "--run-dir",
                str(run_dir),
                "--lease-id",
                lease_id,
                "--exit-code",
                "130",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if completed.returncode:
            raise CancellationError(
                f"could not finalize lease {lease_id}: {completed.stderr.strip()}"
            )
        finalized.append(lease_id)
    remaining = [path for path in active_root.glob("*.json") if regular_file(path)]
    if remaining and not allow_partial:
        raise CancellationError(
            "active GPU leases remain after cancellation: "
            + ", ".join(path.stem for path in remaining)
            + ("; " + "; ".join(warnings) if warnings else "")
        )
    return finalized


def cancel_run(args: argparse.Namespace) -> dict:
    run_dir = Path(os.path.abspath(args.run_dir))
    if not TOKEN_RE.fullmatch(args.run_id):
        raise CancellationError("invalid run id")
    if run_dir.name != args.run_id or not run_dir.is_dir() or run_dir.is_symlink():
        raise CancellationError(f"invalid run directory: {run_dir}")
    warnings: list[str] = []
    already_cancelled = mark_cancelled(run_dir, args.run_id)
    brokers = stop_brokers(run_dir, args.run_id, args.grace_seconds, warnings)
    supervisors = stop_supervisors(
        run_dir, args.run_id, args.grace_seconds, warnings
    )
    proxies = stop_proxies(run_dir, args.run_id, args.grace_seconds, warnings)
    tmux_sessions = stop_tmux_sessions(run_dir, args.run_id, warnings)
    steps = cancel_steps(args.allocation_job_id, args.run_id)
    leases = finalize_leases(
        run_dir,
        args.run_id,
        Path(args.quota_tool),
        args.grace_seconds,
        warnings,
        allow_partial=True,
    )
    remaining = []
    for path in sorted((run_dir / "provenance/gpu_quota_active").glob("*.json")):
        text = read_regular_text(path)
        record = json.loads(text) if text else {}
        remaining.append({key: record.get(key) for key in ("lease_id", "owner_host", "pgid", "reconcile_status")})
    return {
        "schema_version": 1,
        "run_id": args.run_id,
        "already_cancelled": already_cancelled,
        "brokers_stopped": brokers,
        "supervisors_stopped": supervisors,
        "proxies_stopped": proxies,
        "tmux_sessions_stopped": tmux_sessions,
        "slurm_steps_cancelled": steps,
        "leases_finalized": leases,
        "status": "partial" if remaining else "cancelled",
        "remaining_leases": remaining,
        "warnings": warnings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--allocation-job-id", default="")
    parser.add_argument("--quota-tool", required=True)
    parser.add_argument("--grace-seconds", type=float, default=12.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.grace_seconds < 0:
        raise SystemExit("--grace-seconds must be nonnegative")
    try:
        result = cancel_run(args)
    except (CancellationError, OSError, ValueError) as error:
        print(f"cancel_run: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 1 if result["status"] == "partial" else 0


if __name__ == "__main__":
    raise SystemExit(main())
