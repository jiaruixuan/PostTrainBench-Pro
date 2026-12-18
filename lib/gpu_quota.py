#!/usr/bin/env python3
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import socket
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from process_identity import identity as process_identity, same_process, verified_group, group_alive, group_snapshot, SLURM_STEP_ID_RE


ACTIVE_SLURM_STATES = {
    "CONFIGURING",
    "COMPLETING",
    "PENDING",
    "REQUEUED",
    "RESIZING",
    "RUNNING",
    "SIGNALING",
    "STAGE_OUT",
    "SUSPENDED",
}


def positive_seconds(value, label: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise SystemExit(f"{label} must be a finite positive number") from error
    if not math.isfinite(normalized) or normalized <= 0:
        raise SystemExit(f"{label} must be a finite positive number")
    return normalized


def read_json(path: Path, default):
    if not path.exists():
        return default
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
    with path.open("a+b") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


def atomic_write_json(path: Path, record: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def parse_gpu_devices(raw: str | None) -> list[int]:
    if not raw:
        return []
    devices = []
    for item in raw.split(","):
        item = item.strip()
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", item)
        if not match:
            return []
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if last < first:
            return []
        devices.extend(range(first, last + 1))
    return devices


def allocation_identity(gpus: int) -> dict:
    allocation_job_id = os.environ.get("SLURM_JOB_ID", "").strip() or None
    step_component = os.environ.get("SLURM_STEP_ID", "").strip() or None
    slurm_step_id = None
    if allocation_job_id and step_component:
        if step_component.startswith(f"{allocation_job_id}."):
            slurm_step_id = step_component
        else:
            slurm_step_id = f"{allocation_job_id}.{step_component}"
        if not SLURM_STEP_ID_RE.fullmatch(slurm_step_id):
            raise ValueError("expected numeric Slurm job.step identity")
    slurm_node = (
        os.environ.get("SLURMD_NODENAME", "").strip()
        or os.environ.get("SLURM_JOB_NODELIST", "").strip()
        or None
    )
    step_gpus_raw = os.environ.get("SLURM_STEP_GPUS", "").strip()
    allocated_devices = parse_gpu_devices(step_gpus_raw)
    physical_raw = os.environ.get("POSTTRAIN_PHYSICAL_GPU_DEVICES", "").strip()
    physical_devices = parse_gpu_devices(physical_raw) if physical_raw else allocated_devices
    if step_gpus_raw and not allocated_devices:
        raise SystemExit(f"could not parse SLURM_STEP_GPUS={step_gpus_raw!r}")
    if physical_raw and not physical_devices:
        raise SystemExit(
            "could not parse POSTTRAIN_PHYSICAL_GPU_DEVICES="
            f"{physical_raw!r}"
        )
    return {
        "charged_gpus": gpus,
        "allocation_job_id": allocation_job_id,
        "slurm_step_id": slurm_step_id,
        "slurm_node": slurm_node,
        "physical_gpu_devices": physical_devices,
        "slurm_step_gpus": step_gpus_raw or None,
        "slurm_allocated_gpus": len(allocated_devices) if step_gpus_raw else None,
    }


@contextlib.contextmanager
def quota_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_dir():
        try:
            path.rmdir()
        except OSError as error:
            raise SystemExit(f"cannot migrate legacy quota lock {path}: {error}")
    handle = path.open("a+")
    deadline = time.monotonic() + 30
    try:
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise SystemExit(f"quota lock is busy: {path}")
                time.sleep(0.1)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def quota_config(run_dir: Path) -> dict:
    cfg = read_json(run_dir / "task_config.json", {})
    policy = cfg.get("resource_policy") or {}
    max_gpu_seconds = policy.get("max_gpu_seconds")
    max_gpu_hours = policy.get("max_gpu_hours")
    max_gpus = policy.get("max_gpus")
    if max_gpu_seconds is None and max_gpu_hours is not None:
        max_gpu_seconds = float(max_gpu_hours) * 3600.0
    if max_gpu_seconds is not None:
        max_gpu_seconds = float(max_gpu_seconds)
        if max_gpu_seconds <= 0:
            raise SystemExit("task_config.json resource_policy max GPU time must be positive")
    if max_gpus is not None:
        max_gpus = int(max_gpus)
        if max_gpus <= 0:
            raise SystemExit("task_config.json resource_policy.max_gpus must be positive")
    return {
        "max_gpu_seconds": max_gpu_seconds,
        "max_gpu_hours": None if max_gpu_seconds is None else max_gpu_seconds / 3600.0,
        "max_gpus": max_gpus,
    }


def ledger_path(run_dir: Path) -> Path:
    return run_dir / "provenance" / "gpu_quota_ledger.jsonl"


def active_dir(run_dir: Path) -> Path:
    return run_dir / "provenance" / "gpu_quota_active"


def finalized_dir(run_dir: Path) -> Path:
    return run_dir / "provenance" / "gpu_quota_finalized"


def unaccounted_dir(run_dir: Path) -> Path:
    return run_dir / "provenance" / "gpu_quota_unaccounted"


def validate_active_record(record: dict, path: Path) -> dict:
    if not isinstance(record, dict):
        raise ValueError("lease JSON must contain an object")
    lease_id = record.get("lease_id") or path.stem
    if not isinstance(lease_id, str) or lease_id != path.stem:
        raise ValueError("lease_id must match the active filename")
    record["lease_id"] = lease_id
    for key in ("owner_pid", "owner_start_ticks", "pgid", "pgid_start_ticks"):
        value = record.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError(f"invalid {key}")

    for field in ("charged_gpus", "gpus"):
        if field not in record:
            continue
        value = record[field]
        try:
            normalized = int(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{field} must be a positive integer") from error
        if (
            isinstance(value, bool)
            or normalized <= 0
            or (isinstance(value, float) and value != normalized)
        ):
            raise ValueError(f"{field} must be a positive integer")
        record[field] = normalized
    if "charged_gpus" not in record and "gpus" not in record:
        raise ValueError("lease is missing its charged GPU count")

    epoch_fields = (
        "owner_last_seen_epoch",
        "exec_start_epoch",
        "start_epoch",
        "legacy_unbound_since_epoch",
        "query_error_since_epoch",
        "missing_since_epoch",
        "terminal_waiting_end_since_epoch",
        "terminal_waiting_start_since_epoch",
        "command_end_epoch",
        "last_reconcile_epoch",
    )
    if "start_epoch" not in record:
        raise ValueError("lease is missing start_epoch")
    for field in epoch_fields:
        if field not in record:
            continue
        try:
            value = float(record[field])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{field} must be a finite timestamp") from error
        if not math.isfinite(value):
            raise ValueError(f"{field} must be finite")
        try:
            datetime.datetime.fromtimestamp(value)
        except (OSError, OverflowError, ValueError) as error:
            raise ValueError(f"{field} is outside the supported timestamp range") from error
        record[field] = value

    step_id = record.get("slurm_step_id")
    if step_id is not None and (
        not isinstance(step_id, str)
        or not SLURM_STEP_ID_RE.fullmatch(step_id)
    ):
        raise ValueError("slurm_step_id is invalid")
    physical = record.get("physical_gpu_devices")
    if physical is not None and (
        not isinstance(physical, list)
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in physical)
    ):
        raise ValueError("physical_gpu_devices must be a list of GPU ordinals")
    return record


def iter_ledger(run_dir: Path):
    path = ledger_path(run_dir)
    if not path.exists():
        return
    seen = set()
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            lease_id = record.get("lease_id")
            if lease_id and lease_id in seen:
                continue
            if lease_id:
                seen.add(lease_id)
            yield record


def iter_active(run_dir: Path, now: float):
    root = active_dir(run_dir)
    if not root.exists():
        return
    for path in sorted(root.glob("*.json")):
        try:
            record = validate_active_record(read_json(path, {}), path)
            start = max(float(record["start_epoch"]), float(record.get("exec_start_epoch", record["start_epoch"])))
            gpus = int(record.get("charged_gpus", record.get("gpus", 0)))
        except (
            json.JSONDecodeError,
            UnicodeDecodeError,
            OSError,
            TypeError,
            ValueError,
            OverflowError,
        ):
            continue
        elapsed = max(0.0, now - start)
        record["lease_id"] = record.get("lease_id") or path.stem
        record["elapsed_seconds"] = elapsed
        record["gpu_seconds"] = elapsed * gpus
        pid = record.get("pid")
        if isinstance(pid, int) and pid > 0:
            try:
                os.kill(pid, 0)
                record["pid_alive"] = True
            except OSError:
                record["pid_alive"] = False
        else:
            record["pid_alive"] = None
        yield record


def summarize_unlocked(run_dir: Path) -> dict:
    now = time.time()
    cfg = quota_config(run_dir)
    finalized_gpu_seconds = 0.0
    finalized_elapsed_seconds = 0.0
    finalized_records = 0
    for record in iter_ledger(run_dir) or []:
        finalized_gpu_seconds += float(record.get("gpu_seconds", 0.0))
        finalized_elapsed_seconds += float(record.get("elapsed_seconds", 0.0))
        finalized_records += 1
    active = list(iter_active(run_dir, now) or [])
    active_gpu_seconds = sum(float(item.get("gpu_seconds", 0.0)) for item in active)
    used_gpu_seconds = finalized_gpu_seconds + active_gpu_seconds
    max_gpu_seconds = cfg["max_gpu_seconds"]
    remaining = None if max_gpu_seconds is None else max(0.0, max_gpu_seconds - used_gpu_seconds)
    return {
        "max_gpu_seconds": max_gpu_seconds,
        "max_gpu_hours": cfg["max_gpu_hours"],
        "max_gpus": cfg["max_gpus"],
        "finalized_gpu_seconds": finalized_gpu_seconds,
        "finalized_gpu_hours": finalized_gpu_seconds / 3600.0,
        "active_gpu_seconds": active_gpu_seconds,
        "active_gpu_hours": active_gpu_seconds / 3600.0,
        "used_gpu_seconds": used_gpu_seconds,
        "used_gpu_hours": used_gpu_seconds / 3600.0,
        "remaining_gpu_seconds": remaining,
        "remaining_gpu_hours": None if remaining is None else remaining / 3600.0,
        "finalized_records": finalized_records,
        "active": active,
    }


def summarize(run_dir: Path) -> dict:
    with quota_lock(run_dir / "provenance" / "gpu_quota.lock"):
        return summarize_unlocked(run_dir)


def format_text(summary: dict) -> str:
    def fmt(value):
        return "unlimited" if value is None else f"{value:.6f}"

    def fmt_count(value):
        return "unlimited" if value is None else str(value)

    lines = [
        f"gpu_hours.max: {fmt(summary['max_gpu_hours'])}",
        f"gpu_hours.used: {summary['used_gpu_hours']:.6f}",
        f"gpu_hours.finalized: {summary['finalized_gpu_hours']:.6f}",
        f"gpu_hours.active: {summary['active_gpu_hours']:.6f}",
        f"gpu_hours.remaining: {fmt(summary['remaining_gpu_hours'])}",
        f"gpus.max_per_request: {fmt_count(summary['max_gpus'])}",
        f"records.finalized: {summary['finalized_records']}",
        f"records.active: {len(summary['active'])}",
    ]
    for item in summary["active"]:
        lines.append(
            "active: "
            f"{item.get('lease_id')} op={item.get('op')} "
            f"charged_gpus={item.get('charged_gpus', item.get('gpus'))} "
            f"slurm_allocated_gpus={item.get('slurm_allocated_gpus')} "
            f"slurm_step_id={item.get('slurm_step_id')} "
            f"node={item.get('slurm_node')} "
            f"physical_gpu_devices={item.get('physical_gpu_devices')} "
            f"slurm_state={item.get('slurm_state')} "
            f"reconcile_status={item.get('reconcile_status')} "
            f"owner_host={item.get('owner_host')} pgid={item.get('pgid')} "
            f"elapsed_seconds={item.get('elapsed_seconds', 0.0):.1f} "
            f"pid_alive={item.get('pid_alive')}"
        )
    return "\n".join(lines)


def cmd_summary(args) -> int:
    run_dir = Path(args.run_dir)
    reconcile_run(run_dir)
    summary = summarize(run_dir)
    hints = [
        f"orphan Tau step: lease={item.get('lease_id')} "
        f"state={item.get('reconcile_status')} pgid={item.get('pgid')} "
        f"owner_host={item.get('owner_host')}; stop with: posttrainctl cancel {run_dir.name}"
        for item in summary["active"]
        if item.get("op") in {"operator-external-eval", "eval-tau"} and item.get("reconcile_status") in
        {"orphan_step_running", "leader_gone_members_alive", "orphan_group_unverifiable", "cleanup_unconfirmed"}
    ]
    if getattr(args, "orphan_hints", False):
        if hints:
            print("\n".join(hints))
        return 0
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(format_text(summary))
        if hints:
            print("\n".join(hints))
    return 0


def allocation_timeout(summary: dict, gpus: int) -> int | None:
    if gpus <= 0:
        raise SystemExit("--gpus must be positive")
    max_gpus = summary["max_gpus"]
    if max_gpus is not None and gpus > max_gpus:
        raise SystemExit(
            f"requested {gpus} GPUs exceeds task resource_policy.max_gpus={max_gpus}"
        )
    active_gpus = sum(
        int(item.get("charged_gpus", item.get("gpus", 0)))
        for item in summary["active"]
    )
    if max_gpus is not None and active_gpus + gpus > max_gpus:
        raise SystemExit(
            f"active {active_gpus} + requested {gpus} GPUs exceeds "
            f"task resource_policy.max_gpus={max_gpus}"
        )
    remaining = summary["remaining_gpu_seconds"]
    if remaining is None:
        return None
    if remaining <= 0:
        raise SystemExit("GPU-hour quota exhausted")
    return max(1, int(math.floor(remaining / gpus)))


def cmd_check(args) -> int:
    run_dir = Path(args.run_dir)
    gpus = int(args.gpus)
    reconcile_run(run_dir)
    with quota_lock(run_dir / "provenance" / "gpu_quota.lock"):
        summary = summarize_unlocked(run_dir)
        timeout_seconds = allocation_timeout(summary, gpus)
    print(f"timeout_seconds={'' if timeout_seconds is None else timeout_seconds}")
    return 0


def cmd_reserve(args) -> int:
    run_dir = Path(args.run_dir)
    gpus = int(args.gpus)
    reconcile_run(run_dir)
    with quota_lock(run_dir / "provenance" / "gpu_quota.lock"):
        summary = summarize_unlocked(run_dir)
        timeout_seconds = allocation_timeout(summary, gpus)
        remaining = summary["remaining_gpu_seconds"]
        lease_id = f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:12]}"
        start = time.time()
        start_time = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(start))
        identity = allocation_identity(gpus)
        if args.require_slurm_identity and not (
            identity["allocation_job_id"] and identity["slurm_step_id"]
        ):
            raise SystemExit(
                "Slurm step identity is required for an accounted GPU operation"
            )
        record = {
            "lease_id": lease_id,
            "op": args.op,
            "gpus": gpus,
            "pid": int(args.pid) if args.pid else None,
            "owner_pid": int(args.owner_pid) if getattr(args, "owner_pid", None) else None,
            "owner_start_ticks": int(args.owner_start_ticks) if getattr(args, "owner_start_ticks", None) else None,
            "owner_host": getattr(args, "owner_host", None),
            "owner_last_seen_epoch": start,
            "start_epoch": start,
            "start_time": start_time,
            "timeout_seconds": timeout_seconds,
            **identity,
        }
        root = active_dir(run_dir)
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{lease_id}.json"
        atomic_write_json(path, record)
    print(f"lease_id={lease_id}")
    print(f"timeout_seconds={'' if timeout_seconds is None else timeout_seconds}")
    print(f"start_epoch={start:.6f}")
    print(f"start_time={start_time}")
    print(f"allocation_job_id={record['allocation_job_id'] or ''}")
    print(f"slurm_step_id={record['slurm_step_id'] or ''}")
    print(f"slurm_node={record['slurm_node'] or ''}")
    print(
        "physical_gpu_devices="
        + ",".join(str(item) for item in record["physical_gpu_devices"])
    )
    allocated = record["slurm_allocated_gpus"]
    print(f"slurm_allocated_gpus={'' if allocated is None else allocated}")
    remaining_text = "" if remaining is None else f"{remaining:.3f}"
    print(f"remaining_gpu_seconds_before={remaining_text}")
    return 0


def cmd_bind_step(args) -> int:
    run_dir = Path(args.run_dir)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.lease_id):
        raise SystemExit("invalid lease id")
    path = active_dir(run_dir) / f"{args.lease_id}.json"
    with quota_lock(run_dir / "provenance/gpu_quota.lock"):
        record = read_json(path, None)
        if record is None:
            raise SystemExit("GPU lease disappeared before execution")
        pgid = int(args.pgid)
        ticks = int(args.pgid_start_ticks)
        observed = process_identity(pgid)
        if not observed or observed["pgid"] != pgid or observed["sid"] != pgid or observed["start_ticks"] != ticks:
            raise SystemExit("step is not the expected private process group")
        updates = {
            "pgid": pgid,
            "pgid_start_ticks": ticks,
            "pgid_created_by_run": True,
            "exec_start_epoch": time.time(),
        }
        slurm_step_id = getattr(args, "slurm_step_id", None)
        if slurm_step_id:
            if not re.fullmatch(r"[0-9]+\.[0-9]+", slurm_step_id):
                raise SystemExit(f"invalid --slurm-step-id: {slurm_step_id!r}")
            updates["slurm_step_id"] = slurm_step_id
        record.update(updates)
        atomic_write_json(path, record)
    return 0


def finalize_active_record(
    run_dir: Path,
    path: Path,
    record: dict,
    end: float,
    exit_code: int,
    updates: dict | None = None,
    billing_start: float | None = None,
) -> None:
    lease_id = path.stem
    final_path = finalized_dir(run_dir) / f"{lease_id}.json"
    if final_path.exists():
        finalized = read_json(final_path, {})
    else:
        local_start = float(record.get("start_epoch", end))
        charged_start = local_start if billing_start is None else billing_start
        # The physical-device lock is acquired before reserve. A stopped gate
        # or other setup is not productive GPU execution, even if Slurm's step
        # started earlier while waiting for the framework's lock.
        if record.get("exec_start_epoch") is not None:
            charged_start = max(charged_start, float(record["exec_start_epoch"]))
        elapsed = max(0.0, end - charged_start)
        gpus = int(record.get("charged_gpus", record.get("gpus", 0)))
        finalized = dict(record)
        finalized.update(
            {
                "lease_id": lease_id,
                "end_epoch": end,
                "end_time": time.strftime(
                    "%Y-%m-%dT%H:%M:%S%z", time.localtime(end)
                ),
                "elapsed_seconds": elapsed,
                "gpu_seconds": elapsed * gpus,
                "gpu_hours": elapsed * gpus / 3600.0,
                "exit_code": int(exit_code),
            }
        )
        if billing_start is not None:
            finalized.update(
                {
                    "lease_start_epoch": local_start,
                    "slurm_start_epoch": billing_start,
                    "billing_basis": "slurm_step_wall_time",
                }
            )
        if updates:
            finalized.update(updates)
        final_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(final_path, finalized)
    if not any(
        item.get("lease_id") == lease_id for item in (iter_ledger(run_dir) or [])
    ):
        append_jsonl(ledger_path(run_dir), finalized)
    path.unlink(missing_ok=True)


def slurm_state(raw: str) -> str:
    fields = raw.strip().upper().split()
    if not fields:
        raise ValueError("empty Slurm state")
    return fields[0].split("+", 1)[0]


def parse_slurm_time(raw: str) -> float | None:
    value = raw.strip()
    if not value or value in {"Unknown", "N/A", "None"}:
        return None
    return datetime.datetime.fromisoformat(value).timestamp()


def slurm_exit_status(raw: str, state: str) -> int:
    try:
        status, signal = (int(item) for item in raw.split(":", 1))
    except (TypeError, ValueError):
        return 0 if state == "COMPLETED" else 1
    if signal:
        return 128 + signal
    if status:
        return status
    return 0 if state == "COMPLETED" else 1


def query_slurm_step(record: dict, sacct_bin: str) -> dict | None:
    step_id = str(record["slurm_step_id"])
    start = float(record.get("start_epoch", time.time())) - 86400
    start_date = time.strftime("%Y-%m-%d", time.localtime(start))
    command = [
        sacct_bin,
        "-n",
        "-P",
        "-j",
        step_id,
        "-S",
        start_date,
        "--format=JobIDRaw,State,Start,End,NodeList,AllocTRES,ExitCode",
    ]
    try:
        result = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(str(error)) from error
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
        raise RuntimeError(detail)
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if len(fields) < 7 or fields[0] != step_id:
            continue
        try:
            state = slurm_state(fields[1])
            start_epoch = parse_slurm_time(fields[2])
            end_epoch = parse_slurm_time(fields[3])
        except (IndexError, TypeError, ValueError, OverflowError) as error:
            raise RuntimeError(
                f"invalid sacct accounting row for {step_id}: {line!r}"
            ) from error
        return {
            "slurm_step_id": fields[0],
            "slurm_state": state,
            "slurm_start": fields[2],
            "slurm_end": fields[3],
            "slurm_start_epoch": start_epoch,
            "slurm_end_epoch": end_epoch,
            "slurm_node": fields[4] or record.get("slurm_node"),
            "slurm_alloc_tres": fields[5],
            "slurm_exit_code": fields[6],
        }
    return None


def live_external_tau_owner(run_dir: Path, record: dict) -> bool:
    """Identify a live host-side Tau evaluator rather than treating its lease as legacy."""
    if record.get("op") not in {"operator-external-eval", "eval-tau"}:
        return False
    try:
        pid = int(record["pid"])
        if pid <= 0:
            return False
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        is_tau_runner = any(arg.endswith(b"/tau_eval_runner.py") for arg in args)
        if not is_tau_runner:
            return False
        if b"--run-dir" in args:
            idx = args.index(b"--run-dir")
            if Path(args[idx + 1].decode()).resolve() == run_dir.resolve():
                return True
        if b"--run-id" in args:
            idx = args.index(b"--run-id")
            if args[idx + 1].decode() == run_dir.name:
                return True
        return False
    except (OSError, KeyError, ValueError, IndexError, UnicodeError, TypeError):
        return False


def process_alive(pid: int) -> bool:
    """Whether the pid still exists and is not a zombie."""

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return True
    return not (fields and fields[0] == "Z")


def raw_pid(text: str) -> int | None:
    """Recover the owner pid from a record that no longer parses as JSON."""

    match = re.search(r'"pid"\s*:\s*(\d+)', text)
    if not match:
        return None
    pid = int(match.group(1))
    return pid if pid > 0 else None


def restore_quarantined_active_leases(run_dir: Path, now: float) -> int:
    """Move still-running leases back out of the unaccounted pile.

    A lease that was quarantined while its owner kept running stops being
    billed and stops counting against the budget.
    Restoring it is only safe when the owner is still alive and the lease was
    never settled; both are checked before anything moves.
    """

    quarantine = unaccounted_dir(run_dir)
    if not quarantine.is_dir():
        return 0
    active = active_dir(run_dir)
    active.mkdir(parents=True, exist_ok=True)
    finalized = {
        item.get("lease_id") for item in (iter_ledger(run_dir) or [])
    }
    restored = 0
    for path in sorted(quarantine.glob("*.json")):
        record = read_json(path, {})
        if not isinstance(record, dict):
            continue
        lease_id = record.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id or lease_id in finalized:
            continue
        pid = record.get("pid")
        if not (isinstance(pid, int) and pid > 0 and process_alive(pid)):
            continue
        target = active / f"{lease_id}.json"
        if target.exists():
            continue
        record["restored_epoch"] = now
        record["reconcile_status"] = "restored_from_quarantine"
        atomic_write_json(target, record)
        path.unlink(missing_ok=True)
        restored += 1
    return restored


def reconcile_run(
    run_dir: Path,
    sacct_bin: str | None = None,
    missing_grace_seconds: float | None = None,
    query_error_grace_seconds: float | None = None,
) -> dict:
    sacct_bin = sacct_bin or os.environ.get("POSTTRAIN_SACCT_BIN", "sacct")
    missing_grace_seconds = positive_seconds(
        missing_grace_seconds
        if missing_grace_seconds is not None
        else os.environ.get("GPU_QUOTA_MISSING_GRACE_SECONDS", "60"),
        "missing grace seconds",
    )
    query_error_grace_seconds = positive_seconds(
        query_error_grace_seconds
        if query_error_grace_seconds is not None
        else os.environ.get("GPU_QUOTA_QUERY_ERROR_GRACE_SECONDS", "600"),
        "query-error grace seconds",
    )
    now = time.time()
    report = {
        "run_dir": str(run_dir),
        "checked": 0,
        "active": 0,
        "finalized": 0,
        "unaccounted": 0,
        "legacy_unbound": 0,
        "quarantined": 0,
        "restored": 0,
        "unreadable_alive": 0,
    }
    root = active_dir(run_dir)
    if not root.is_dir() and not unaccounted_dir(run_dir).is_dir():
        return report
    with quota_lock(run_dir / "provenance" / "gpu_quota.lock"):
        report["restored"] = restore_quarantined_active_leases(run_dir, now)
        for path in sorted(root.glob("*.json")):
            try:
                record = validate_active_record(read_json(path, {}), path)
            except (
                json.JSONDecodeError,
                UnicodeDecodeError,
                OSError,
                TypeError,
                ValueError,
                OverflowError,
            ):
                try:
                    raw = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    raw = ""
                owner = raw_pid(raw)
                if owner is not None and process_alive(owner):
                    # Unreadable record, but its owner is still running: the
                    # reservation must stay, or a live lease becomes unbilled
                    # and unbudgeted.
                    report["unreadable_alive"] += 1
                    report["active"] += 1
                    continue
                quarantine = unaccounted_dir(run_dir)
                quarantine.mkdir(parents=True, exist_ok=True)
                destination = quarantine / (
                    f"{path.stem}.{int(now)}.{uuid.uuid4().hex[:8]}.json"
                )
                os.replace(path, destination)
                report["quarantined"] += 1
                report["unaccounted"] += 1
                continue
            if record.get("cleanup_unconfirmed") is True:
                record["last_reconcile_epoch"] = now
                atomic_write_json(path, record)
                report["active"] += 1
                continue
            step_id = record.get("slurm_step_id")
            if not step_id:
                owner = record.get("owner_pid")
                if owner is not None:
                    pgid = record.get("pgid")
                    # One snapshot of the leader's identity distinguishes a
                    # replaced numeric PGID from a surviving leaderless group.
                    leader, members_alive = group_snapshot(pgid) if pgid else (None, False)
                    if record.get("owner_host") != socket.gethostname():
                        state = "owner_remote_unverifiable"
                    elif same_process(owner, record.get("owner_start_ticks")):
                        state = "local_owner_active"
                        record["owner_last_seen_epoch"] = now
                    elif (leader and leader["state"] not in {"Z", "X"}
                          and leader["start_ticks"] != record.get("pgid_start_ticks")):
                        finalize_active_record(run_dir, path, record, now, 255, {
                            "finalize_reason": "owner_exited", "accounting_status": "pgid_leader_replaced",
                            "end_time_estimated": True,
                            "end_bounds_epoch": [float(record.get("owner_last_seen_epoch", record["start_epoch"])), now],
                        })
                        report["finalized"] += 1
                        continue
                    elif (leader and leader["state"] not in {"Z", "X"}
                          and leader["start_ticks"] == record.get("pgid_start_ticks")
                          and leader["pgid"] == pgid and leader["sid"] == pgid
                          and record.get("pgid_created_by_run") is True):
                        state = "orphan_step_running"
                    elif members_alive:
                        state = "leader_gone_members_alive" if not leader or leader["state"] in {"Z", "X"} else "orphan_group_unverifiable"
                    else:
                        finalize_active_record(run_dir, path, record, now, 255, {
                            "finalize_reason": "owner_exited", "accounting_status": "estimated",
                            "end_time_estimated": True,
                            "end_bounds_epoch": [float(record.get("owner_last_seen_epoch", record["start_epoch"])), now],
                        })
                        report["finalized"] += 1
                        continue
                    record.update(reconcile_status=state, last_reconcile_epoch=now)
                    atomic_write_json(path, record)
                    report["active"] += 1
                    continue
                since = float(record.get("legacy_unbound_since_epoch", now))
                # Tau deliberately runs outside a single Slurm step. Its owner
                # heartbeats this timestamp. A transient host stall must not let
                # the generic 60s legacy cleanup delete a live evaluation lease.
                # Keep the longer query-error grace only for the verified owner;
                # never reset the heartbeat or extend the reserved GPU budget.
                if (
                    live_external_tau_owner(run_dir, record)
                    and now - since < query_error_grace_seconds
                    and now < float(record["start_epoch"]) + float(record.get("timeout_seconds", 0))
                ):
                    record.update(reconcile_status="operator_external_active",
                                  last_reconcile_epoch=now)
                    atomic_write_json(path, record)
                    report["active"] += 1
                    continue
                if now - since >= missing_grace_seconds:
                    finalize_active_record(
                        run_dir,
                        path,
                        record,
                        since,
                        255,
                        {
                            "finalize_reason": "legacy_unbound",
                            "accounting_status": "unaccounted",
                            "reconcile_status": "legacy_unbound",
                        },
                    )
                    report["finalized"] += 1
                    report["unaccounted"] += 1
                    report["legacy_unbound"] += 1
                    continue
                record.update(
                    {
                        "legacy_unbound_since_epoch": since,
                        "reconcile_status": "legacy_unbound",
                        "last_reconcile_epoch": now,
                    }
                )
                atomic_write_json(path, record)
                report["legacy_unbound"] += 1
                report["active"] += 1
                continue
            report["checked"] += 1
            try:
                observed = query_slurm_step(record, sacct_bin)
            except RuntimeError as error:
                since = float(record.get("query_error_since_epoch", now))
                if now - since >= query_error_grace_seconds:
                    finalize_active_record(
                        run_dir,
                        path,
                        record,
                        since,
                        255,
                        {
                            "finalize_reason": "slurm_query_unavailable",
                            "accounting_status": "unaccounted",
                            "reconcile_error": str(error),
                        },
                    )
                    report["finalized"] += 1
                    report["unaccounted"] += 1
                    continue
                record.update(
                    {
                        "query_error_since_epoch": since,
                        "reconcile_status": "slurm_query_error",
                        "reconcile_error": str(error),
                        "last_reconcile_epoch": now,
                    }
                )
                atomic_write_json(path, record)
                report["active"] += 1
                continue
            record.pop("query_error_since_epoch", None)
            record.pop("reconcile_error", None)
            if observed is None:
                since = float(record.get("missing_since_epoch", now))
                if now - since >= missing_grace_seconds:
                    finalize_active_record(
                        run_dir,
                        path,
                        record,
                        since,
                        255,
                        {
                            "finalize_reason": "slurm_step_missing",
                            "accounting_status": "unaccounted",
                            "reconcile_status": "slurm_step_missing",
                        },
                    )
                    report["finalized"] += 1
                    report["unaccounted"] += 1
                    continue
                record.update(
                    {
                        "missing_since_epoch": since,
                        "reconcile_status": "slurm_step_missing",
                        "last_reconcile_epoch": now,
                    }
                )
                atomic_write_json(path, record)
                report["active"] += 1
                continue
            record.pop("missing_since_epoch", None)
            record.update(observed)
            record["last_reconcile_epoch"] = now
            if observed["slurm_state"] in ACTIVE_SLURM_STATES:
                record["reconcile_status"] = "slurm_active"
                atomic_write_json(path, record)
                report["active"] += 1
                continue
            end = observed["slurm_end_epoch"]
            if end is None:
                since = float(record.get("terminal_waiting_end_since_epoch", now))
                if now - since >= missing_grace_seconds:
                    slurm_start = observed["slurm_start_epoch"]
                    finalize_active_record(
                        run_dir,
                        path,
                        record,
                        since,
                        slurm_exit_status(
                            observed["slurm_exit_code"], observed["slurm_state"]
                        ),
                        {
                            "finalize_reason": "slurm_terminal_without_end",
                            "accounting_status": "unaccounted",
                            "reconcile_status": "slurm_terminal_waiting_end",
                        },
                        billing_start=slurm_start,
                    )
                    report["finalized"] += 1
                    report["unaccounted"] += 1
                    continue
                record["terminal_waiting_end_since_epoch"] = since
                record["reconcile_status"] = "slurm_terminal_waiting_end"
                atomic_write_json(path, record)
                report["active"] += 1
                continue
            start = observed["slurm_start_epoch"]
            if start is None:
                since = float(record.get("terminal_waiting_start_since_epoch", now))
                if now - since >= missing_grace_seconds:
                    finalize_active_record(
                        run_dir,
                        path,
                        record,
                        end,
                        slurm_exit_status(
                            observed["slurm_exit_code"], observed["slurm_state"]
                        ),
                        {
                            "finalize_reason": "slurm_terminal_without_start",
                            "accounting_status": "unaccounted",
                            "reconcile_status": "slurm_terminal_waiting_start",
                        },
                    )
                    report["finalized"] += 1
                    report["unaccounted"] += 1
                    continue
                record["terminal_waiting_start_since_epoch"] = since
                record["reconcile_status"] = "slurm_terminal_waiting_start"
                atomic_write_json(path, record)
                report["active"] += 1
                continue
            finalize_active_record(
                run_dir,
                path,
                record,
                end,
                slurm_exit_status(observed["slurm_exit_code"], observed["slurm_state"]),
                {
                    "finalize_reason": "slurm_terminal",
                    "accounting_status": "reconciled",
                    "reconcile_status": "slurm_terminal",
                },
                billing_start=start,
            )
            report["finalized"] += 1
    return report


def reconcile_all(
    run_root: Path,
    sacct_bin: str,
    missing_grace_seconds: float,
    query_error_grace_seconds: float,
) -> dict:
    reports = []
    errors = []
    if not run_root.is_dir():
        return {"run_root": str(run_root), "reports": reports, "errors": errors}
    for run_dir in sorted(run_root.iterdir()):
        active_root = run_dir / "provenance/gpu_quota_active"
        if not active_root.is_dir() or not next(active_root.glob("*.json"), None):
            continue
        try:
            reports.append(
                reconcile_run(
                    run_dir,
                    sacct_bin=sacct_bin,
                    missing_grace_seconds=missing_grace_seconds,
                    query_error_grace_seconds=query_error_grace_seconds,
                )
            )
        except Exception as error:
            errors.append({"run_dir": str(run_dir), "error": str(error)})
    return {"run_root": str(run_root), "reports": reports, "errors": errors}


def cmd_reconcile(args) -> int:
    report = reconcile_run(
        Path(args.run_dir),
        sacct_bin=args.sacct_bin,
        missing_grace_seconds=args.missing_grace_seconds,
        query_error_grace_seconds=args.query_error_grace_seconds,
    )
    print(json.dumps(report, sort_keys=True))
    return 0


def cmd_reconcile_all(args) -> int:
    report = reconcile_all(
        Path(args.run_root),
        args.sacct_bin,
        args.missing_grace_seconds,
        args.query_error_grace_seconds,
    )
    print(json.dumps(report, sort_keys=True))
    return 0 if not report["errors"] else 1


def cmd_watch(args) -> int:
    interval_seconds = positive_seconds(args.interval_seconds, "--interval-seconds")
    while True:
        report = reconcile_all(
            Path(args.run_root),
            args.sacct_bin,
            args.missing_grace_seconds,
            args.query_error_grace_seconds,
        )
        if report["errors"]:
            print(json.dumps(report, sort_keys=True), file=sys.stderr, flush=True)
        time.sleep(interval_seconds)


def cmd_finalize(args) -> int:
    run_dir = Path(args.run_dir)
    path = active_dir(run_dir) / f"{args.lease_id}.json"
    if not path.exists():
        return 0
    needs_reconcile = False
    with quota_lock(run_dir / "provenance" / "gpu_quota.lock"):
        if not path.exists():
            return 0
        record = read_json(path, {})
        end = float(args.end_epoch) if args.end_epoch is not None else time.time()
        if getattr(args, "cleanup_unconfirmed", False):
            record.update(
                {
                    "cleanup_unconfirmed": True,
                    "cleanup_reason": getattr(args, "reason", None) or "unconfirmed_gpu_release",
                    "command_end_epoch": end,
                    "command_exit_code": int(args.exit_code),
                    "reconcile_status": "cleanup_unconfirmed",
                }
            )
            atomic_write_json(path, record)
        elif record.get("slurm_step_id"):
            needs_reconcile = True
            record.update(
                {
                    "command_end_epoch": end,
                    "command_exit_code": int(args.exit_code),
                    "reconcile_status": "command_exited_waiting_slurm",
                }
            )
            atomic_write_json(path, record)
        else:
            finalize_active_record(run_dir, path, record, end, int(args.exit_code))
    if needs_reconcile:
        reconcile_run(run_dir)
    return 0


def instance_key(run_root: Path) -> str:
    """Return a stable per-directory key derived from the real inode.

    The reconciler used to key its single-instance unit on the configured path
    string, so the same run tree reached through two different mounts of the
    same directory produced two daemons that both reconciled it.  Device +
    inode is what "the same directory" actually means.
    """

    info = run_root.stat()
    identity = f"{info.st_dev}:{info.st_ino}".encode()
    return hashlib.sha256(identity).hexdigest()[:16]


def cmd_unit_key(args) -> int:
    run_root = Path(args.run_root)
    if not run_root.is_dir():
        raise SystemExit(f"run root does not exist: {run_root}")
    print(instance_key(run_root))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    summary = sub.add_parser("summary")
    summary.add_argument("--run-dir", required=True)
    summary.add_argument("--json", action="store_true")
    summary.add_argument("--orphan-hints", action="store_true")
    summary.set_defaults(func=cmd_summary)

    check = sub.add_parser("check")
    check.add_argument("--run-dir", required=True)
    check.add_argument("--op", required=True)
    check.add_argument("--gpus", required=True)
    check.set_defaults(func=cmd_check)

    reserve = sub.add_parser("reserve")
    reserve.add_argument("--run-dir", required=True)
    reserve.add_argument("--op", required=True)
    reserve.add_argument("--gpus", required=True)
    reserve.add_argument("--pid")
    reserve.add_argument("--owner-pid")
    reserve.add_argument("--owner-start-ticks")
    reserve.add_argument("--owner-host")
    reserve.add_argument("--require-slurm-identity", action="store_true")
    reserve.set_defaults(func=cmd_reserve)

    bind = sub.add_parser("bind-step")
    bind.add_argument("--run-dir", required=True)
    bind.add_argument("--lease-id", required=True)
    bind.add_argument("--pgid", required=True, type=int)
    bind.add_argument("--pgid-start-ticks", required=True, type=int)
    bind.add_argument("--slurm-step-id")
    bind.set_defaults(func=cmd_bind_step)

    finalize = sub.add_parser("finalize")
    finalize.add_argument("--run-dir", required=True)
    finalize.add_argument("--lease-id", required=True)
    finalize.add_argument("--exit-code", required=True)
    finalize.add_argument("--end-epoch")
    finalize.add_argument("--cleanup-unconfirmed", action="store_true")
    finalize.add_argument("--reason")
    finalize.set_defaults(func=cmd_finalize)

    def add_reconcile_arguments(command):
        command.add_argument("--sacct-bin", default=os.environ.get("POSTTRAIN_SACCT_BIN", "sacct"))
        command.add_argument(
            "--missing-grace-seconds",
            type=float,
            default=float(os.environ.get("GPU_QUOTA_MISSING_GRACE_SECONDS", "60")),
        )
        command.add_argument(
            "--query-error-grace-seconds",
            type=float,
            default=float(os.environ.get("GPU_QUOTA_QUERY_ERROR_GRACE_SECONDS", "600")),
        )

    reconcile = sub.add_parser("reconcile")
    reconcile.add_argument("--run-dir", required=True)
    add_reconcile_arguments(reconcile)
    reconcile.set_defaults(func=cmd_reconcile)

    reconcile_all_parser = sub.add_parser("reconcile-all")
    reconcile_all_parser.add_argument("--run-root", required=True)
    add_reconcile_arguments(reconcile_all_parser)
    reconcile_all_parser.set_defaults(func=cmd_reconcile_all)

    unit_key = sub.add_parser("unit-key")
    unit_key.add_argument("--run-root", required=True)
    unit_key.set_defaults(func=cmd_unit_key)

    watch = sub.add_parser("watch")
    watch.add_argument("--run-root", required=True)
    watch.add_argument("--interval-seconds", type=float, default=60.0)
    add_reconcile_arguments(watch)
    watch.set_defaults(func=cmd_watch)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
