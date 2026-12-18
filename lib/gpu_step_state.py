#!/usr/bin/env python3
"""Durable handle for a GPU step.

A GPU step is a long child of ``posttrainctl`` (a Slurm allocation or a bare
metal container).  The agent's tool call is a thin client in front of it, and
clients cut calls: the Grok CLI kills a background task at 36000s, Claude Code
is capped by ``BASH_MAX_TIMEOUT_MS``.  When that happens the step keeps running
-- it is owned by the host, not by the call -- but the agent loses every trace
of it and cannot tell "still training" from "died".

This file is the trace.  It is a *state* record, not evidence: written when the
step takes the per-run GPU lock, rewritten when the step ends.  ``active`` is
what ``status`` and ``attach`` read.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import sys
import time
from pathlib import Path

from process_identity import identity, same_process

SCHEMA_VERSION = 1
STATE_DIR = "provenance/gpu_steps"


def state_dir(run_dir: Path) -> Path:
    return run_dir / STATE_DIR


def record_path(run_dir: Path, step_id: str) -> Path:
    if not step_id or any(
        character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
        for character in step_id
    ):
        raise SystemExit(f"invalid step id: {step_id!r}")
    return state_dir(run_dir) / f"{step_id}.json"


def write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def read_record(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def running_records(run_dir: Path) -> list[dict]:
    records = []
    for path in state_dir(run_dir).glob("*.json"):
        record = read_record(path)
        if record and record.get("state") == "running":
            records.append(record)
    records.sort(key=lambda item: float(item.get("started_epoch") or 0.0))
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


def elapsed(record: dict, now: float) -> float:
    try:
        start = float(record.get("started_epoch") or now)
    except (TypeError, ValueError):
        start = now
    return max(0.0, now - start)


def emit_shell(record: dict) -> None:
    pairs = {
        "GPU_ACTIVE_STEP_ID": record.get("step_id") or "",
        "GPU_ACTIVE_STEP_OP": record.get("op") or "",
        "GPU_ACTIVE_STEP_STATE": record.get("state") or "",
        "GPU_ACTIVE_STEP_LOG": record.get("log") or "",
        "GPU_ACTIVE_STEP_EXIT": record.get("exit_code"),
        "GPU_ACTIVE_STEP_PID": record.get("pid") or "",
        "GPU_ACTIVE_STEP_FINGERPRINT": record.get("request_fingerprint") or "",
        "GPU_ACTIVE_STEP_PID_ALIVE": "1" if same_process(record.get("pid"), record.get("pid_start_ticks")) else "0",
    }
    for name, value in pairs.items():
        if value is None:
            value = ""
        print(f"{name}={shlex.quote(str(value))}")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start")
    start.add_argument("--run-dir", type=Path, required=True)
    start.add_argument("--step-id", required=True)
    start.add_argument("--op", required=True)
    start.add_argument("--gpus", required=True)
    start.add_argument("--pid", required=True)
    start.add_argument("--log", default="")
    start.add_argument("--train-id", default="")
    start.add_argument("--fingerprint", default="")

    finish = sub.add_parser("finish")
    finish.add_argument("--run-dir", type=Path, required=True)
    finish.add_argument("--step-id", required=True)
    finish.add_argument("--exit-code", required=True)

    active = sub.add_parser("active")
    active.add_argument("--run-dir", type=Path, required=True)
    active.add_argument("--format", choices=("json", "shell"), default="json")

    show = sub.add_parser("show")
    show.add_argument("--run-dir", type=Path, required=True)
    show.add_argument("--step-id", required=True)
    show.add_argument("--format", choices=("json", "shell"), default="json")

    stale = sub.add_parser("stale")
    stale.add_argument("--run-dir", type=Path, required=True)
    stale.add_argument("--step-id", required=True)

    args = parser.parse_args()

    if args.command == "start":
        now = time.time()
        path = record_path(args.run_dir, args.step_id)
        existing = read_record(path)
        if existing and existing.get("state") == "running":
            print(
                f"step {args.step_id} is already recorded as running",
                file=sys.stderr,
            )
            return 1
        record = {
            "schema_version": SCHEMA_VERSION,
            "step_id": args.step_id,
            "run_id": args.run_dir.resolve().name,
            "op": args.op,
            "gpus": int(args.gpus),
            "pid": int(args.pid),
            "pid_start_ticks": (identity(int(args.pid)) or {}).get("start_ticks"),
            "request_fingerprint": args.fingerprint,
            "node": socket.gethostname(),
            "state": "running",
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
            "started_epoch": now,
        }
        if args.log:
            record["log"] = args.log
        if args.train_id:
            record["train_id"] = args.train_id
        write_record(path, record)
        return 0

    if args.command == "finish":
        path = record_path(args.run_dir, args.step_id)
        record = read_record(path)
        if record is None:
            return 0
        if record.get("state") in {"finished", "failed"}:
            return 0
        now = time.time()
        exit_code = int(args.exit_code)
        record["state"] = "finished" if exit_code == 0 else "failed"
        record["exit_code"] = exit_code
        record["finished_at"] = time.strftime(
            "%Y-%m-%dT%H:%M:%S%z", time.localtime(now)
        )
        record["finished_epoch"] = now
        record["elapsed_seconds"] = round(elapsed(record, now), 1)
        write_record(path, record)
        return 0

    if args.command == "active":
        records = running_records(args.run_dir)
        if not records:
            return 0
        record = records[-1]
        if args.format == "shell":
            emit_shell(record)
        else:
            print(json.dumps(record, sort_keys=True))
        return 0

    if args.command == "show":
        record = read_record(record_path(args.run_dir, args.step_id))
        if record is None:
            return 1
        if args.format == "shell":
            emit_shell(record)
        else:
            print(json.dumps(record, sort_keys=True))
        return 0

    if args.command == "stale":
        path = record_path(args.run_dir, args.step_id)
        record = read_record(path)
        if record is None:
            return 0
        if record.get("state") == "running":
            record["state"] = "stale"
            record["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            record["finished_epoch"] = time.time()
            write_record(path, record)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
