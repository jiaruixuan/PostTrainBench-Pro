#!/usr/bin/env python3
import argparse
import datetime
import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

from agent_harnesses import HARNESSES


FIELDS = {
    "schema_version",
    "run_id",
    "harness",
    "pid",
    "tmux_name",
    "launch_token",
    "prompt_sha256",
    "model",
    "reasoning_effort",
    "published_at",
}


def atomic_write(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_record(path: Path) -> dict:
    metadata = os.lstat(path)
    if not stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError(f"ready record is not a regular file: {path}")
    with path.open(encoding="utf-8") as handle:
        record = json.load(handle)
    if not isinstance(record, dict) or set(record) != FIELDS:
        raise RuntimeError("ready record has an invalid field set")
    return record


def expected_record(args: argparse.Namespace) -> dict:
    return {
        "schema_version": 1,
        "run_id": args.run_id,
        "harness": args.harness,
        "tmux_name": args.tmux_name,
        "launch_token": args.launch_token,
        "prompt_sha256": args.prompt_sha256,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
    }


def validate_identity(args: argparse.Namespace, record: dict) -> None:
    mismatches = [
        key for key, expected in expected_record(args).items()
        if record.get(key) != expected
    ]
    if mismatches:
        raise RuntimeError(
            "ready record mismatch: " + ", ".join(sorted(mismatches))
        )
    pid = record.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise RuntimeError("ready record has an invalid pid")
    published_at = record.get("published_at")
    if not isinstance(published_at, str) or not published_at:
        raise RuntimeError("ready record has an invalid published_at")


def process_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def tmux_session_is_alive(name: str) -> bool:
    try:
        result = subprocess.run(
            ["tmux", "-L", name, "has-session", "-t", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        raise RuntimeError(f"cannot inspect tmux session: {exc}") from exc
    return result.returncode == 0


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def add_identity_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--harness",
        choices=tuple(HARNESSES),
        required=True,
    )
    parser.add_argument("--tmux-name", required=True)
    parser.add_argument("--launch-token", required=True)
    parser.add_argument("--prompt-sha256", required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--reasoning-effort", default="")


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    publish_parser = subparsers.add_parser("publish")
    add_identity_arguments(publish_parser)
    publish_parser.add_argument("--pid", type=int, required=True)
    wait_parser = subparsers.add_parser("wait")
    add_identity_arguments(wait_parser)
    wait_parser.add_argument("--timeout-seconds", type=positive_float, default=10.0)
    wait_parser.add_argument("--poll-seconds", type=positive_float, default=0.1)
    remove_parser = subparsers.add_parser("remove")
    remove_parser.add_argument("--path", type=Path, required=True)
    remove_parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()

    try:
        if args.command == "publish":
            if args.pid <= 0:
                raise RuntimeError("pid must be positive")
            if not re.fullmatch(r"[0-9a-f]{32}", args.launch_token):
                raise RuntimeError("launch token must be 32 lowercase hexadecimal characters")
            if not re.fullmatch(r"[0-9a-f]{64}", args.prompt_sha256):
                raise RuntimeError("prompt sha256 must be 64 lowercase hexadecimal characters")
            record = {
                **expected_record(args),
                "pid": args.pid,
                "published_at": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
            }
            atomic_write(args.path, record)
            return 0

        if args.command == "remove":
            if not args.path.exists() and not args.path.is_symlink():
                return 0
            record = load_record(args.path)
            if record.get("pid") == args.pid:
                args.path.unlink()
            return 0

        deadline = time.monotonic() + args.timeout_seconds
        while time.monotonic() < deadline:
            if args.path.exists() or args.path.is_symlink():
                record = load_record(args.path)
                validate_identity(args, record)
                if not process_is_alive(record["pid"]):
                    raise RuntimeError(
                        f"supervisor pid is not alive: {record['pid']}"
                    )
                if tmux_session_is_alive(args.tmux_name):
                    print(record["pid"])
                    return 0
            time.sleep(args.poll_seconds)
        raise RuntimeError(
            f"timed out waiting for supervisor readiness: {args.path}"
        )
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"supervisor readiness: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
