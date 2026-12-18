#!/usr/bin/env python3
import argparse
import os
import sys
import time
from pathlib import Path

# Every wait needs a bound so a stalled or orphaned caller cannot keep a GPU
# lease alive indefinitely.
DEFAULT_MAX_WAIT_SECONDS = 900.0
EXIT_BROKER_GONE = 1
EXIT_NOT_QUIESCENT = 2


class WaitTimedOut(RuntimeError):
    """The RPC tree never became quiescent inside the allowed wait."""

    def __init__(self, message: str, pending: list[str]) -> None:
        super().__init__(message)
        self.pending = pending


def process_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        stat_fields = stat_text.rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        return True
    if stat_fields and stat_fields[0] == "Z":
        return False
    return True


def directory_has_entries(path: Path) -> bool:
    try:
        next(path.iterdir())
    except StopIteration:
        return False
    return True


def wait_quiescent(
    rpc_root: Path,
    broker_pid: int,
    idle_seconds: float,
    poll_seconds: float,
    max_wait_seconds: float = DEFAULT_MAX_WAIT_SECONDS,
) -> None:
    requests = rpc_root / "requests"
    processing = rpc_root / "processing"
    for path in (requests, processing):
        if not path.is_dir():
            raise RuntimeError(f"RPC lifecycle directory is missing: {path}")

    deadline = time.monotonic() + max_wait_seconds
    idle_since = None
    while True:
        if time.monotonic() >= deadline:
            pending = sorted(
                f"{path.name}/{entry.name}"
                for path in (requests, processing)
                for entry in path.iterdir()
            )
            raise WaitTimedOut(
                f"RPC tree was not quiescent after {max_wait_seconds:g}s; "
                f"{len(pending)} request(s) still pending"
                + (": " + ", ".join(pending[:10]) if pending else ""),
                pending,
            )
        if not process_is_alive(broker_pid):
            raise RuntimeError(
                "broker exited before RPC tree became quiescent: "
                f"pid {broker_pid}"
            )

        busy = directory_has_entries(requests) or directory_has_entries(processing)
        now = time.monotonic()
        if busy:
            idle_since = None
        elif idle_since is None:
            idle_since = now
        elif now - idle_since >= idle_seconds:
            print("RPC tree is quiescent")
            return
        time.sleep(poll_seconds)


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    wait_parser = subparsers.add_parser("wait-quiescent")
    wait_parser.add_argument("--rpc-root", type=Path, required=True)
    wait_parser.add_argument("--broker-pid", type=int, required=True)
    wait_parser.add_argument("--idle-seconds", type=positive_float, default=1.0)
    wait_parser.add_argument("--poll-seconds", type=positive_float, default=0.1)
    wait_parser.add_argument(
        "--max-wait-seconds",
        type=positive_float,
        default=DEFAULT_MAX_WAIT_SECONDS,
        help="stop waiting and report the pending requests after this bound",
    )
    args = parser.parse_args()

    try:
        wait_quiescent(
            args.rpc_root,
            args.broker_pid,
            args.idle_seconds,
            args.poll_seconds,
            args.max_wait_seconds,
        )
    except WaitTimedOut as exc:
        print(f"rpc lifecycle: {exc}", file=sys.stderr)
        return EXIT_NOT_QUIESCENT
    except (OSError, RuntimeError) as exc:
        print(f"rpc lifecycle: {exc}", file=sys.stderr)
        return EXIT_BROKER_GONE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
