#!/usr/bin/env python3
"""Reserve, bind and execute one independently cancellable GPU operation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

# -I ignores the caller's module path. This directory is framework-owned.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from process_identity import group_alive, identity, same_process


GATE_STUB = """
import os, sys
try:
    allowed = os.read(int(sys.argv[1]), 1) == b'1'
    os.close(int(sys.argv[1]))
except OSError:
    allowed = False
if not allowed:
    sys.exit(125)
os.execvp(sys.argv[2], sys.argv[2:])
"""


class Interrupted(Exception):
    def __init__(self, signum):
        self.signum = signum


def spawn_gated(command, *, pass_fds=(), **popen_options):
    """Return a private blocked group and its gate; EOF always refuses exec."""
    read_fd, write_fd = os.pipe()
    child = None
    try:
        child = subprocess.Popen([sys.executable, "-I", "-S", "-c", GATE_STUB,
                                  str(read_fd), *command], start_new_session=True,
                                 pass_fds=(read_fd, *pass_fds), **popen_options)
        observed = identity(child.pid)
        if not observed or observed["pgid"] != child.pid or observed["sid"] != child.pid:
            raise ValueError("step did not acquire a private process group")
        return child, observed, write_fd
    except BaseException:
        os.close(write_fd)
        if child is not None:
            child.wait()
        raise
    finally:
        os.close(read_fd)


def run(args) -> int:
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("missing step command")
    me = identity(os.getpid())
    if me is None:
        raise ValueError("process identity unavailable: this execution backend requires Linux /proc")
    operator_area = getattr(args, "operator_area", None)
    operator_record = None
    if operator_area is not None:
        if not args.timeout_seconds or args.timeout_seconds <= 0:
            raise ValueError("operator execution requires a positive timeout")
        from host_control import check
        check(operator_area / "receipt.json")
        lease = ""
        info = {"timeout_seconds": str(args.timeout_seconds)}
        metadata_text = "outside_agent_quota=true\n"
        operator_record = {"state": "starting", "owner_pid": os.getpid(),
                           "owner_start_ticks": me["start_ticks"], "owner_host": socket.gethostname(),
                           "gpus": args.gpus, "started_epoch": time.time(),
                           "timeout_seconds": args.timeout_seconds, "pgid_created_by_run": True,
                           "scheduler_step_name": getattr(args, "scheduler_step_name", ""),
                           "scheduler_backend": getattr(args, "scheduler_backend", "")}
    else:
        quota = [sys.executable, str(args.quota_tool)]
        reserve = [*quota, "reserve", "--run-dir", str(args.run_dir), "--op", args.op,
                   "--gpus", str(args.gpus), "--pid", str(os.getpid()),
                   "--owner-pid", str(os.getpid()), "--owner-start-ticks", str(me["start_ticks"]),
                   "--owner-host", socket.gethostname()]
        if args.require_slurm_identity:
            reserve.append("--require-slurm-identity")
        result = subprocess.run(reserve, capture_output=True, text=True)
        if result.returncode:
            sys.stderr.write(result.stdout + result.stderr)
            return result.returncode
        info = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        lease = info.get("lease_id")
        if not lease:
            raise ValueError("quota reserve returned no lease id")
        metadata_text = result.stdout

    def write_operator_record():
        import fcntl
        with (operator_area / ".finish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            temporary = operator_area / f".process.{os.getpid()}.json"
            temporary.write_text(json.dumps(operator_record) + "\n")
            temporary.replace(operator_area / "process.json")

    child = None
    child_identity = None
    write_fd = None
    exit_code = 126
    completed = False
    interrupted_once = False

    def interrupted(signum, _frame):
        nonlocal interrupted_once
        if interrupted_once or completed or (child is not None and child.returncode is not None):
            return
        interrupted_once = True
        raise Interrupted(signum)

    def signal_group(signum):
        if child is not None and child_identity:
            current = identity(child.pid)
            # While members remain, the process-group ID cannot be reused.
            # A new leader with different ticks is never ours to signal.
            if current and current["start_ticks"] != child_identity["start_ticks"]:
                return
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, interrupted)
    try:
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.metadata.with_name(args.metadata.name + f".tmp.{os.getpid()}")
        temporary.write_text(metadata_text)
        temporary.replace(args.metadata)
        timeout = info.get("timeout_seconds")
        if timeout:
            command = ["timeout", "--kill-after=60s", f"{timeout}s", *command]
        child, child_identity, write_fd = spawn_gated(command)
        if operator_area is not None:
            operator_record.update(state="gated", pgid=child.pid,
                                   pgid_start_ticks=child_identity["start_ticks"])
            write_operator_record()
        else:
            bind = subprocess.run([*quota, "bind-step", "--run-dir", str(args.run_dir),
                                   "--lease-id", lease, "--pgid", str(child.pid),
                                   "--pgid-start-ticks", str(child_identity["start_ticks"])])
            if bind.returncode:
                raise ValueError("could not bind step identity to GPU lease")
        os.write(write_fd, b"1")
        os.close(write_fd)
        write_fd = None
        if operator_area is not None:
            operator_record["state"] = "running"
            write_operator_record()
        code = child.wait()
        completed = True
        exit_code = code if code >= 0 else 128 - code
    except Interrupted as interruption:
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, signal.SIG_IGN)
        exit_code = 128 + interruption.signum
        signal_group(interruption.signum)
        deadline = time.monotonic() + 10
        while child is not None and group_alive(child.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
    except (OSError, ValueError) as error:
        interrupted_once = True
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, signal.SIG_IGN)
        print(f"allocated step: {error}", file=sys.stderr)
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, signal.SIG_IGN)
        if write_fd is not None:
            os.close(write_fd)
        signal_group(signal.SIGKILL)
        if child is not None:
            child.wait()
        if operator_area is not None:
            operator_record.update(state="finished", exit_code=exit_code, ended_epoch=time.time())
            write_operator_record()
        else:
            finalized = subprocess.run([*quota, "finalize", "--run-dir", str(args.run_dir),
                                        "--lease-id", lease, "--exit-code", str(exit_code)],
                                       stdout=subprocess.DEVNULL)
            if finalized.returncode and exit_code == 0:
                exit_code = finalized.returncode
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quota-tool", type=Path)
    parser.add_argument("--operator-area", type=Path)
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument("--scheduler-step-name", default="")
    parser.add_argument("--scheduler-backend", default="")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--op", required=True)
    parser.add_argument("--gpus", type=int, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--require-slurm-identity", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    try:
        args = parser.parse_args()
        if (args.quota_tool is None) == (args.operator_area is None):
            parser.error("supply exactly one of --quota-tool or --operator-area")
        return run(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"allocated step: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
