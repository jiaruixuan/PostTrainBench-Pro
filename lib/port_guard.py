#!/usr/bin/env python3
"""Refuse to start a service on a port that some other process is bound to.

Why this module exists
----------------------
vLLM sets ``SO_REUSEADDR`` and ``SO_REUSEPORT`` unconditionally before
``bind()`` (``vllm/entrypoints/openai/api_server.py``, ``create_server_socket``),
with no switch to turn it off.  Consequences observed in this project:

* two servers binding the same port both "succeed", and the kernel splits
  incoming connections between them;
* a run whose own server failed to start can silently connect to an unrelated
  server already listening on that port and report a false success.

Since the sharing cannot be disabled from our side, the only safe behaviour is
to refuse to start when the port is occupied.  This is not a fallback and it is
not a repair: it does not pick another port, it does not kill the other
process.  It converts a silent wrong result into a loud error.

Ownership is decided by evidence, not intent:

* a listener the caller explicitly allows (``--allow-pid``) is ours;
* a listener whose owning pid cannot be read counts as foreign (fail closed);
* everything else is foreign.

The implementation reads ``/proc`` directly, because the evaluation containers
do not guarantee ``ss``, ``lsof`` or ``fuser``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass

LISTEN_STATE = "0A"
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_CONFLICT = 3


@dataclass(frozen=True)
class Listener:
    pid: int | None
    comm: str | None
    inode: int

    def as_dict(self) -> dict[str, object]:
        return {"pid": self.pid, "comm": self.comm, "inode": self.inode}


@dataclass(frozen=True)
class CheckResult:
    port: int
    free: bool
    listeners: tuple[Listener, ...]
    reason: str


def _listen_inodes_from_text(text: str, port: int) -> set[int]:
    """Extract socket inodes in LISTEN state bound to ``port``."""

    inodes: set[int] = set()
    for line in text.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 10:
            continue
        local, state, inode = fields[1], fields[3], fields[9]
        if state != LISTEN_STATE:
            continue
        _, _, port_hex = local.partition(":")
        try:
            bound_port = int(port_hex, 16)
        except ValueError:
            continue
        if bound_port != port:
            continue
        try:
            inodes.add(int(inode))
        except ValueError:
            continue
    return inodes


def listen_inodes(port: int, proc_root: str = "/proc") -> set[int]:
    inodes: set[int] = set()
    for name in ("net/tcp", "net/tcp6"):
        path = f"{proc_root.rstrip('/')}/{name}"
        try:
            with open(path, encoding="utf-8") as handle:
                inodes |= _listen_inodes_from_text(handle.read(), port)
        except OSError:
            continue
    return inodes


def _numeric_entries(proc_root: str) -> list[str]:
    try:
        names = os.listdir(proc_root)
    except OSError:
        return []
    return sorted((name for name in names if name.isdigit()), key=int)


def _owner_of_inode(inode: int, proc_root: str) -> tuple[int | None, str | None]:
    """Return ``(pid, comm)`` for the process holding ``inode``.

    ``(None, None)`` means the owner could not be determined, which callers must
    treat as foreign.  Only the first match is reported; a socket inode has one
    owning process for our purposes.
    """

    target = f"socket:[{inode}]"
    for pid_text in _numeric_entries(proc_root):
        fd_dir = f"{proc_root.rstrip('/')}/{pid_text}/fd"
        try:
            entries = os.listdir(fd_dir)
        except OSError:
            continue
        for entry in entries:
            try:
                if os.readlink(f"{fd_dir}/{entry}") != target:
                    continue
            except OSError:
                continue
            comm = None
            try:
                with open(f"{proc_root.rstrip('/')}/{pid_text}/comm", encoding="utf-8") as handle:
                    comm = handle.read().strip() or None
            except OSError:
                comm = None
            return int(pid_text), comm
    return None, None


def check_port(
    port: int,
    *,
    allow_pids: tuple[int, ...] = (),
    proc_root: str = "/proc",
) -> CheckResult:
    if port <= 0 or port > 65535:
        raise ValueError(f"invalid port {port}")

    inodes = listen_inodes(port, proc_root=proc_root)
    if not inodes:
        return CheckResult(port=port, free=True, listeners=(), reason="free")

    allowed = set(allow_pids)
    listeners: list[Listener] = []
    for inode in sorted(inodes):
        pid, comm = _owner_of_inode(inode, proc_root=proc_root)
        listeners.append(Listener(pid=pid, comm=comm, inode=inode))

    foreign = [item for item in listeners if item.pid is None or item.pid not in allowed]
    if not foreign:
        return CheckResult(
            port=port, free=True, listeners=tuple(listeners), reason="owned-by-this-run"
        )

    unattributed = [item for item in foreign if item.pid is None]
    if unattributed:
        return CheckResult(
            port=port,
            free=False,
            listeners=tuple(listeners),
            reason="owner-unknown",
        )
    return CheckResult(port=port, free=False, listeners=tuple(listeners), reason="foreign-owner")


def describe(result: CheckResult) -> str:
    if result.free:
        if result.reason == "owned-by-this-run":
            return f"port-guard: ok port {result.port} is bound only by this run"
        return f"port-guard: ok port {result.port} is free"

    if result.reason == "owner-unknown":
        return (
            f"port-guard: FATAL port {result.port} is already bound and the owner "
            "cannot be determined; refusing to start"
        )

    details = ", ".join(
        f"pid {item.pid}" + (f" ({item.comm})" if item.comm else "") for item in result.listeners
    )
    return (
        f"port-guard: FATAL port {result.port} is already bound by {details}, "
        "which this run did not start; refusing to start"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--allow-pid",
        type=int,
        action="append",
        default=[],
        help="pid allowed to own the port (repeatable); everything else is foreign",
    )
    parser.add_argument("--proc-root", default="/proc", help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true")
    parsed = parser.parse_args(argv)

    try:
        result = check_port(
            parsed.port, allow_pids=tuple(parsed.allow_pid), proc_root=parsed.proc_root
        )
    except ValueError as exc:
        print(f"port-guard: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if parsed.json:
        print(
            json.dumps(
                {
                    "port": result.port,
                    "free": result.free,
                    "reason": result.reason,
                    "listeners": [item.as_dict() for item in result.listeners],
                },
                indent=2,
            )
        )
    else:
        print(describe(result), file=sys.stderr if not result.free else sys.stdout)

    return EXIT_OK if result.free else EXIT_CONFLICT


if __name__ == "__main__":
    raise SystemExit(main())
