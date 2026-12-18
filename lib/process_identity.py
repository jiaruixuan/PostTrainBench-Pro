"""Linux process identities, including start time to distinguish PID reuse."""
from __future__ import annotations

import os
from pathlib import Path
import socket
import re

# Only scheduler steps issued by this framework, never an entire allocation,
# the batch shell or the scheduler's extern step.
SLURM_STEP_ID_RE = re.compile(r"^[0-9]+\.[0-9]+$")


def identity(pid: int) -> dict | None:
    try:
        data = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": int(pid), "state": data[0], "ppid": int(data[1]),
                "pgid": int(data[2]), "sid": int(data[3]), "start_ticks": int(data[19])}
    except (OSError, ValueError, IndexError):
        return None


def same_process(pid, ticks) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1 or ticks is None:
        return False
    observed = identity(pid)
    return bool(observed and observed["state"] not in {"Z", "X"}
                and observed["start_ticks"] == ticks)


def verified_group(record: dict) -> bool:
    if record.get("owner_host") != socket.gethostname() or record.get("pgid_created_by_run") is not True:
        return False
    pgid = record.get("pgid")
    if not isinstance(pgid, int) or pgid <= 1:
        return False
    observed = identity(pgid)
    return bool(observed and observed["state"] not in {"Z", "X"}
                and observed["start_ticks"] == record.get("pgid_start_ticks")
                and observed["pgid"] == pgid and observed["sid"] == pgid)


def group_snapshot(pgid: int) -> tuple[dict | None, bool]:
    """Observe leader identity and non-zombie members in the same /proc scan."""
    leader = None
    alive = False
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            observed = identity(int(entry.name))
            if observed and observed["pid"] == pgid:
                leader = observed
            if observed and observed["pgid"] == pgid and observed["state"] not in {"Z", "X"}:
                alive = True
    return leader, alive


def group_alive(pgid: int) -> bool:
    return group_snapshot(pgid)[1]
