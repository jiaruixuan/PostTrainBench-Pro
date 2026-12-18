#!/usr/bin/env python3
"""The one list of agent harnesses.

The harness names used to be repeated in five places -- the dispatcher, the
external supervisor's allow-list, its restart policy, the cancellation map, the
lease map and the readiness parser.  Adding Grok meant editing all of them and
missing one (we missed four), so a harness could exist in the dispatcher and
still be rejected by the supervisor.

This module is now the only place that knows the set.  Everything else asks it,
including the bash supervisor, which calls this file as a small CLI.

Fields
------
supervisor       the script that keeps the session alive
session_id       whether the caller may pin a session id (`--session-id`)
recovery         how a restarted session continues
restart_limit    default supervisor restarts (-1 = unlimited)
"""
from __future__ import annotations

import json
import sys

EXTERNAL_SUPERVISOR = "supervise_external_agent_run.sh"

HARNESSES = {
    "codex": {
        "supervisor": "supervise_codex_run.sh",
        "session_id": False,
        "recovery": "fresh-session-recovery",
        "restart_limit": 3,
    },
    "claude": {
        "supervisor": EXTERNAL_SUPERVISOR,
        "session_id": True,
        "recovery": "exact-session-resume",
        "restart_limit": -1,
    },
    "grok": {
        "supervisor": EXTERNAL_SUPERVISOR,
        "session_id": True,
        "recovery": "exact-session-resume",
        "restart_limit": -1,
    },
    "dsh": {
        "supervisor": EXTERNAL_SUPERVISOR,
        "session_id": False,
        "recovery": "fresh-session-recovery",
        "restart_limit": 3,
    },
    "antigravity": {
        "supervisor": EXTERNAL_SUPERVISOR,
        "session_id": False,
        "recovery": "exact-conversation-resume",
        "restart_limit": -1,
    },
}


def names() -> tuple[str, ...]:
    return tuple(HARNESSES)


def entry(name: str) -> dict:
    try:
        return HARNESSES[name]
    except KeyError:
        raise SystemExit(f"unknown agent harness: {name}") from None


def supervisor_for(name: str) -> str:
    return str(entry(name)["supervisor"])


def uses_external_supervisor(name: str) -> bool:
    return name in HARNESSES and HARNESSES[name]["supervisor"] == EXTERNAL_SUPERVISOR


def main() -> int:
    commands = {
        "names",
        "supervisor",
        "uses-external-supervisor",
        "accepts-external-run",
        "restart-limit",
        "recovery",
        "session-id",
        "dump",
    }
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print(
            "usage: agent_harnesses.py "
            "{names,supervisor,uses-external-supervisor,accepts-external-run,"
            "restart-limit,recovery,session-id,dump} [HARNESS]",
            file=sys.stderr,
        )
        return 2
    command = sys.argv[1]
    if command == "names":
        print(" ".join(names()))
        return 0
    if command == "dump":
        print(json.dumps(HARNESSES, indent=2, sort_keys=True))
        return 0
    if len(sys.argv) != 3:
        print(f"{command} requires HARNESS", file=sys.stderr)
        return 2
    name = sys.argv[2]
    if command == "accepts-external-run":
        # Exit status only: the supervisor script uses it as an allow-list.
        return 0 if uses_external_supervisor(name) else 1
    if command == "uses-external-supervisor":
        print("1" if uses_external_supervisor(name) else "0")
        return 0
    if command == "supervisor":
        print(supervisor_for(name))
        return 0
    if command == "restart-limit":
        print(entry(name)["restart_limit"])
        return 0
    if command == "recovery":
        print(entry(name)["recovery"])
        return 0
    if command == "session-id":
        print("1" if entry(name)["session_id"] else "0")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
