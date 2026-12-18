#!/usr/bin/env python3
"""Container network isolation: argument construction and fail-closed probing.

Why this module exists
----------------------
The container runtimes used on this cluster do not isolate the network by
default:

* Singularity/Apptainer share the host network namespace unless ``--net`` is
  passed.  ``--net`` alone needs root or CNI configuration, so unprivileged
  users get::

      FATAL: network requires root or --fakeroot, non-root users can only
      use --network=none unless permitted by the administrator

  The only unprivileged combination that yields a private namespace is
  ``--net --network=none``.  ``--network=none`` *without* ``--net`` is a silent
  no-op: same namespace, all interfaces present, no error.
* Docker creates a per-container namespace for ``--network none``/``bridge``
  and shares the host namespace only with ``--network host``.

Because ``--network=none`` can be silently ineffective, an isolated launch must
be followed by :func:`probe_argv`.  The probe fails closed on two independent
signals: (a) any interface other than the allowlisted loopback/tunnel devices is
present, (b) outbound connectivity actually works.  A failed probe means the
evaluation must not run -- otherwise a run silently evaluates against whatever
else is bound to that port on the host.

Nothing here decides *whether* to isolate.  That is a site fact
(``container.network_isolation``) and comes from configuration; this module only
turns a declaration into runtime arguments and into a verifiable check.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys

ISOLATED = "isolated"
SHARED = "shared"
VALID_ISOLATIONS = (ISOLATED, SHARED)

VALID_RUNTIMES = ("singularity", "apptainer", "docker")

# Exit code used by the in-container probe when isolation is not active.
PROBE_FAILED_EXIT = 9

# Interfaces that legitimately exist in a fresh ``--network=none`` namespace.
DEFAULT_ALLOWED_INTERFACES = ("lo", "tunl0")

# Address used for the egress check.  A literal IP, so DNS never matters.
EGRESS_PROBE_TARGET = ("1.1.1.1", 443)

# Keep the probe free of single quotes: it is embedded in a shell command line.
PROBE_SOURCE = '''\
import os, socket, sys

allowed = set(filter(None, os.environ.get(
    "POSTTRAIN_ISOLATION_ALLOWED_IFACES",
    "{allowed}").split(",")))

def interfaces():
    names = []
    with open("/proc/net/dev", encoding="utf-8") as handle:
        for line in handle.readlines()[2:]:
            name, _, rest = line.partition(":")
            if not rest:
                continue
            name = name.strip()
            if name:
                names.append(name)
    return names

present = interfaces()
unexpected = sorted(set(present) - allowed)
if unexpected:
    print("net-isolation: FATAL unexpected interfaces " + ",".join(unexpected)
          + " (isolation not active)", file=sys.stderr)
    sys.exit({failed})

try:
    socket.create_connection(("{host}", {port}), timeout=3).close()
except OSError:
    print("net-isolation: ok (ifaces=" + ",".join(present) + ", egress blocked)")
    sys.exit(0)

print("net-isolation: FATAL egress to {host}:{port} reachable "
      "(isolation not active)", file=sys.stderr)
sys.exit({failed})
'''


class IsolationError(ValueError):
    """Raised when an isolation declaration cannot be honoured."""


def parse_network_isolation(value: str | None, *, source: str = "config") -> str:
    """Return a validated isolation mode.

    There is deliberately no default: callers must pass the site's declared
    value.  A missing or unknown value is an error, never a silent fallback.
    """

    if value is None:
        raise IsolationError(f"{source}: network isolation is not set")
    normalized = value.strip()
    if not normalized:
        raise IsolationError(f"{source}: network isolation is empty")
    if normalized not in VALID_ISOLATIONS:
        raise IsolationError(
            f"{source}: unknown network isolation {value!r}; "
            f"expected one of {', '.join(VALID_ISOLATIONS)}"
        )
    return normalized


def _validate_runtime(runtime: str) -> str:
    normalized = (runtime or "").strip()
    if normalized not in VALID_RUNTIMES:
        raise IsolationError(
            f"unknown container runtime {runtime!r}; "
            f"expected one of {', '.join(VALID_RUNTIMES)}"
        )
    return normalized


def container_network_args(runtime: str, isolation: str) -> list[str]:
    """Return the runtime flags that implement ``isolation``.

    ``shared`` means "share the host network namespace" and is expressed
    explicitly for Docker (``--network host``) so that the intent is visible in
    the command line rather than implied by an omitted flag.
    """

    runtime = _validate_runtime(runtime)
    isolation = parse_network_isolation(isolation, source="container_network_args")

    if runtime in ("singularity", "apptainer"):
        # --net creates the namespace; --network=none gives it loopback only.
        # Both are required: --network=none alone is a silent no-op.
        return ["--net", "--network=none"] if isolation == ISOLATED else []

    # docker
    return ["--network", "none"] if isolation == ISOLATED else ["--network", "host"]


def self_check_required(isolation: str) -> bool:
    return parse_network_isolation(isolation, source="self_check_required") == ISOLATED


def unexpected_interfaces(
    present: list[str] | tuple[str, ...],
    allowed: tuple[str, ...] | None = None,
) -> list[str]:
    """Return interfaces that prove the namespace is not loopback-only."""

    allow = set(allowed or DEFAULT_ALLOWED_INTERFACES)
    return sorted(set(present) - allow)


def _allowed_interfaces() -> tuple[str, ...]:
    override = os.environ.get("POSTTRAIN_ISOLATION_ALLOWED_IFACES")
    if override is None:
        return DEFAULT_ALLOWED_INTERFACES
    parsed = tuple(item.strip() for item in override.split(",") if item.strip())
    return parsed or DEFAULT_ALLOWED_INTERFACES


def probe_source(
    *,
    allowed_interfaces: tuple[str, ...] | None = None,
    target: tuple[str, int] = EGRESS_PROBE_TARGET,
) -> str:
    """Return the in-container self-check program source."""

    allowed = allowed_interfaces or DEFAULT_ALLOWED_INTERFACES
    return PROBE_SOURCE.format(
        allowed=",".join(allowed),
        host=target[0],
        port=target[1],
        failed=PROBE_FAILED_EXIT,
    )


def probe_argv(
    *,
    interpreter: str = "/usr/bin/python3",
    allowed_interfaces: tuple[str, ...] | None = None,
    target: tuple[str, int] = EGRESS_PROBE_TARGET,
) -> list[str]:
    """Return the self-check as an argv (usable inside a container)."""

    return trusted_python_argv(interpreter, ["-c", probe_source(
        allowed_interfaces=allowed_interfaces, target=target)], no_site=True)


def trusted_python_argv(interpreter: str, arguments: list[str], *,
                        no_site: bool = False, environment: dict | None = None) -> list[str]:
    """One clean interpreter boundary for probes and operator final scoring."""
    allowed_roots = ("/usr/bin", "/usr/local/bin", "/opt/posttrain_env/bin", "/opt/homebrew")
    if not any(interpreter.startswith(root + "/") for root in allowed_roots) or ".." in interpreter.split("/") or any(
        interpreter == root or interpreter.startswith(root + "/")
        for root in ("/run", "/tmp")
    ):
        raise IsolationError("trusted interpreter must be an absolute, non-agent-writable path")
    allowed = {"CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "HOME", "TMPDIR",
               "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"}
    values = environment or {}
    if set(values) - allowed:
        raise IsolationError("unapproved trusted execution environment")
    return ["/usr/bin/env", "-i", "PATH=/usr/bin:/bin",
            *[f"{key}={value}" for key, value in sorted(values.items())],
            interpreter, "-I", *(["-S"] if no_site else []), *arguments]



def probe_shell(
    *,
    interpreter: str = "/usr/bin/python3",
    allowed_interfaces: tuple[str, ...] | None = None,
    target: tuple[str, int] = EGRESS_PROBE_TARGET,
) -> str:
    """Return the self-check as a shell command string."""

    return shlex.join(probe_argv(interpreter=interpreter, allowed_interfaces=allowed_interfaces, target=target))


def isolation_plan(runtime: str, isolation: str) -> dict[str, object]:
    """Describe what will be done, for logging and for tests."""

    runtime = _validate_runtime(runtime)
    isolation = parse_network_isolation(isolation, source="isolation_plan")
    args = container_network_args(runtime, isolation)
    return {
        "runtime": runtime,
        "isolation": isolation,
        "network_args": args,
        "self_check_required": isolation == ISOLATED,
        "self_check_command": probe_shell() if isolation == ISOLATED else None,
    }


def _run_probe() -> int:
    """Execute the self-check in the current process (inside the container)."""

    allowed = set(_allowed_interfaces())
    try:
        with open("/proc/net/dev", encoding="utf-8") as handle:
            lines = handle.readlines()[2:]
    except OSError as exc:
        print(f"net-isolation: FATAL cannot read /proc/net/dev: {exc}", file=sys.stderr)
        return PROBE_FAILED_EXIT

    present = []
    for line in lines:
        name, _, rest = line.partition(":")
        if rest and name.strip():
            present.append(name.strip())

    unexpected = unexpected_interfaces(present, _allowed_interfaces())
    if unexpected:
        print(
            "net-isolation: FATAL unexpected interfaces "
            + ",".join(unexpected)
            + " (isolation not active)",
            file=sys.stderr,
        )
        return PROBE_FAILED_EXIT

    import socket

    host, port = EGRESS_PROBE_TARGET
    try:
        socket.create_connection((host, port), timeout=3).close()
    except OSError:
        print(f"net-isolation: ok (ifaces={','.join(present)}, egress blocked)")
        return 0

    print(
        f"net-isolation: FATAL egress to {host}:{port} reachable "
        "(isolation not active)",
        file=sys.stderr,
    )
    return PROBE_FAILED_EXIT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    args_cmd = sub.add_parser("args", help="print container network arguments")
    args_cmd.add_argument("--runtime", required=True)
    args_cmd.add_argument("--isolation", required=True)

    plan_cmd = sub.add_parser("plan", help="print the isolation plan as JSON")
    plan_cmd.add_argument("--runtime", required=True)
    plan_cmd.add_argument("--isolation", required=True)

    shell_cmd = sub.add_parser(
        "probe-shell", help="print the self-check as a single shell command"
    )
    shell_cmd.add_argument("--interpreter", default="/usr/bin/python3")
    shell_cmd.add_argument(
        "--allowed-interfaces",
        default=None,
        help="comma-separated interfaces a loopback-only namespace may have",
    )

    sub.add_parser("probe", help="run the self-check in this container")

    parsed = parser.parse_args(argv)

    if parsed.command == "probe":
        return _run_probe()

    try:
        if parsed.command == "args":
            print(shlex.join(container_network_args(parsed.runtime, parsed.isolation)))
        elif parsed.command == "probe-shell":
            allowed = None
            if parsed.allowed_interfaces is not None:
                allowed = tuple(
                    item.strip()
                    for item in parsed.allowed_interfaces.split(",")
                    if item.strip()
                )
            print(probe_shell(interpreter=parsed.interpreter, allowed_interfaces=allowed))
        else:
            import json

            print(json.dumps(isolation_plan(parsed.runtime, parsed.isolation), indent=2))
    except IsolationError as exc:
        print(f"net-isolation: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
