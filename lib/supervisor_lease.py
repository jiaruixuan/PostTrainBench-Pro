#!/usr/bin/env python3
import argparse
import datetime
import json
import os
import re
import secrets
import socket
import stat
import sys
from pathlib import Path

from agent_harnesses import HARNESSES


OWNER_FIELDS = {
    "schema_version",
    "lease_token",
    "generation",
    "run_id",
    "harness",
    "launch_token",
    "identity_sha256",
    "tmux_name",
    "hostname",
    "boot_id",
    "supervisor",
    "child",
    "created_at",
    "updated_at",
}


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_boot_id() -> str:
    path = Path("/proc/sys/kernel/random/boot_id")
    value = path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        value,
    ):
        raise RuntimeError("invalid local boot id")
    return value


def require_regular(path: Path, label: str) -> os.stat_result:
    metadata = os.lstat(path)
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"{label} is not a regular non-symlink file: {path}")
    return metadata


def require_directory(path: Path, label: str) -> os.stat_result:
    metadata = os.lstat(path)
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(f"{label} is not a directory: {path}")
    return metadata


def atomic_write(path: Path, record: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_owner(lease_dir: Path) -> dict:
    require_directory(lease_dir, "supervisor lease")
    owner_path = lease_dir / "owner.json"
    require_regular(owner_path, "owner record")
    with owner_path.open(encoding="utf-8") as handle:
        owner = json.load(handle)
    if not isinstance(owner, dict) or set(owner) != OWNER_FIELDS:
        raise RuntimeError("owner record has an invalid field set")
    return owner


def validate_lease_identity(args: argparse.Namespace, owner: dict) -> None:
    if (
        owner.get("lease_token") != args.lease_token
        or owner.get("generation") != args.generation
    ):
        raise RuntimeError("lease identity mismatch")


def read_process_identity(pid: int) -> dict:
    if pid <= 0:
        raise RuntimeError("process pid must be positive")
    stat_path = Path(f"/proc/{pid}/stat")
    require_regular(stat_path, "process stat")
    raw = stat_path.read_text(encoding="utf-8")
    closing = raw.rfind(") ")
    if closing < 0:
        raise RuntimeError(f"cannot parse process stat for pid {pid}")
    fields = raw[closing + 2 :].split()
    if len(fields) <= 19:
        raise RuntimeError(f"process stat is incomplete for pid {pid}")
    return {
        "pid": pid,
        "pgid": int(fields[2]),
        "start_time_ticks": int(fields[19]),
        "boot_id": read_boot_id(),
    }


def process_identity_is_live(identity: dict) -> bool:
    if identity.get("boot_id") != read_boot_id():
        return False
    try:
        current = read_process_identity(int(identity["pid"]))
    except (OSError, ValueError, RuntimeError):
        return False
    return (
        current["start_time_ticks"] == identity.get("start_time_ticks")
        and current["pgid"] == identity.get("pgid")
    )


def write_owner(lease_dir: Path, owner: dict) -> None:
    owner["updated_at"] = now_utc()
    atomic_write(lease_dir / "owner.json", owner)


def next_generation(lease_dir: Path) -> int:
    counter = lease_dir.with_name(f"{lease_dir.name}.generation")
    generation = 1
    if counter.exists() or counter.is_symlink():
        require_regular(counter, "lease generation counter")
        raw = counter.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[0-9]+", raw) or int(raw) <= 0:
            raise RuntimeError("lease generation counter is invalid")
        generation = int(raw) + 1
    temporary = counter.with_name(
        f".{counter.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    )
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(f"{generation}\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, counter)
    return generation


def describe_existing(lease_dir: Path) -> str:
    require_directory(lease_dir, "supervisor lease")
    owner_path = lease_dir / "owner.json"
    if owner_path.exists() or owner_path.is_symlink():
        owner = load_owner(lease_dir)
        return (
            "supervisor lease already owned: "
            f"host={owner.get('hostname')} harness={owner.get('harness')} "
            f"generation={owner.get('generation')}"
        )
    return "supervisor lease already owned: owner record is pending"


def acquire(args: argparse.Namespace) -> dict:
    lease_dir = args.lease_dir
    try:
        lease_dir.mkdir(mode=0o700)
    except FileExistsError:
        raise RuntimeError(describe_existing(lease_dir))
    try:
        generation = next_generation(lease_dir)
        timestamp = now_utc()
        owner = {
            "schema_version": 1,
            "lease_token": secrets.token_hex(16),
            "generation": generation,
            "run_id": args.run_id,
            "harness": args.harness,
            "launch_token": args.launch_token,
            "identity_sha256": args.identity_sha256,
            "tmux_name": args.tmux_name,
            "hostname": socket.gethostname().split(".", 1)[0],
            "boot_id": read_boot_id(),
            "supervisor": None,
            "child": None,
            "created_at": timestamp,
            "updated_at": timestamp,
        }
        atomic_write(lease_dir / "owner.json", owner)
        return owner
    except BaseException:
        owner_path = lease_dir / "owner.json"
        if owner_path.exists() and not owner_path.is_symlink():
            owner_path.unlink()
        try:
            lease_dir.rmdir()
        except OSError:
            pass
        raise


def release(args: argparse.Namespace) -> None:
    owner = load_owner(args.lease_dir)
    validate_lease_identity(args, owner)
    if owner.get("child") is not None:
        if process_identity_is_live(owner["child"]):
            raise RuntimeError("bound child is still live")
        raise RuntimeError("bound child must be cleared before lease release")
    owner_path = args.lease_dir / "owner.json"
    owner_path.unlink()
    args.lease_dir.rmdir()


def validate(args: argparse.Namespace) -> dict:
    owner = load_owner(args.lease_dir)
    validate_lease_identity(args, owner)
    return owner


def bind_supervisor(args: argparse.Namespace) -> dict:
    owner = validate(args)
    if owner.get("hostname") != socket.gethostname().split(".", 1)[0]:
        raise RuntimeError("cannot bind supervisor from a different control host")
    owner["supervisor"] = read_process_identity(args.pid)
    write_owner(args.lease_dir, owner)
    return owner


def bind_child(args: argparse.Namespace) -> dict:
    owner = validate(args)
    identity = read_process_identity(args.pid)
    if identity["pgid"] != args.pgid:
        raise RuntimeError("child process group does not match live process identity")
    owner["child"] = identity
    write_owner(args.lease_dir, owner)
    return owner


def clear_child(args: argparse.Namespace) -> dict:
    owner = validate(args)
    child = owner.get("child")
    if child is not None and process_identity_is_live(child):
        raise RuntimeError("bound child is still live")
    owner["child"] = None
    write_owner(args.lease_dir, owner)
    return owner


def process_command_line(pid: int) -> list[str]:
    path = Path(f"/proc/{pid}/cmdline")
    require_regular(path, "process command line")
    return [
        item.decode("utf-8", errors="strict")
        for item in path.read_bytes().split(b"\0")
        if item
    ]


def adopt_legacy(args: argparse.Namespace) -> dict:
    command = process_command_line(args.supervisor_pid)
    joined = "\0".join(command)
    expected_script = HARNESSES[args.harness]["supervisor"]
    if args.run_id not in command or expected_script not in joined:
        raise RuntimeError(
            "legacy supervisor command line does not match run and harness"
        )
    owner = acquire(args)
    try:
        owner["supervisor"] = read_process_identity(args.supervisor_pid)
        write_owner(args.lease_dir, owner)
        return owner
    except BaseException:
        cleanup = argparse.Namespace(
            lease_dir=args.lease_dir,
            lease_token=owner["lease_token"],
            generation=owner["generation"],
        )
        release(cleanup)
        raise


def hex_value(length: int):
    def parse(value: str) -> str:
        if not re.fullmatch(rf"[0-9a-f]{{{length}}}", value):
            raise argparse.ArgumentTypeError(
                f"must be {length} lowercase hexadecimal characters"
            )
        return value

    return parse


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    acquire_parser = subparsers.add_parser("acquire")
    acquire_parser.add_argument("--lease-dir", type=Path, required=True)
    acquire_parser.add_argument("--run-id", required=True)
    acquire_parser.add_argument(
        "--harness",
        choices=tuple(HARNESSES),
        required=True,
    )
    acquire_parser.add_argument("--launch-token", type=hex_value(32), required=True)
    acquire_parser.add_argument(
        "--identity-sha256", type=hex_value(64), required=True
    )
    acquire_parser.add_argument("--tmux-name", required=True)

    release_parser = subparsers.add_parser("release")
    identity_parsers = [release_parser]
    for name in ("validate", "bind-supervisor", "bind-child", "clear-child"):
        identity_parsers.append(subparsers.add_parser(name))
    for identity_parser in identity_parsers:
        identity_parser.add_argument("--lease-dir", type=Path, required=True)
        identity_parser.add_argument(
            "--lease-token", type=hex_value(32), required=True
        )
        identity_parser.add_argument("--generation", type=int, required=True)
    subparsers.choices["bind-supervisor"].add_argument("--pid", type=int, required=True)
    subparsers.choices["bind-child"].add_argument("--pid", type=int, required=True)
    subparsers.choices["bind-child"].add_argument("--pgid", type=int, required=True)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--lease-dir", type=Path, required=True)

    adopt_parser = subparsers.add_parser("adopt-legacy")
    for action in acquire_parser._actions:
        if not action.option_strings or action.dest in {"help"}:
            continue
        kwargs = {"required": action.required}
        if action.type is not None:
            kwargs["type"] = action.type
        if action.choices is not None:
            kwargs["choices"] = action.choices
        adopt_parser.add_argument(*action.option_strings, **kwargs)
    adopt_parser.add_argument("--supervisor-pid", type=int, required=True)
    args = parser.parse_args()

    try:
        if args.command == "acquire":
            print(json.dumps(acquire(args), sort_keys=True))
        elif args.command == "release":
            release(args)
        elif args.command == "validate":
            print(json.dumps(validate(args), sort_keys=True))
        elif args.command == "bind-supervisor":
            print(json.dumps(bind_supervisor(args), sort_keys=True))
        elif args.command == "bind-child":
            print(json.dumps(bind_child(args), sort_keys=True))
        elif args.command == "clear-child":
            print(json.dumps(clear_child(args), sort_keys=True))
        elif args.command == "inspect":
            print(json.dumps(load_owner(args.lease_dir), sort_keys=True))
        else:
            print(json.dumps(adopt_legacy(args), sort_keys=True))
        return 0
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"supervisor lease: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
