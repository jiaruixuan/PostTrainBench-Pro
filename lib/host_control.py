#!/usr/bin/env python3
"""Host control state must never be sourced from container-writable mounts."""
import argparse
import os
from pathlib import Path
import stat


def create(run: Path, sub: str = "") -> Path:
    parts = Path(sub).parts
    if Path(sub).is_absolute() or ".." in parts:
        raise ValueError("invalid host control subdirectory")
    current = run / "host_control"
    for part in (None, *parts):
        if part is not None:
            current = current / part
        current.mkdir(mode=0o700, exist_ok=True)
        metadata = current.lstat()
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid():
            raise ValueError("host control directory must be a real directory owned by the operator")
        current.chmod(0o700)
    return current


def check(path: Path) -> None:
    if "host_control" not in path.parts:
        raise ValueError("control file is outside host_control")
    control = next(parent for parent in path.parents if parent.name == "host_control")
    for item in (path, *path.parents):
        metadata = item.lstat()
        expected_type = stat.S_ISREG if item == path else stat.S_ISDIR
        if not expected_type(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o022:
            raise ValueError(f"unsafe host control path: {item}")
        if item == control:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("create", "check"))
    parser.add_argument("path", type=Path)
    parser.add_argument("sub", nargs="?", default="")
    args = parser.parse_args()
    try:
        if args.operation == "create":
            print(create(args.path, args.sub))
        else:
            check(args.path)
    except (ValueError, OSError) as error:
        parser.exit(70, f"host control: {error}\n")
