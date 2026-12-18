#!/usr/bin/env python3
"""Consume deployment facts at execution time, outside the agent workspace."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def verify_image(image: str, runtime: str, expected: str) -> None:
    if runtime == "docker":
        result = subprocess.run(["docker", "image", "inspect", image], check=True,
                                capture_output=True, text=True)
        records = json.loads(result.stdout)
        if len(records) != 1:
            raise ValueError("Docker image identity is ambiguous")
        record = records[0]
        identities = {record.get("Id"), *(str(x).rsplit("@", 1)[-1]
                                          for x in record.get("RepoDigests", []))}
        if expected not in identities:
            raise ValueError("Docker image digest does not match the site")
    else:
        digest = hashlib.sha256()
        with Path(image).open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if "sha256:" + digest.hexdigest() != expected:
            raise ValueError("container image digest does not match the site")


def mount_args(serialized: str, run_dir: str | None = None) -> list[str]:
    result = []
    for mount in json.loads(serialized):
        target = mount["target"]
        if target not in ("/assets/benchmarks", "/assets/baselines", "/checkpoints/base_models"):
            raise ValueError("site mount conflicts with the per-run filesystem")
        if not mount["read_only"]:
            raise ValueError("site asset mounts must be read-only")
        source = mount["source"]
        if not Path(source).is_absolute() or any(c in source for c in (":", "\n", "\r")):
            raise ValueError("site mount source is not a valid absolute bind path")
        if run_dir:
            resolved = Path(source).resolve()
            control = (Path(run_dir) / "host_control").resolve()
            if resolved == control or resolved in control.parents or control in resolved.parents:
                raise ValueError("site mount exposes host control files")
        if target == "/checkpoints/base_models":
            # PT_MODELS consumes this source; each run exposes only its model.
            continue
        result.extend(["--bind", f"{source}:{target}:ro"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify-image")
    verify.add_argument("--image", required=True)
    verify.add_argument("--runtime", choices=("docker", "singularity", "apptainer"), required=True)
    verify.add_argument("--digest", required=True)
    mounts = sub.add_parser("mounts")
    mounts.add_argument("--json", required=True)
    mounts.add_argument("--run-dir")
    args = parser.parse_args()
    try:
        if args.command == "verify-image":
            verify_image(args.image, args.runtime, args.digest)
        else:
            print("\n".join(mount_args(args.json, args.run_dir)))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"site runtime: {error}\n")


if __name__ == "__main__":
    main()
