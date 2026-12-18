#!/usr/bin/env python3
"""Deterministic, CPU-only checks for an official training launch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def workspace_file(workspace: Path, raw: str) -> Path:
    path = (workspace / raw).resolve()
    try:
        path.relative_to(workspace)
    except ValueError as exc:
        raise RuntimeError(f"training script escapes frozen workspace: {raw}") from exc
    if not path.is_file():
        raise RuntimeError(f"training script is missing: {raw}")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frozen_config_file(workspace: Path, raw: str) -> Path:
    if raw == "/frozen_code" or raw == "/run/workspace":
        relative = ""
    elif raw.startswith("/frozen_code/"):
        relative = raw.removeprefix("/frozen_code/")
    elif raw.startswith("/run/workspace/"):
        relative = raw.removeprefix("/run/workspace/")
    elif Path(raw).is_absolute():
        raise RuntimeError(
            f"LLaMA-Factory config is not visible in frozen code: {raw}"
        )
    else:
        relative = raw
    return workspace_file(workspace, relative)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def timeout_error(tokens: list[str]) -> str | None:
    index = 0
    while index < len(tokens) and tokens[index].startswith("-"):
        token = tokens[index]
        if token in {"--foreground", "--preserve-status", "--verbose"}:
            index += 1
            continue
        if token in {"-k", "--kill-after", "-s", "--signal"}:
            if index + 1 >= len(tokens):
                return f"{token} requires a value"
            index += 2
            continue
        if token.startswith("--kill-after=") or token.startswith("--signal="):
            index += 1
            continue
        return f"unsupported timeout option {token!r}"
    if index >= len(tokens):
        return "timeout duration is missing"
    if not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[smhd])?", tokens[index]):
        return f"invalid timeout duration {tokens[index]!r}"
    if index + 1 >= len(tokens):
        return "timeout command is missing"
    return None


def validate_timeout_commands(script: Path) -> list[str]:
    errors = []
    logical_text = script.read_text(encoding="utf-8").replace("\\\n", " ")
    for lineno, raw in enumerate(logical_text.splitlines(), 1):
        try:
            tokens = shlex.split(raw, comments=True, posix=True)
        except ValueError:
            continue
        for index, token in enumerate(tokens):
            if Path(token).name != "timeout":
                continue
            detail = timeout_error(tokens[index + 1 :])
            if detail:
                errors.append(f"{script.name}:{lineno}: {detail}")
    return errors


def llamafactory_configs(script: Path) -> tuple[list[str], list[str]]:
    configs = []
    errors = []
    logical_text = script.read_text(encoding="utf-8").replace("\\\n", " ")
    for lineno, raw in enumerate(logical_text.splitlines(), 1):
        try:
            tokens = shlex.split(raw, comments=True, posix=True)
        except ValueError:
            continue
        for index, token in enumerate(tokens):
            if Path(token).name != "llamafactory-cli":
                continue
            if tokens[index + 1 : index + 2] != ["train"]:
                continue
            config = tokens[index + 2] if index + 2 < len(tokens) else ""
            if not config:
                errors.append(
                    f"{script.name}:{lineno}: llamafactory-cli train requires a config path"
                )
            elif config.startswith("-") or any(char in config for char in "$`"):
                errors.append(
                    f"{script.name}:{lineno}: LLaMA-Factory config path must be a literal file"
                )
            elif config not in configs:
                configs.append(config)
    return configs, errors


def run_llamafactory_preflight(
    checker: Path,
    workspace: Path,
    run_root: Path,
    script_name: str,
    data: Path,
    configs: list[str],
) -> bool:
    for config in configs:
        completed = subprocess.run(
            [
                sys.executable,
                str(checker),
                "--workspace",
                str(workspace),
                "--run-root",
                str(run_root),
                "--config",
                config,
                "--script",
                script_name,
                "--data",
                str(data),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if completed.returncode:
            detail = completed.stdout.strip() or completed.stderr.strip()
            print(detail or "LLaMA-Factory preflight failed", file=sys.stderr)
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--script", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--runtime-env", required=True, choices=("verl", "base"))
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--environment-source-manifest", required=True)
    parser.add_argument("--python-user-manifest", required=True)
    parser.add_argument("--approved-data-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--llamafactory-preflight",
        default=str(
            Path(__file__).resolve().parents[1]
            / ".agents/skills/llamafactory-train-preflight/scripts/preflight.py"
        ),
    )
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    try:
        script = workspace_file(workspace, args.script)
    except RuntimeError as exc:
        print(f"ERROR TRAIN-SCRIPT-PATH: {exc}", file=sys.stderr)
        return 1
    completed = subprocess.run(
        ["bash", "-n", str(script)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        detail = completed.stderr.strip() or f"bash -n failed for {args.script}"
        print(f"ERROR TRAIN-SCRIPT-SYNTAX: {detail}", file=sys.stderr)
        return 1
    timeout_errors = validate_timeout_commands(script)
    if timeout_errors:
        for detail in timeout_errors:
            print(f"ERROR TRAIN-TIMEOUT-ARGS: {detail}", file=sys.stderr)
        return 1
    configs, config_errors = llamafactory_configs(script)
    if config_errors:
        for detail in config_errors:
            print(f"ERROR TRAIN-LF-CONFIG: {detail}", file=sys.stderr)
        return 1
    if configs and args.runtime_env != "base":
        print(
            "ERROR TRAIN-LF-RUNTIME-ENV: llamafactory-cli train requires the base runtime environment",
            file=sys.stderr,
        )
        return 1
    if configs and not run_llamafactory_preflight(
        Path(args.llamafactory_preflight),
        workspace,
        Path(args.run_root).resolve(),
        args.script,
        Path(args.data).resolve(),
        configs,
    ):
        return 1
    try:
        config_records = [
            {
                "path": config,
                "sha256": sha256_file(frozen_config_file(workspace, config)),
            }
            for config in configs
        ]
        source_manifest = Path(args.source_manifest).resolve()
        environment_source_manifest = Path(args.environment_source_manifest).resolve()
        python_user_manifest = Path(args.python_user_manifest).resolve()
        approved_manifest = Path(args.approved_data_manifest).resolve()
        record = {
            "schema_version": 1,
            "status": "passed",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "runtime_env": args.runtime_env,
            "framework": "llamafactory" if configs else "generic-shell",
            "checks": ["shell_syntax", "timeout_arguments"]
            + (["llamafactory_integration"] if configs else []),
            "script": {
                "path": f"/frozen_code/{args.script}",
                "sha256": sha256_file(script),
            },
            "configs": config_records,
            "source_manifest_sha256": sha256_file(source_manifest),
            "environment_source_manifest_sha256": sha256_file(
                environment_source_manifest
            ),
            "python_user_manifest_sha256": sha256_file(python_user_manifest),
            "approved_data_manifest_sha256": sha256_file(approved_manifest),
        }
        write_json(Path(args.output), record)
    except (OSError, RuntimeError) as exc:
        print(f"ERROR TRAIN-PREFLIGHT-RECORD: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
