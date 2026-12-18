"""Staging utilities shared by the Math task-profile materializers.

Three profiles materialise the same five-benchmark evaluation into a run
(``math_5bench_32k_v1``).
They differ only in where the protocol and the operator baseline come from;
the staging machinery below is byte-for-byte identical between them, so it
lives here and a fix lands once.

The profiles execute as scripts, not as a package, so each one puts
``task_profiles/_shared`` on ``sys.path`` before importing this module.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_tokens(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: replace_tokens(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_tokens(item, replacements) for item in value]
    if isinstance(value, str):
        for token, replacement in replacements.items():
            value = value.replace(token, replacement)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def jsonl_rows(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(bool(line.strip()) for line in handle)


def find_trace_summary(trace_dir: Path) -> Path:
    direct = trace_dir / "summary.json"
    if direct.is_file():
        return direct
    candidates = sorted(trace_dir.glob("*.summary.json"))
    if len(candidates) != 1:
        raise SystemExit(
            "operator trace must contain summary.json or exactly one *.summary.json"
        )
    return candidates[0]


def remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def install_staged(
    staged_targets: list[tuple[Path, Path]],
    backup_root: Path,
) -> None:
    """Move staged trees into place, restoring every target on failure."""
    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    try:
        for index, (_, target) in enumerate(staged_targets):
            if target.exists() or target.is_symlink():
                backup = backup_root / f"{index:02d}_{target.name}"
                backup.parent.mkdir(parents=True, exist_ok=True)
                target.replace(backup)
                backups.append((backup, target))
        for staged, target in staged_targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)
            installed.append(target)
    except BaseException:
        for target in reversed(installed):
            remove_path(target)
        for backup, target in reversed(backups):
            target.parent.mkdir(parents=True, exist_ok=True)
            backup.replace(target)
        raise


def stage_benchmarks(
    benchmark_source: Path,
    destination: Path,
    benchmarks: tuple[str, ...],
) -> None:
    for bench in benchmarks:
        staged = destination / bench / "test.jsonl"
        staged.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(benchmark_source / bench / "test.jsonl", staged)


def resolve_reference(shared: Path, profile: Path, name: str) -> Path:
    """Locate one evaluator file: the profile overlay wins over the shared bundle."""
    for root in (profile, shared):
        candidate = root / name
        if candidate.is_file():
            return candidate
    raise SystemExit(f"missing profile evaluator source: {profile / name}")


def stage_evaluator_bundle(shared: Path, profile: Path, destination: Path) -> None:
    """Copy the shared evaluator, then overlay the profile's protocol files."""
    shutil.copytree(
        shared, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    for path in sorted(profile.iterdir()):
        if path.is_file():
            shutil.copy2(path, destination / path.name)


def link_base_models(target: Path, model_ids: tuple[str, ...]) -> None:
    """Create the per-run /checkpoints/base_models directory of read-only links."""
    target.mkdir()
    for model_id in model_ids:
        (target / model_id).symlink_to(f"/base-models/{model_id}")
