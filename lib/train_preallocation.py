#!/usr/bin/env python3
"""Transactional publication for train-run preallocation snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path


SCHEMA_VERSION = 1


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    fsync_directory(path.parent)


def require_within(path: Path, root: Path, label: str) -> Path:
    absolute = Path(os.path.abspath(path))
    root_absolute = Path(os.path.abspath(root))
    try:
        absolute.relative_to(root_absolute)
    except ValueError as exc:
        raise RuntimeError(f"{label} escapes {root_absolute}: {absolute}") from exc
    return absolute


def validate_staging(run_dir: Path, staging: Path) -> tuple[Path, Path]:
    staging_root = run_dir / "host_control" / "train_preallocations"
    staging = require_within(staging, staging_root, "staging directory")
    if staging == staging_root:
        raise RuntimeError("staging directory must be below the staging root")
    if staging.is_symlink():
        raise RuntimeError(f"staging directory must not be a symlink: {staging}")
    return staging, staging_root


def failure_record_path(run_dir: Path, train_id: str) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return (
        run_dir
        / "provenance"
        / "preallocation_failures"
        / f"{train_id}.{stamp}.{os.getpid()}.json"
    )


def agent_run_path(run_dir: Path, path: Path) -> str:
    relative = path.relative_to(run_dir)
    return "/run/" + relative.as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_state(current: Path) -> dict:
    if current.is_symlink():
        return {"kind": "symlink", "target": os.readlink(current)}
    if current.exists():
        raise RuntimeError(f"approved-data current path is not a symlink: {current}")
    return {"kind": "absent"}


def restore_current(current: Path, previous: dict, new_target: str) -> None:
    if current.is_symlink() and os.readlink(current) != new_target:
        if previous.get("kind") == "symlink" and os.readlink(current) == previous.get(
            "target"
        ):
            return
        raise RuntimeError(
            f"current link changed outside the transaction: {current} -> {os.readlink(current)}"
        )
    if current.exists() and not current.is_symlink():
        raise RuntimeError(f"refusing to replace non-symlink current path: {current}")
    if previous.get("kind") == "symlink":
        tmp = current.with_name(f".{current.name}.restore.{os.getpid()}")
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        os.symlink(previous["target"], tmp)
        os.replace(tmp, current)
        fsync_directory(current.parent)
    elif previous.get("kind") == "absent":
        if current.is_symlink():
            current.unlink()
            fsync_directory(current.parent)
    else:
        raise RuntimeError("invalid previous current-link state")


def validate_journal(run_dir: Path, staging: Path, journal: dict) -> list[tuple[Path, Path]]:
    if journal.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("unsupported train preallocation journal schema")
    moves = []
    for item in journal.get("moves", []):
        src = require_within(Path(item["source"]), staging, "journal source")
        dst = require_within(Path(item["destination"]), run_dir, "journal destination")
        moves.append((src, dst))
    if not moves:
        raise RuntimeError("train preallocation journal has no moves")
    return moves


def rollback_journal(run_dir: Path, staging: Path, journal: dict, reason: str) -> None:
    moves = validate_journal(run_dir, staging, journal)
    current = require_within(
        Path(journal["current_link"]), run_dir / "approved_data", "current link"
    )
    new_target = str(journal["current_target"])
    rollback_errors = []

    try:
        restore_current(current, journal["previous_current"], new_target)
    except Exception as exc:  # best-effort rollback records every failure
        rollback_errors.append(f"current link: {exc}")

    for src, dst in reversed(moves):
        try:
            src_present = src.exists() or src.is_symlink()
            dst_present = dst.exists() or dst.is_symlink()
            if dst_present and not src_present:
                src.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dst, src)
                fsync_directory(dst.parent)
                if src.parent != dst.parent:
                    fsync_directory(src.parent)
            elif src_present and dst_present:
                raise RuntimeError(f"both source and destination exist: {src}, {dst}")
            elif not src_present and not dst_present:
                raise RuntimeError(f"both source and destination are absent: {src}, {dst}")
        except Exception as exc:  # best-effort rollback records every failure
            rollback_errors.append(str(exc))

    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": journal.get("run_id"),
        "train_run_id": journal.get("train_run_id"),
        "status": "rolled_back" if not rollback_errors else "rollback_incomplete",
        "reason": reason,
        "rollback_errors": rollback_errors,
        "journal": journal,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(
        failure_record_path(run_dir, str(journal.get("train_run_id", "unknown"))),
        record,
    )
    if rollback_errors:
        raise RuntimeError("train preallocation rollback was incomplete: " + "; ".join(rollback_errors))
    shutil.rmtree(staging)
    fsync_directory(staging.parent)


def command_publish(args: argparse.Namespace) -> int:
    run_dir = Path(os.path.abspath(args.run_dir))
    staging, _ = validate_staging(run_dir, Path(args.staging))
    if not staging.is_dir():
        raise RuntimeError(f"staging directory does not exist: {staging}")
    if not re.fullmatch(r"train_run_[0-9]{4,}", args.train_id):
        raise RuntimeError(f"invalid train-run id: {args.train_id}")
    current = require_within(
        Path(args.current_link), run_dir / "approved_data", "current link"
    )
    if current != run_dir / "approved_data" / "current":
        raise RuntimeError(f"unexpected approved-data current path: {current}")
    record_path = require_within(Path(args.record), run_dir, "transaction record")
    try:
        record_path.relative_to(staging)
    except ValueError:
        pass
    else:
        raise RuntimeError(f"transaction record must be outside staging: {record_path}")
    previous_current = current_state(current)
    moves = []
    destinations = set()
    for raw_source, raw_destination in args.move:
        source = require_within(Path(raw_source), staging, "publish source")
        destination = require_within(Path(raw_destination), run_dir, "publish destination")
        try:
            destination.relative_to(staging)
        except ValueError:
            pass
        else:
            raise RuntimeError(f"publish destination is inside staging: {destination}")
        if not (source.exists() or source.is_symlink()):
            raise RuntimeError(f"publish source does not exist: {source}")
        if destination.exists() or destination.is_symlink():
            raise RuntimeError(f"publish destination already exists: {destination}")
        if destination in destinations:
            raise RuntimeError(f"duplicate publish destination: {destination}")
        destinations.add(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if os.stat(source).st_dev != os.stat(destination.parent).st_dev:
            raise RuntimeError(f"publish move crosses filesystems: {source} -> {destination}")
        moves.append((source, destination))

    journal_path = staging / "transaction.json"
    journal = {
        "schema_version": SCHEMA_VERSION,
        "run_id": args.run_id,
        "train_run_id": args.train_id,
        "status": "publishing",
        "current_link": str(current),
        "current_target": args.current_target,
        "previous_current": previous_current,
        "record_path": str(record_path),
        "moves": [
            {"source": str(source), "destination": str(destination)}
            for source, destination in moves
        ],
        "published_count": 0,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(journal_path, journal)
    fail_after = int(os.environ.get("POSTTRAIN_TEST_PREALLOC_FAIL_AFTER_MOVES", "0"))
    crash_after = int(
        os.environ.get("POSTTRAIN_TEST_PREALLOC_CRASH_AFTER_MOVES", "0")
    )
    tmp_link = current.with_name(f".{current.name}.preallocation.{os.getpid()}")

    try:
        for index, (source, destination) in enumerate(moves, 1):
            os.replace(source, destination)
            fsync_directory(source.parent)
            if destination.parent != source.parent:
                fsync_directory(destination.parent)
            journal["published_count"] = index
            atomic_write_json(journal_path, journal)
            if crash_after and index >= crash_after:
                os._exit(86)
            if fail_after and index >= fail_after:
                raise RuntimeError(f"injected publication failure after {index} moves")

        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(args.current_target, tmp_link)
        os.replace(tmp_link, current)
        fsync_directory(current.parent)
        journal["status"] = "committed"
        atomic_write_json(record_path, journal)
        atomic_write_json(journal_path, journal)
    except Exception as exc:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        rollback_journal(run_dir, staging, journal, str(exc))
        raise

    shutil.rmtree(staging)
    fsync_directory(staging.parent)
    return 0


def command_abort(args: argparse.Namespace) -> int:
    run_dir = Path(os.path.abspath(args.run_dir))
    staging, _ = validate_staging(run_dir, Path(args.staging))
    if not staging.exists():
        return 0
    journal_path = staging / "transaction.json"
    if journal_path.is_file():
        with journal_path.open(encoding="utf-8") as handle:
            journal = json.load(handle)
        rollback_journal(run_dir, staging, journal, args.reason)
        return 0
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": args.run_id,
        "train_run_id": args.train_id,
        "status": "aborted_before_publication",
        "reason": args.reason,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    data_manifest = staging / "approved_data.manifest.json"
    if data_manifest.is_file() and not data_manifest.is_symlink():
        try:
            manifest_value = json.loads(data_manifest.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot preserve rejected data manifest: {exc}") from exc
        overlap_scan = manifest_value.get("overlap_scan")
        if isinstance(overlap_scan, dict) and (
            overlap_scan.get("matched_training_record_count", 0) > 0
            or overlap_scan.get("records_without_prompt_count", 0) > 0
        ):
            record["data_gate_rejection"] = overlap_scan
            record["data_gate_manifest_sha256"] = sha256_file(data_manifest)
    manifests = []
    for path in sorted(staging.rglob("*.json")):
        if path.is_file() and path.stat().st_size <= 2 * 1024 * 1024:
            manifests.append(str(path.relative_to(staging)))
    record["staged_manifests"] = manifests
    output_path = failure_record_path(run_dir, args.train_id)
    atomic_write_json(output_path, record)
    shutil.rmtree(staging)
    fsync_directory(staging.parent)
    if "data_gate_rejection" in record:
        print(f"Data gate rejection report: {agent_run_path(run_dir, output_path)}")
        print("Inspect the report before changing or retrying training data.")
    return 0


def command_recover(args: argparse.Namespace) -> int:
    run_dir = Path(os.path.abspath(args.run_dir))
    root = run_dir / "host_control" / "train_preallocations"
    root.mkdir(parents=True, exist_ok=True)
    for staging in sorted(root.iterdir()):
        if staging.is_symlink() or not staging.is_dir():
            raise RuntimeError(f"invalid train preallocation staging entry: {staging}")
        journal_path = staging / "transaction.json"
        if not journal_path.is_file():
            record = {
                "schema_version": SCHEMA_VERSION,
                "status": "recovered_unpublished_staging",
                "staging": str(staging),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            atomic_write_json(failure_record_path(run_dir, staging.name), record)
            shutil.rmtree(staging)
            continue
        with journal_path.open(encoding="utf-8") as handle:
            journal = json.load(handle)
        if journal.get("status") == "committed":
            moves = validate_journal(run_dir, staging, journal)
            for source, destination in moves:
                if source.exists() or source.is_symlink():
                    raise RuntimeError(
                        f"committed transaction still has staged source: {source}"
                    )
                if not (destination.exists() or destination.is_symlink()):
                    raise RuntimeError(
                        f"committed transaction is missing destination: {destination}"
                    )
            current = require_within(
                Path(journal["current_link"]),
                run_dir / "approved_data",
                "current link",
            )
            if not current.is_symlink() or os.readlink(current) != journal["current_target"]:
                raise RuntimeError("committed transaction has an inconsistent current link")
            record_path = require_within(
                Path(journal["record_path"]), run_dir, "transaction record"
            )
            if not record_path.is_file():
                raise RuntimeError(
                    f"committed transaction record is missing: {record_path}"
                )
            shutil.rmtree(staging)
            fsync_directory(staging.parent)
            continue
        rollback_journal(run_dir, staging, journal, "recovered interrupted publication")
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="command", required=True)

    publish = sub.add_parser("publish")
    publish.add_argument("--run-dir", required=True)
    publish.add_argument("--run-id", required=True)
    publish.add_argument("--train-id", required=True)
    publish.add_argument("--staging", required=True)
    publish.add_argument("--current-link", required=True)
    publish.add_argument("--current-target", required=True)
    publish.add_argument("--record", required=True)
    publish.add_argument("--move", nargs=2, action="append", default=[], required=True)
    publish.set_defaults(func=command_publish)

    abort = sub.add_parser("abort")
    abort.add_argument("--run-dir", required=True)
    abort.add_argument("--run-id", required=True)
    abort.add_argument("--train-id", required=True)
    abort.add_argument("--staging", required=True)
    abort.add_argument("--reason", required=True)
    abort.set_defaults(func=command_abort)

    recover = sub.add_parser("recover")
    recover.add_argument("--run-dir", required=True)
    recover.set_defaults(func=command_recover)
    return root


def main() -> int:
    args = parser().parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print(f"train preallocation transaction failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
