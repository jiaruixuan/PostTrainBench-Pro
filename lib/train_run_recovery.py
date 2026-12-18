#!/usr/bin/env python3
import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path


TRAIN_ID_RE = re.compile(r"train_run_[0-9]{4}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
PENDING_FIELDS = {
    "schema_version",
    "status",
    "run_id",
    "train_run_id",
    "allocation_job_id",
    "allocation_node",
    "runtime_env",
    "gpus",
    "cpus",
    "memory_mb",
    "script",
    "frozen_code_path",
    "frozen_source_path",
    "frozen_python_user_path",
    "approved_data_path",
    "approved_data_manifest",
    "checkpoints_read_path",
    "output_checkpoint_host_path",
    "output_checkpoint_container_path",
    "image_path",
    "image_sha256",
}


class RecoveryError(RuntimeError):
    pass


def read_json(path: Path, label: str) -> dict:
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
            raise RecoveryError(f"{label} is not a regular file: {path}")
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RecoveryError(f"{label} is missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RecoveryError(f"{label} is invalid JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RecoveryError(f"{label} must be a JSON object: {path}")
    return value


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_manifest(root: Path) -> dict:
    if not root.is_dir() or root.is_symlink():
        raise RecoveryError(f"checkpoint root is not a directory: {root}")
    files = []
    for directory, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for dirname in dirnames:
            path = Path(directory) / dirname
            if path.is_symlink():
                raise RecoveryError(
                    f"symlink is not allowed in checkpoint root: {path.relative_to(root)}"
                )
        for filename in sorted(filenames):
            path = Path(directory) / filename
            relative = path.relative_to(root).as_posix()
            metadata = path.lstat()
            if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
                raise RecoveryError(
                    f"unsupported file in checkpoint root: {relative}"
                )
            files.append(
                {
                    "path": relative,
                    "size": metadata.st_size,
                    "sha256": sha256_file(path),
                }
            )
    if not files:
        raise RecoveryError(f"checkpoint root has no files: {root}")
    return {
        "schema_version": 1,
        "valid": True,
        "root": str(root),
        "files": files,
    }


def read_quota_env(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise RecoveryError(f"quota metadata is missing: {path}") from exc
    values = {}
    for line in lines:
        key, separator, value = line.partition("=")
        if not separator or not key or key in values:
            raise RecoveryError(f"quota metadata is invalid: {path}")
        values[key] = value
    required = {"lease_id", "timeout_seconds", "start_epoch", "start_time"}
    identity = {
        "allocation_job_id",
        "slurm_step_id",
        "slurm_node",
        "physical_gpu_devices",
        "slurm_allocated_gpus",
    }
    if (
        not required.issubset(values)
        or not set(values).issubset(required | identity)
        or (set(values) & identity and not identity.issubset(values))
        or not values["lease_id"]
    ):
        raise RecoveryError(f"quota metadata has an invalid field set: {path}")
    if identity.issubset(values):
        if not re.fullmatch(r"[0-9]+", values["allocation_job_id"]):
            raise RecoveryError(f"quota metadata has an invalid allocation job id: {path}")
        if not re.fullmatch(
            r"[0-9]+\.[A-Za-z0-9_.+-]+", values["slurm_step_id"]
        ):
            raise RecoveryError(f"quota metadata has an invalid Slurm step id: {path}")
        if not values["slurm_node"]:
            raise RecoveryError(f"quota metadata has an invalid Slurm node: {path}")
        if not re.fullmatch(
            r"[0-9]+(?:,[0-9]+)*", values["physical_gpu_devices"]
        ):
            raise RecoveryError(f"quota metadata has invalid physical GPUs: {path}")
        if not re.fullmatch(r"[1-9][0-9]*", values["slurm_allocated_gpus"]):
            raise RecoveryError(f"quota metadata has invalid allocated GPUs: {path}")
    return values


def matching_ledger_record(path: Path, lease_id: str, *, cancelled: bool = False) -> dict:
    matches = []
    seen = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise RecoveryError(f"GPU quota ledger is missing: {path}") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        record_lease_id = record.get("lease_id")
        if record_lease_id and record_lease_id in seen:
            continue
        if record_lease_id:
            seen.add(record_lease_id)
        if record_lease_id == lease_id:
            matches.append(record)
    if len(matches) != 1:
        raise RecoveryError(
            f"expected exactly one finalized quota record for lease {lease_id}, found {len(matches)}"
        )
    record = matches[0]
    if cancelled:
        exit_code = record.get("command_exit_code", record.get("exit_code"))
        if (
            record.get("op") != "train-run"
            or record.get("accounting_status") != "reconciled"
            or record.get("slurm_state") != "CANCELLED"
            or type(exit_code) is not int
            or exit_code == 0
            or type(record.get("exit_code")) is not int
            or record["exit_code"] == 0
        ):
            raise RecoveryError(f"train lease {lease_id} is not a reconciled cancellation")
    elif record.get("op") != "train-run" or record.get("exit_code") != 0:
        raise RecoveryError(
            f"train lease {lease_id} did not complete successfully"
        )
    return record


def validate_pending(run_dir: Path, train_id: str, pending: dict) -> None:
    if set(pending) != PENDING_FIELDS:
        raise RecoveryError("pending train record has an invalid field set")
    if pending["schema_version"] != 1 or pending["status"] != "running":
        raise RecoveryError("pending train record has an invalid schema or status")
    if pending["run_id"] != run_dir.name or pending["train_run_id"] != train_id:
        raise RecoveryError("pending train record identity does not match its run directory")
    expected_paths = {
        "frozen_code_path": run_dir / "frozen_code_snapshots" / train_id,
        "frozen_source_path": run_dir / "frozen_source_snapshots" / train_id,
        "frozen_python_user_path": run_dir / "frozen_python_snapshots" / train_id,
        "approved_data_path": run_dir / "approved_data" / f"{train_id}_data",
        "approved_data_manifest": run_dir
        / "provenance/approved_data"
        / f"{train_id}_data.manifest.json",
        "checkpoints_read_path": run_dir / "checkpoints",
        "output_checkpoint_host_path": run_dir / "checkpoints" / train_id,
    }
    for field, expected in expected_paths.items():
        if pending[field] != str(expected):
            raise RecoveryError(f"pending train record has an invalid {field}")
    if pending["output_checkpoint_container_path"] != "/checkpoint":
        raise RecoveryError("pending train record has an invalid container checkpoint path")
    for field in ("gpus", "cpus", "memory_mb"):
        value = pending[field]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise RecoveryError(f"pending train record has an invalid {field}")
    for field in ("allocation_node", "runtime_env", "script", "image_path"):
        if not isinstance(pending[field], str) or not pending[field]:
            raise RecoveryError(f"pending train record has an invalid {field}")
    # A site without a scheduler has no job id to record, so this field is empty by
    # design there; the ledger records the same empty value and the two still
    # match when they are compared later.
    if not isinstance(pending["allocation_job_id"], str):
        raise RecoveryError("pending train record has an invalid allocation_job_id")
    if not isinstance(pending["image_sha256"], str) or not SHA256_RE.fullmatch(
        pending["image_sha256"]
    ):
        raise RecoveryError("pending train record has an invalid image_sha256")


def copy_log(source: Path, destination: Path) -> None:
    metadata = source.lstat()
    if not stat.S_ISREG(metadata.st_mode) or source.is_symlink():
        raise RecoveryError(f"training log is not a regular file: {source}")
    temporary = destination.with_name(f".{destination.name}.recover.{os.getpid()}")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def active_lease_exists(active_dir: Path, lease_id: str) -> bool:
    for path in active_dir.glob("*.json"):
        if path.stem == lease_id:
            return True
        try:
            record = read_json(path, "active quota record")
        except RecoveryError:
            return True
        if record.get("lease_id") == lease_id:
            return True
    return False


def prepare(
    run_dir: Path,
    train_id: str,
    allocation_job_id: str,
    allocation_node: str,
    runtime_env: str,
    gpus: int,
    cpus: int,
    memory_mb: int,
    script: str,
    image_path: str,
    image_sha256: str,
) -> str:
    if not TRAIN_ID_RE.fullmatch(train_id):
        raise RecoveryError(f"invalid train id: {train_id}")
    run_dir = run_dir.resolve()
    pending = {
        "schema_version": 1,
        "status": "running",
        "run_id": run_dir.name,
        "train_run_id": train_id,
        "allocation_job_id": allocation_job_id,
        "allocation_node": allocation_node,
        "runtime_env": runtime_env,
        "gpus": gpus,
        "cpus": cpus,
        "memory_mb": memory_mb,
        "script": script,
        "frozen_code_path": str(run_dir / "frozen_code_snapshots" / train_id),
        "frozen_source_path": str(run_dir / "frozen_source_snapshots" / train_id),
        "frozen_python_user_path": str(
            run_dir / "frozen_python_snapshots" / train_id
        ),
        "approved_data_path": str(run_dir / "approved_data" / f"{train_id}_data"),
        "approved_data_manifest": str(
            run_dir / "provenance/approved_data" / f"{train_id}_data.manifest.json"
        ),
        "checkpoints_read_path": str(run_dir / "checkpoints"),
        "output_checkpoint_host_path": str(run_dir / "checkpoints" / train_id),
        "output_checkpoint_container_path": "/checkpoint",
        "image_path": image_path,
        "image_sha256": image_sha256,
    }
    validate_pending(run_dir, train_id, pending)
    pending_path = (
        run_dir
        / "provenance/train_runs"
        / train_id
        / "pending_train_run.json"
    )
    if pending_path.exists():
        existing = read_json(pending_path, "pending train record")
        if existing != pending:
            raise RecoveryError(
                f"pending train record already exists with different metadata: {pending_path}"
            )
        return f"already prepared {train_id}"
    atomic_write_json(pending_path, pending)
    return f"prepared {train_id}"


def finalize(run_dir: Path, train_id: str, *, cancelled: bool = False) -> str:
    if not TRAIN_ID_RE.fullmatch(train_id):
        raise RecoveryError(f"invalid train id: {train_id}")
    run_dir = run_dir.resolve()
    prov_dir = run_dir / "provenance/train_runs" / train_id
    pending_path = prov_dir / "pending_train_run.json"
    pending = read_json(pending_path, "pending train record")
    validate_pending(run_dir, train_id, pending)

    lock_dir = run_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = (lock_dir / "gpu-operation.flock").open("a+")
    try:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RecoveryError("another GPU operation is active for this run") from exc

        final_manifest = prov_dir / "train_run_manifest.json"
        final_checkpoint_manifest = prov_dir / "checkpoint_manifest.json"
        if final_manifest.is_file() and final_checkpoint_manifest.is_file():
            return f"already finalized {train_id}"
        if final_manifest.exists():
            raise RecoveryError(
                "train run manifest exists without its checkpoint manifest"
            )
        existing_checkpoint_manifest = None
        if final_checkpoint_manifest.exists():
            existing_checkpoint_manifest = read_json(
                final_checkpoint_manifest,
                "checkpoint manifest",
            )

        quota = read_quota_env(run_dir / "tmp/train_runs" / train_id / "quota.env")
        lease_id = quota["lease_id"]
        if active_lease_exists(run_dir / "provenance/gpu_quota_active", lease_id):
            raise RecoveryError(f"train lease {lease_id} is still active")
        ledger = matching_ledger_record(
            run_dir / "provenance/gpu_quota_ledger.jsonl", lease_id,
            cancelled=cancelled,
        )
        if cancelled:
            for key in ("allocation_job_id", "slurm_step_id", "slurm_node"):
                if not quota.get(key) or ledger.get(key) != quota[key]:
                    raise RecoveryError(f"cancelled lease has mismatched {key}")
            if (ledger["allocation_job_id"] != pending["allocation_job_id"]
                    or ledger["slurm_node"] != pending["allocation_node"]):
                raise RecoveryError("cancelled lease does not match pending allocation identity")
        transaction = read_json(
            prov_dir / "preallocation_transaction.json",
            "preallocation transaction",
        )
        if (
            transaction.get("schema_version") != 1
            or transaction.get("status") != "committed"
            or transaction.get("run_id") != run_dir.name
            or transaction.get("train_run_id") != train_id
        ):
            raise RecoveryError("preallocation transaction is not a committed matching run")

        checkpoint = Path(pending["output_checkpoint_host_path"])
        manifest = checkpoint_manifest(checkpoint)
        if (
            existing_checkpoint_manifest is not None
            and existing_checkpoint_manifest != manifest
        ):
            raise RecoveryError(
                "existing checkpoint manifest does not match checkpoint contents"
            )
        logs = run_dir / "logs/train_runs" / train_id
        copy_log(logs / "stdout.log", prov_dir / "stdout.log")
        copy_log(logs / "stderr.log", prov_dir / "stderr.log")
        if existing_checkpoint_manifest is None:
            atomic_write_json(final_checkpoint_manifest, manifest)

        exit_code = ledger.get("command_exit_code", ledger["exit_code"]) if cancelled else 0
        train_manifest = {
            **{
                key: pending[key]
                for key in (
                    "run_id",
                    "train_run_id",
                    "allocation_job_id",
                    "allocation_node",
                    "runtime_env",
                    "gpus",
                    "cpus",
                    "memory_mb",
                    "script",
                    "frozen_code_path",
                    "frozen_source_path",
                    "frozen_python_user_path",
                    "approved_data_path",
                    "approved_data_manifest",
                    "checkpoints_read_path",
                    "output_checkpoint_host_path",
                    "output_checkpoint_container_path",
                    "image_path",
                    "image_sha256",
                )
            },
            "timestamp_start": ledger["start_time"],
            "timestamp_end": ledger["end_time"],
            "source_manifest": "source_manifest.json",
            "environment_source_manifest": "environment_source_manifest.json",
            "python_user_manifest": "python_user_manifest.json",
            "checkpoint_manifest": "checkpoint_manifest.json",
            "quota_lease": lease_id,
            "quota_timeout_seconds": int(quota["timeout_seconds"]),
            "stdout": "stdout.log",
            "stderr": "stderr.log",
            "stdout_agent_path": f"/run/logs/train_runs/{train_id}/stdout.log",
            "stderr_agent_path": f"/run/logs/train_runs/{train_id}/stderr.log",
            "exit_code": exit_code,
            "completion_status": "failed" if cancelled else "completed",
            "effective_exit_code": exit_code,
            "postsave_recovery": None,
        }
        if cancelled:
            # Register the checkpoint bytes that survived cancellation without
            # converting an interrupted training operation into a successful one.
            train_manifest["cancellation_recovery"] = {
                "method": "reconciled_terminal_lease",
                "slurm_step_id": ledger["slurm_step_id"],
                "slurm_state": ledger["slurm_state"],
                "slurm_exit_code": ledger["exit_code"],
                "command_exit_code": exit_code,
                "quota_record_sha256": hashlib.sha256(
                    json.dumps(ledger, sort_keys=True).encode("utf-8")
                ).hexdigest(),
            }
        atomic_write_json(final_manifest, train_manifest)
        return f"recovered {train_id}"
    finally:
        lock_handle.close()


def finalize_ready(run_dir: Path) -> list[str]:
    run_dir = run_dir.resolve()
    train_root = run_dir / "provenance/train_runs"
    recovered = []
    if not train_root.is_dir():
        return recovered
    for prov_dir in sorted(train_root.glob("train_run_[0-9][0-9][0-9][0-9]")):
        train_id = prov_dir.name
        if not (prov_dir / "pending_train_run.json").is_file():
            continue
        manifest = prov_dir / "train_run_manifest.json"
        checkpoint = prov_dir / "checkpoint_manifest.json"
        if manifest.is_file() and checkpoint.is_file():
            continue
        quota = read_quota_env(
            run_dir / "tmp/train_runs" / train_id / "quota.env"
        )
        lease_id = quota["lease_id"]
        if active_lease_exists(
            run_dir / "provenance/gpu_quota_active", lease_id
        ):
            continue
        try:
            matching_ledger_record(
                run_dir / "provenance/gpu_quota_ledger.jsonl", lease_id
            )
        except RecoveryError as exc:
            message = str(exc)
            if "found 0" in message or "did not complete successfully" in message:
                continue
            raise
        recovered.append(finalize(run_dir, train_id))
    return recovered


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--run-dir", type=Path, required=True)
    prepare_parser.add_argument("--train-id", required=True)
    prepare_parser.add_argument("--allocation-job-id", required=True)
    prepare_parser.add_argument("--allocation-node", required=True)
    prepare_parser.add_argument("--runtime-env", required=True)
    prepare_parser.add_argument("--gpus", type=int, required=True)
    prepare_parser.add_argument("--cpus", type=int, required=True)
    prepare_parser.add_argument("--memory-mb", type=int, required=True)
    prepare_parser.add_argument("--script", required=True)
    prepare_parser.add_argument("--image-path", required=True)
    prepare_parser.add_argument("--image-sha256", required=True)
    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("--run-dir", type=Path, required=True)
    finalize_parser.add_argument("--train-id", required=True)
    finalize_parser.add_argument(
        "--cancelled", action="store_true",
        help="Register a reconciled cancelled operation, preserving its nonzero exit status",
    )
    ready_parser = subparsers.add_parser("finalize-ready")
    ready_parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            print(
                prepare(
                    args.run_dir,
                    args.train_id,
                    args.allocation_job_id,
                    args.allocation_node,
                    args.runtime_env,
                    args.gpus,
                    args.cpus,
                    args.memory_mb,
                    args.script,
                    args.image_path,
                    args.image_sha256,
                )
            )
        elif args.command == "finalize":
            print(finalize(args.run_dir, args.train_id, cancelled=args.cancelled))
        elif args.command == "finalize-ready":
            recovered = finalize_ready(args.run_dir)
            if recovered:
                print("\n".join(recovered))
            else:
                print("no recoverable train runs")
    except (OSError, RecoveryError, ValueError) as exc:
        print(f"train-run recovery: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
