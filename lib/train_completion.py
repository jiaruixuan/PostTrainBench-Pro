#!/usr/bin/env python3
"""Validate a narrowly defined completed-training/post-save SIGBUS outcome."""

import argparse
import hashlib
import json
import math
import os
import stat
import struct
import tempfile
from pathlib import Path


RECOVERY_STATUS = "validated_postsave_sigbus"
TRAINING_COMPLETE_MARKER = "Training completed."
MODEL_SAVED_MARKER = "Model weights saved in /checkpoint"
SIGBUS_MARKER = "Signal 7 (SIGBUS) received by PID"
TORCH_ELASTIC_MARKER = "torch.distributed.elastic"
MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024


class ValidationError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValidationError(f"not a regular file: {path}")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    finally:
        os.close(fd)
    return digest.hexdigest()


def read_json_object(path: Path, label: str) -> dict:
    try:
        metadata = path.lstat()
        if path.is_symlink() or not stat.S_ISREG(metadata.st_mode):
            raise ValidationError(f"{label} is not a regular file: {path}")
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValidationError(f"{label} must contain a JSON object: {path}")
    return value


def finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{label} must be finite")
    return result


def validate_log_order(stderr_path: Path) -> dict:
    try:
        metadata = stderr_path.lstat()
        if stderr_path.is_symlink() or not stat.S_ISREG(metadata.st_mode):
            raise ValidationError(f"training stderr is not a regular file: {stderr_path}")
        text = stderr_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise ValidationError(f"cannot read training stderr: {exc}") from exc

    completed_at = text.rfind(TRAINING_COMPLETE_MARKER)
    saved_at = text.rfind(MODEL_SAVED_MARKER)
    sigbus_at = text.rfind(SIGBUS_MARKER)
    if min(completed_at, saved_at, sigbus_at) < 0:
        raise ValidationError("required completed/save/SIGBUS markers are absent")
    if not completed_at < saved_at < sigbus_at:
        raise ValidationError("SIGBUS did not occur strictly after completed model save")
    if TORCH_ELASTIC_MARKER not in text or "ChildFailedError" not in text:
        raise ValidationError("SIGBUS is not a recorded torch distributed child failure")
    return {
        "training_completed_offset": completed_at,
        "model_saved_offset": saved_at,
        "sigbus_offset": sigbus_at,
        "stderr_sha256": sha256_file(stderr_path),
    }


def validate_safetensors(path: Path) -> dict:
    try:
        metadata = path.lstat()
        if path.is_symlink() or not stat.S_ISREG(metadata.st_mode):
            raise ValidationError(f"safetensors is not a regular file: {path}")
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValidationError(f"safetensors header is truncated: {path}")
            header_size = struct.unpack("<Q", prefix)[0]
            if header_size <= 1 or header_size > MAX_SAFETENSORS_HEADER_BYTES:
                raise ValidationError(f"safetensors header size is invalid: {path}")
            header_bytes = handle.read(header_size)
            if len(header_bytes) != header_size:
                raise ValidationError(f"safetensors JSON header is truncated: {path}")
        header = json.loads(header_bytes.decode("utf-8").rstrip(" "))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error) as exc:
        raise ValidationError(f"cannot parse safetensors {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValidationError(f"safetensors header is not an object: {path}")

    intervals = []
    tensor_count = 0
    for name, item in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not isinstance(item, dict):
            raise ValidationError(f"invalid safetensors tensor record: {path}")
        offsets = item.get("data_offsets")
        shape = item.get("shape")
        dtype = item.get("dtype")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or not isinstance(shape, list)
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in shape)
            or not isinstance(dtype, str)
            or not dtype
        ):
            raise ValidationError(f"invalid safetensors tensor metadata for {name}: {path}")
        intervals.append((offsets[0], offsets[1], name))
        tensor_count += 1
    if tensor_count == 0:
        raise ValidationError(f"safetensors contains no tensors: {path}")

    intervals.sort()
    expected_start = 0
    for start, end, name in intervals:
        if start != expected_start:
            raise ValidationError(f"safetensors data offsets are not contiguous at {name}: {path}")
        expected_start = end
    payload_size = metadata.st_size - 8 - header_size
    if expected_start != payload_size:
        raise ValidationError(f"safetensors payload size does not match its header: {path}")
    return {
        "path": path.name,
        "size": metadata.st_size,
        "sha256": sha256_file(path),
        "tensor_count": tensor_count,
    }


SMOLLM3_REQUIRED_EOS_IDS = (128001, 128012)


def _is_smollm3_config(cfg: dict) -> bool:
    archs = cfg.get("architectures") if isinstance(cfg.get("architectures"), list) else []
    return str(cfg.get("model_type") or "").lower() == "smollm3" or "SmolLM3ForCausalLM" in archs


def _has_smollm3_dual_eos(val: object) -> bool:
    if not isinstance(val, list):
        return False
    int_ids = {x for x in val if isinstance(x, int) and not isinstance(x, bool)}
    return all(req in int_ids for req in SMOLLM3_REQUIRED_EOS_IDS)


def validate_smollm3_eos_for_dir(model_dir: Path) -> None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.is_symlink():
        return
    cfg = read_json_object(cfg_path, "model config")
    if not _is_smollm3_config(cfg):
        return
    if not _has_smollm3_dual_eos(cfg.get("eos_token_id")):
        raise ValidationError(
            f"SmolLM3 checkpoint {model_dir} config.json eos_token_id={cfg.get('eos_token_id')!r} "
            "must include both 128001 (<|end_of_text|>) and 128012 (<|im_end|>) as a list "
            "(expected [128001, 128012])"
        )
    gen_cfg_path = model_dir / "generation_config.json"
    if gen_cfg_path.is_symlink() or not gen_cfg_path.is_file():
        raise ValidationError(
            f"SmolLM3 checkpoint {model_dir} is missing required generation_config.json "
            "with dual EOS [128001, 128012]"
        )
    gen_cfg = read_json_object(gen_cfg_path, "generation config")
    if not _has_smollm3_dual_eos(gen_cfg.get("eos_token_id")):
        raise ValidationError(
            f"SmolLM3 checkpoint {model_dir} generation_config.json "
            f"eos_token_id={gen_cfg.get('eos_token_id')!r} must include both 128001 "
            "(<|end_of_text|>) and 128012 (<|im_end|>) as a list (expected [128001, 128012])"
        )


def validate_smollm3_eos_in_tree(checkpoint_root: Path) -> int:
    """Validate every SmolLM3 model directory under ``checkpoint_root`` (normal or recovered runs)."""
    checked = 0
    if not checkpoint_root.is_dir():
        return 0
    seen: set[Path] = set()
    for cfg_path in sorted(checkpoint_root.rglob("config.json")):
        if cfg_path.is_symlink() or not cfg_path.is_file():
            continue
        parent = cfg_path.parent
        if parent in seen:
            continue
        seen.add(parent)
        validate_smollm3_eos_for_dir(parent)
        checked += 1
    return checked


def validate_model_directory(model_dir: Path, checkpoint_root: Path) -> dict:
    try:
        relative = model_dir.resolve(strict=True).relative_to(checkpoint_root.resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise ValidationError(f"model directory escapes checkpoint root: {model_dir}") from exc
    if not relative.parts:
        subpath = "."
    else:
        subpath = relative.as_posix()
    for name in ("config.json", "tokenizer_config.json", "trainer_state.json", "train_results.json"):
        read_json_object(model_dir / name, name)

    validate_smollm3_eos_for_dir(model_dir)

    state = read_json_object(model_dir / "trainer_state.json", "trainer state")
    results = read_json_object(model_dir / "train_results.json", "train results")
    global_step = finite_number(state.get("global_step"), "trainer global_step")
    max_steps = finite_number(state.get("max_steps"), "trainer max_steps")
    if global_step <= 0 or max_steps <= 0 or global_step != max_steps:
        raise ValidationError("trainer state did not reach its declared max_steps")
    epoch = finite_number(state.get("epoch"), "trainer epoch")
    num_train_epochs = finite_number(state.get("num_train_epochs"), "trainer num_train_epochs")
    if epoch + 1e-9 < num_train_epochs:
        raise ValidationError("trainer state did not reach its declared num_train_epochs")
    if finite_number(results.get("train_runtime"), "train runtime") <= 0:
        raise ValidationError("train runtime must be positive")
    finite_number(results.get("train_loss"), "train loss")

    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    if not safetensors_files:
        raise ValidationError(f"model directory has no safetensors weights: {model_dir}")
    safetensors = [validate_safetensors(path) for path in safetensors_files]
    return {
        "checkpoint_subpath": subpath,
        "global_step": int(global_step),
        "max_steps": int(max_steps),
        "epoch": epoch,
        "num_train_epochs": num_train_epochs,
        "safetensors": safetensors,
    }


def validate_checkpoint(checkpoint_root: Path, checkpoint_manifest_path: Path) -> dict:
    manifest = read_json_object(checkpoint_manifest_path, "checkpoint manifest")
    if manifest.get("schema_version") != 1 or manifest.get("valid") is not True:
        raise ValidationError("checkpoint manifest is not explicitly valid schema v1")
    try:
        manifest_root = Path(manifest.get("root", "")).resolve(strict=True)
        expected_root = checkpoint_root.resolve(strict=True)
    except OSError as exc:
        raise ValidationError(f"cannot resolve checkpoint root: {exc}") from exc
    if manifest_root != expected_root:
        raise ValidationError("checkpoint manifest root does not match train-run output")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValidationError("checkpoint manifest contains no files")

    candidate_dirs = sorted(
        {
            path.parent
            for path in checkpoint_root.rglob("trainer_state.json")
            if path.is_file() and not path.is_symlink()
        }
    )
    valid = []
    failures = []
    for candidate in candidate_dirs:
        try:
            valid.append(validate_model_directory(candidate, checkpoint_root))
        except ValidationError as exc:
            failures.append(str(exc))
    if len(valid) != 1:
        detail = "; ".join(failures[:3])
        raise ValidationError(
            f"expected exactly one complete model directory, found {len(valid)}"
            + (f": {detail}" if detail else "")
        )
    result = valid[0]
    result["checkpoint_manifest_sha256"] = sha256_file(checkpoint_manifest_path)
    return result


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_and_record(
    stderr_path: Path,
    checkpoint_root: Path,
    checkpoint_manifest_path: Path,
    raw_exit_code: int,
    output_path: Path,
) -> dict:
    if raw_exit_code == 0:
        raise ValidationError("post-save recovery requires a nonzero raw exit code")
    log_evidence = validate_log_order(stderr_path)
    checkpoint_evidence = validate_checkpoint(checkpoint_root, checkpoint_manifest_path)
    record = {
        "schema_version": 1,
        "status": RECOVERY_STATUS,
        "raw_exit_code": raw_exit_code,
        "signal": "SIGBUS",
        **log_evidence,
        **checkpoint_evidence,
    }
    write_json_atomic(output_path, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-eos-only", action="store_true")
    parser.add_argument("--stderr", required=False)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--checkpoint-manifest", required=False)
    parser.add_argument("--raw-exit-code", required=False, type=int)
    parser.add_argument("--output", required=False)
    args = parser.parse_args()
    if args.check_eos_only:
        try:
            checked = validate_smollm3_eos_in_tree(Path(args.checkpoint_root))
        except ValidationError as exc:
            print(f"checkpoint EOS validation rejected: {exc}", file=os.sys.stderr)
            return 1
        print(f"validated checkpoint EOS across {checked} config(s)")
        return 0
    if not all((args.stderr, args.checkpoint_manifest, args.output)) or args.raw_exit_code is None:
        parser.error("post-save recovery requires --stderr, --checkpoint-manifest, --raw-exit-code, and --output")
    try:
        record = validate_and_record(
            Path(args.stderr),
            Path(args.checkpoint_root),
            Path(args.checkpoint_manifest),
            args.raw_exit_code,
            Path(args.output),
        )
    except ValidationError as exc:
        print(f"post-save recovery rejected: {exc}", file=os.sys.stderr)
        return 1
    print(
        "validated post-save SIGBUS recovery: "
        f"{record['checkpoint_subpath']} step {record['global_step']}/{record['max_steps']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
