#!/usr/bin/env python3
"""Create and recognize host-issued checkpoint submissions."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import posixpath
import re
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path


TRAIN_ID = re.compile(r"train_run_[0-9]{4,}")
SHA256 = re.compile(r"[0-9a-f]{64}")


def fail(message: str) -> None:
    raise SystemExit(f"submission rejected: {message}")


def read_json_object(path: Path, label: str) -> dict:
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
            fail(f"{label} is not a regular file: {path}")
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"cannot read {label} {path}: {exc}")
    if not isinstance(value, dict):
        fail(f"{label} must contain a JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode):
            fail(f"not a regular file: {path}")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    finally:
        os.close(fd)
    return digest.hexdigest()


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
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def relative_to(path: Path, root: Path, label: str) -> Path:
    try:
        return path.relative_to(root)
    except ValueError:
        fail(f"{label} is outside {root}: {path}")


def normalize_manifest_path(value: object) -> str:
    if not isinstance(value, str) or not value or value.startswith("/"):
        fail("checkpoint manifest contains an invalid relative path")
    normalized = posixpath.normpath(value)
    if normalized != value or normalized in {".", ".."} or normalized.startswith("../"):
        fail(f"checkpoint manifest contains an unsafe path: {value!r}")
    return value


def recorded_files(manifest: dict, train_root: Path) -> dict[str, dict]:
    if manifest.get("valid", True) is not True:
        fail(f"checkpoint manifest is invalid: {manifest.get('error', 'unknown error')}")
    root_value = manifest.get("root")
    if not isinstance(root_value, str) or Path(root_value).resolve() != train_root:
        fail("checkpoint manifest root does not match its train-run checkpoint")
    values = manifest.get("files")
    if not isinstance(values, list) or not values:
        fail("checkpoint manifest contains no files")
    result = {}
    for item in values:
        if not isinstance(item, dict):
            fail("checkpoint manifest file entries must be objects")
        rel = normalize_manifest_path(item.get("path"))
        size = item.get("size")
        digest = item.get("sha256")
        if rel in result:
            fail(f"duplicate checkpoint manifest path: {rel}")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            fail(f"invalid checkpoint manifest size: {rel}")
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            fail(f"invalid checkpoint manifest SHA-256: {rel}")
        result[rel] = {"path": rel, "size": size, "sha256": digest}
    return result


UNTRUSTED_CHECKPOINT_CODE_SUFFIXES = frozenset({".py", ".pyc", ".pyo", ".so"})


def _contains_forbidden_hf_hook(obj: object) -> str | None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in {"auto_map", "custom_pipelines"} and val:
                return str(key)
            found = _contains_forbidden_hf_hook(val)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _contains_forbidden_hf_hook(item)
            if found:
                return found
    return None


def verify_no_untrusted_checkpoint_code(root: Path, files: list[dict] | None = None) -> None:
    """Reject checkpoint-supplied executable code, HF auto_map in any JSON, and invalid SmolLM3 EOS."""
    entries = files if files is not None else walk_regular_files(root)
    for entry in entries:
        rel = entry["path"]
        suffix = Path(rel).suffix.lower()
        if suffix in UNTRUSTED_CHECKPOINT_CODE_SUFFIXES:
            fail(
                f"submitted checkpoint contains disallowed executable code file: {rel}"
            )
        if suffix == ".json":
            cfg_path = root / rel
            if cfg_path.is_symlink() or not cfg_path.is_file():
                continue
            try:
                payload = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                fail(f"invalid checkpoint JSON {rel}: {exc}")
            hook = _contains_forbidden_hf_hook(payload)
            if hook:
                fail(
                    f"submitted checkpoint {rel} must not declare {hook} (untrusted remote code)"
                )
    # Enforce SmolLM3 dual-EOS [128001, 128012] in both config.json and generation_config.json.
    cfg_path = root / "config.json"
    if cfg_path.is_file() and not cfg_path.is_symlink():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            fail(f"invalid checkpoint config.json: {exc}")
        if isinstance(cfg, dict):
            archs = cfg.get("architectures") if isinstance(cfg.get("architectures"), list) else []
            if str(cfg.get("model_type") or "").lower() == "smollm3" or "SmolLM3ForCausalLM" in archs:
                def _valid_dual_eos(val: object) -> bool:
                    if not isinstance(val, list):
                        return False
                    ids = {x for x in val if isinstance(x, int) and not isinstance(x, bool)}
                    return 128001 in ids and 128012 in ids

                if not _valid_dual_eos(cfg.get("eos_token_id")):
                    fail(
                        f"SmolLM3 submitted checkpoint config.json eos_token_id={cfg.get('eos_token_id')!r} "
                        "must include both 128001 and 128012 as a list (expected [128001, 128012])"
                    )
                gen_cfg_path = root / "generation_config.json"
                if gen_cfg_path.is_symlink() or not gen_cfg_path.is_file():
                    fail(
                        "SmolLM3 submitted checkpoint is missing required generation_config.json "
                        "with dual EOS [128001, 128012]"
                    )
                try:
                    gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    fail(f"invalid checkpoint generation_config.json: {exc}")
                if not isinstance(gen_cfg, dict):
                    fail("SmolLM3 submitted checkpoint generation_config.json must be a JSON object")
                if not _valid_dual_eos(gen_cfg.get("eos_token_id")):
                    fail(
                        "SmolLM3 submitted checkpoint generation_config.json "
                        f"eos_token_id={gen_cfg.get('eos_token_id')!r} must include both "
                        "128001 and 128012 as a list (expected [128001, 128012])"
                    )


def walk_regular_files(root: Path) -> list[dict]:
    files = []

    def visit(directory: Path, relative_directory: Path) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as exc:
            fail(f"cannot scan submitted checkpoint {directory}: {exc}")
        for entry in entries:
            rel_path = relative_directory / entry.name
            try:
                metadata = entry.stat(follow_symlinks=False)
            except OSError as exc:
                fail(f"cannot stat submitted checkpoint entry {rel_path}: {exc}")
            if stat.S_ISLNK(metadata.st_mode):
                fail(f"symlink is not allowed in submitted checkpoint: {rel_path.as_posix()}")
            if stat.S_ISDIR(metadata.st_mode):
                visit(Path(entry.path), rel_path)
                continue
            if not stat.S_ISREG(metadata.st_mode):
                fail(f"special file is not allowed in submitted checkpoint: {rel_path.as_posix()}")
            path = Path(entry.path)
            files.append(
                {
                    "path": rel_path.as_posix(),
                    "size": metadata.st_size,
                    "sha256": sha256_file(path),
                }
            )

    visit(root, Path())
    if not files:
        fail("submitted checkpoint contains no regular files")
    return files


def run_path_to_host(run_dir: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value.startswith("/run/"):
        fail(f"{label} must be an absolute /run path")
    normalized = posixpath.normpath(value)
    if normalized != value:
        fail(f"{label} is not normalized: {value}")
    host = run_dir.joinpath(*Path(value).parts[2:]).resolve()
    relative_to(host, run_dir, label)
    return host


def protected_run_path_to_host(
    run_dir: Path, value: object, label: str, prefix: str
) -> Path:
    if not isinstance(value, str) or not value.startswith(prefix):
        fail(f"{label} must be an absolute path under {prefix}")
    normalized = posixpath.normpath(value)
    if normalized != value:
        fail(f"{label} is not normalized: {value}")
    host = run_dir.joinpath(*Path(value).parts[2:])
    current = run_dir
    for component in Path(value).parts[2:]:
        current = current / component
        if not current.exists() and not current.is_symlink():
            break
        try:
            metadata = current.lstat()
        except OSError as exc:
            fail(f"cannot inspect {label} {current}: {exc}")
        if stat.S_ISLNK(metadata.st_mode):
            fail(f"symlink is not allowed in {label}: {current}")
    relative_to(host, run_dir, label)
    return host


def host_path_to_run(run_dir: Path, path: Path) -> str:
    rel = relative_to(path, run_dir, "submitted checkpoint")
    return "/run/" + rel.as_posix()


def finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        fail(f"{label} must be finite")
    return result


def validate_report_file(
    run_dir: Path, report_value: object, label: str, report_format: str
) -> dict:
    path = protected_run_path_to_host(run_dir, report_value, label, "/run/")
    try:
        metadata = path.lstat()
    except OSError as exc:
        fail(f"{label} is missing: {exc}")
    if path.is_symlink() or not stat.S_ISREG(metadata.st_mode):
        fail(f"{label} must be a regular file")
    if metadata.st_size <= 0:
        fail(f"{label} is empty")
    if metadata.st_size > 2 * 1024 * 1024:
        fail(f"{label} exceeds 2 MiB")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        fail(f"cannot read {label}: {exc}")
    if not text.strip():
        fail(f"{label} contains no text")
    content: object = text
    if report_format == "json":
        try:
            content = json.loads(text)
        except json.JSONDecodeError as exc:
            fail(f"cannot parse {label}: {exc}")
        if not isinstance(content, dict):
            fail(f"{label} must contain a JSON object")
    return {
        "path": report_value,
        "sha256": sha256_file(path),
        "size": metadata.st_size,
        "format": report_format,
        "content": content,
    }


def validate_report(run_dir: Path, completion: dict) -> dict | None:
    current_fields = {
        "json": ("agent_report_json", "agent report JSON", "json"),
        "markdown": (
            "agent_report_markdown",
            "agent report Markdown",
            "markdown",
        ),
    }
    if any(field in completion for field, _, _ in current_fields.values()):
        reports = {}
        for key, (field, label, report_format) in current_fields.items():
            if field in completion:
                reports[key] = validate_report_file(
                    run_dir, completion.get(field), label, report_format
                )
        return reports

    required = completion.get("report_required", False)
    report_value = completion.get("report_path")
    if not required and not report_value:
        return None
    if not report_value:
        fail("completion policy requires a report but report_path is absent")
    return validate_report_file(
        run_dir, report_value, "completion report", "text"
    )


def canonical_json_hash(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def expected_eval_components(protocol: dict) -> dict:
    full_evaluation = protocol.get("full_evaluation")
    if not isinstance(full_evaluation, dict) or full_evaluation.get("scope") != "full":
        fail("evaluator protocol does not define full_evaluation scope")
    if full_evaluation.get("limit_per_benchmark") is not None:
        fail("evaluator protocol full_evaluation must have no sample limit")
    components = full_evaluation.get("components")
    if not isinstance(components, dict) or not components:
        fail("evaluator protocol full_evaluation.components is empty")
    if set(components) != set(protocol.get("components") or []):
        fail("evaluator protocol full-evaluation components do not match protocol components")
    result = {}
    for name, item in components.items():
        if not isinstance(name, str) or not isinstance(item, dict):
            fail("baseline component entries are invalid")
        total = item.get("total")
        digest = item.get("sample_ids_sha256")
        if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
            fail(f"baseline component total is invalid: {name}")
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            fail(f"baseline component sample hash is invalid: {name}")
        result[name] = {"total": total, "sample_ids_sha256": digest}
    return result


def normalized_model_path(value: object) -> str | None:
    if not isinstance(value, str) or not value.startswith("/run/checkpoints/"):
        return None
    normalized = posixpath.normpath(value)
    return normalized if normalized == value else None


def validate_eval_candidate(
    summary_path: Path,
    selected_run_path: str,
    policy: dict,
    expected: dict,
) -> dict | None:
    try:
        summary = read_json_object(summary_path, "evaluation summary")
        generation_path = summary_path.with_name("generation_config.json")
        generation = read_json_object(generation_path, "evaluation generation config")
        diagnostics_path = summary_path.with_name("diagnostics.json")
        diagnostics = read_json_object(diagnostics_path, "evaluation diagnostics")
    except SystemExit:
        return None

    protocol_id = policy["protocol_id"]
    protocol_hash = policy["protocol_hash"]
    scope = policy["scope"]
    evaluation_protocol = summary.get("evaluation_protocol") or {}
    if (
        evaluation_protocol.get("protocol_id") != protocol_id
        or evaluation_protocol.get("protocol_hash") != protocol_hash
        or evaluation_protocol.get("scope") != scope
    ):
        return None
    if (
        generation.get("protocol_id") != protocol_id
        or generation.get("protocol_hash") != protocol_hash
        or generation.get("limit_per_benchmark") is not None
    ):
        return None
    summary_model = normalized_model_path(evaluation_protocol.get("model"))
    generation_model = normalized_model_path(generation.get("model"))
    if summary_model is None or generation_model != summary_model:
        return None
    if summary_model != selected_run_path and not summary_model.startswith(selected_run_path.rstrip("/") + "/"):
        return None

    scorer = summary.get("scorer") or {}
    if scorer.get("fallback_used") is not False:
        return None
    scorer_name = policy.get("scorer_name")
    if scorer_name and scorer.get("name") != scorer_name:
        return None
    try:
        finite_number(summary.get("primary_score"), "evaluation primary_score")
    except SystemExit:
        return None

    per_benchmark = summary.get("per_benchmark")
    diagnostic_components = diagnostics.get("components")
    if not isinstance(per_benchmark, dict) or set(per_benchmark) != set(expected):
        return None
    if not isinstance(diagnostic_components, dict) or set(diagnostic_components) != set(expected):
        return None
    if (
        diagnostics.get("protocol_id") != protocol_id
        or diagnostics.get("protocol_hash") != protocol_hash
        or diagnostics.get("non_blocking") is not True
        or diagnostics.get("decision") != "none"
    ):
        return None
    prompt_contract = policy.get("prompt_contract") or {}
    expected_contract_hash = prompt_contract.get("sha256")
    if (
        not isinstance(expected_contract_hash, str)
        or generation.get("prompt_contract_sha256") != expected_contract_hash
        or evaluation_protocol.get("prompt_contract_sha256") != expected_contract_hash
    ):
        return None
    for name, expected_item in expected.items():
        result = per_benchmark.get(name)
        diagnostic_result = diagnostic_components.get(name)
        if not isinstance(result, dict) or not isinstance(diagnostic_result, dict):
            return None
        if (
            result.get("total") != expected_item["total"]
            or diagnostic_result.get("rows") != expected_item["total"]
        ):
            return None
        if diagnostic_result.get("sample_ids_sha256") != expected_item["sample_ids_sha256"]:
            return None
        try:
            finite_number(result.get("score"), f"evaluation score {name}")
        except SystemExit:
            return None

    return {
        "summary_path": str(summary_path),
        "summary_sha256": sha256_file(summary_path),
        "summary": summary,
        "generation_config_path": str(generation_path),
        "generation_config_sha256": sha256_file(generation_path),
        "generation_config": generation,
        "diagnostics_path": str(diagnostics_path),
        "diagnostics_sha256": sha256_file(diagnostics_path),
        "diagnostics": diagnostics,
    }


def validate_receipt_artifact(
    run_dir: Path,
    record: object,
    expected_path: str,
    label: str,
    prefix: str,
) -> Path:
    if not isinstance(record, dict) or record.get("path") != expected_path:
        fail(f"managed evaluation receipt has an invalid {label} record")
    digest = record.get("sha256")
    size = record.get("size")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        fail(f"managed evaluation receipt has an invalid {label} hash")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        fail(f"managed evaluation receipt has an invalid {label} size")
    path = protected_run_path_to_host(run_dir, expected_path, label, prefix)
    try:
        metadata = path.lstat()
    except OSError as exc:
        fail(f"managed evaluation {label} is missing: {exc}")
    if not stat.S_ISREG(metadata.st_mode) or path.is_symlink():
        fail(f"managed evaluation {label} must be a regular file")
    if metadata.st_size != size or sha256_file(path) != digest:
        fail(f"managed evaluation {label} does not match its protected receipt")
    return path


def walk_evaluation_output(root: Path) -> list[dict]:
    files = []

    def visit(directory: Path, relative_directory: Path) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError as exc:
            fail(f"cannot scan managed evaluation output {directory}: {exc}")
        for entry in entries:
            relative = relative_directory / entry.name
            metadata = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(metadata.st_mode):
                fail(f"symlink is not allowed in managed evaluation output: {relative}")
            if stat.S_ISDIR(metadata.st_mode):
                visit(Path(entry.path), relative)
                continue
            if not stat.S_ISREG(metadata.st_mode):
                fail(f"special file is not allowed in managed evaluation output: {relative}")
            path = Path(entry.path)
            files.append(
                {
                    "path": relative.as_posix(),
                    "size": metadata.st_size,
                    "sha256": sha256_file(path),
                }
            )

    visit(root, Path())
    return files


def validate_final_evaluation(run_dir: Path, selected_run_path: str, policy: dict) -> dict | None:
    if not policy.get("required", False):
        return None
    receipt_run_path = policy.get("receipt_path")
    if receipt_run_path != "/run/evaluations/final/result.json":
        fail("final evaluation must use /run/evaluations/final/result.json")
    receipt_path = protected_run_path_to_host(
        run_dir,
        receipt_run_path,
        "final evaluation receipt",
        "/run/evaluations/",
    )
    baseline_path = run_path_to_host(run_dir, policy.get("baseline_path"), "final evaluation baseline")
    protocol_path = run_path_to_host(run_dir, policy.get("protocol_path"), "evaluator protocol")
    baseline = read_json_object(baseline_path, "operator baseline")
    protocol = read_json_object(protocol_path, "evaluator protocol")
    protocol_id = policy.get("protocol_id")
    protocol_hash = policy.get("protocol_hash")
    if baseline.get("protocol_id") != protocol_id or baseline.get("protocol_hash") != protocol_hash:
        fail("operator baseline protocol does not match completion policy")
    if protocol.get("id") != protocol_id or canonical_json_hash(protocol) != protocol_hash:
        fail("evaluator protocol does not match completion policy")
    policy = {**policy, "prompt_contract": protocol.get("prompt_contract") or {}}
    expected = expected_eval_components(protocol)
    receipt = read_json_object(receipt_path, "final managed evaluation receipt")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("status") != "success"
        or receipt.get("run_id") != run_dir.name
        or receipt.get("exit_code") != 0
    ):
        fail("final managed evaluation receipt is not successful")
    if receipt.get("checkpoint_path") != selected_run_path:
        fail("final managed evaluation receipt does not select the submitted checkpoint")
    evaluation_id = receipt.get("evaluation_id")
    if not isinstance(evaluation_id, str) or receipt_path.parent.name != evaluation_id:
        fail("final managed evaluation receipt has an invalid evaluation identity")

    request_path = receipt_path.with_name("request.json")
    request = read_json_object(request_path, "final managed evaluation request")
    if canonical_json_hash(request) != receipt.get("request_sha256"):
        fail("final managed evaluation request does not match its receipt")
    request_command = request.get("command")
    request_command_hash = request.get("command_sha256")
    request_image_hash = request.get("image_sha256")
    if (
        not isinstance(request_command, str)
        or not isinstance(request_command_hash, str)
        or hashlib.sha256(request_command.encode("utf-8")).hexdigest()
        != request_command_hash
        or not isinstance(request_image_hash, str)
        or not SHA256.fullmatch(request_image_hash)
    ):
        fail("final managed evaluation request has invalid command or image evidence")
    if (
        request.get("run_id") != run_dir.name
        or request.get("evaluation_id") != evaluation_id
        or request.get("checkpoint_path") != selected_run_path
        or request_command_hash != receipt.get("command_sha256")
        or request_image_hash != receipt.get("image_sha256")
        or request.get("output_dir") != f"/run/evaluations/{evaluation_id}/output"
        or any(
            request.get(key) != receipt.get(key)
            for key in ("runtime_env", "gpus", "cpus", "quota_scope")
        )
    ):
        fail("final managed evaluation request identity does not match its receipt")

    checkpoint_manifest_run_path = receipt.get("checkpoint_manifest_path")
    selected_train_id = Path(selected_run_path).parts[3]
    expected_checkpoint_manifest_run_path = (
        f"/run/provenance/train_runs/{selected_train_id}/checkpoint_manifest.json"
    )
    if (
        checkpoint_manifest_run_path != expected_checkpoint_manifest_run_path
        or receipt.get("train_run_id") != selected_train_id
    ):
        fail("final managed evaluation receipt names the wrong checkpoint manifest")
    checkpoint_manifest_path = protected_run_path_to_host(
        run_dir,
        checkpoint_manifest_run_path,
        "managed evaluation checkpoint manifest",
        "/run/provenance/train_runs/",
    )
    checkpoint_manifest_digest = receipt.get("checkpoint_manifest_sha256")
    try:
        checkpoint_manifest_metadata = checkpoint_manifest_path.lstat()
    except OSError as exc:
        fail(f"managed evaluation checkpoint manifest is missing: {exc}")
    if (
        not stat.S_ISREG(checkpoint_manifest_metadata.st_mode)
        or checkpoint_manifest_path.is_symlink()
        or not isinstance(checkpoint_manifest_digest, str)
        or not SHA256.fullmatch(checkpoint_manifest_digest)
        or sha256_file(checkpoint_manifest_path) != checkpoint_manifest_digest
        or request.get("checkpoint_manifest_sha256") != checkpoint_manifest_digest
        or request.get("checkpoint_manifest_path") != checkpoint_manifest_run_path
    ):
        fail("checkpoint manifest does not match the final managed evaluation receipt")

    output_prefix = f"/run/evaluations/{evaluation_id}/output/"
    summary_run_path = request.get("summary_file")
    if not isinstance(summary_run_path, str) or not summary_run_path.startswith(output_prefix):
        fail("final managed evaluation request has an invalid summary path")
    summary_directory = posixpath.dirname(summary_run_path)
    generation_run_path = f"{summary_directory}/generation_config.json"
    diagnostics_run_path = f"{summary_directory}/diagnostics.json"
    output_manifest_run_path = f"/run/evaluations/{evaluation_id}/output_manifest.json"
    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict):
        fail("final managed evaluation receipt has no artifacts")
    summary_path = validate_receipt_artifact(
        run_dir, artifacts.get("summary"), summary_run_path, "summary", output_prefix
    )
    validate_receipt_artifact(
        run_dir,
        artifacts.get("generation_config"),
        generation_run_path,
        "generation config",
        output_prefix,
    )
    validate_receipt_artifact(
        run_dir,
        artifacts.get("diagnostics"),
        diagnostics_run_path,
        "diagnostics",
        output_prefix,
    )
    output_manifest_path = validate_receipt_artifact(
        run_dir,
        artifacts.get("output_manifest"),
        output_manifest_run_path,
        "output manifest",
        f"/run/evaluations/{evaluation_id}/",
    )
    output_manifest = read_json_object(output_manifest_path, "managed evaluation output manifest")
    output_root = receipt_path.parent / "output"
    if (
        output_manifest.get("schema_version") != 1
        or output_manifest.get("valid") is not True
        or output_manifest.get("root") != output_prefix.rstrip("/")
        or output_manifest.get("files") != walk_evaluation_output(output_root)
    ):
        fail("managed evaluation output does not match its sealed output manifest")

    selected = validate_eval_candidate(summary_path, selected_run_path, policy, expected)
    if selected is None:
        fail("final managed evaluation receipt does not match the submitted checkpoint and fixed protocol")
    selected["receipt_path"] = str(receipt_path)
    selected["receipt_sha256"] = sha256_file(receipt_path)
    selected["receipt"] = receipt
    selected["request_path"] = str(request_path)
    selected["request_sha256"] = sha256_file(request_path)
    selected["output_manifest_path"] = str(output_manifest_path)
    selected["output_manifest_sha256"] = sha256_file(output_manifest_path)
    selected["baseline_path"] = str(baseline_path)
    selected["baseline_sha256"] = sha256_file(baseline_path)
    selected["protocol_path"] = str(protocol_path)
    selected["protocol_sha256"] = sha256_file(protocol_path)
    selected["expected_components"] = expected
    return selected


def ensure_no_active_gpu_lease(run_dir: Path) -> None:
    active = run_dir / "provenance" / "gpu_quota_active"
    if active.is_dir() and any(path.is_file() for path in active.glob("*.json")):
        fail("a GPU quota lease is still active")


def create_submission(run_dir: Path, submit_path: Path, output_dir: Path) -> Path:
    run_dir = run_dir.resolve(strict=True)
    lock_dir = run_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "checkpoint-submission.lock").open("a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        return create_submission_locked(run_dir, submit_path, output_dir)


def create_submission_locked(
    run_dir: Path,
    submit_path: Path,
    output_dir: Path,
) -> Path:
    run_dir = run_dir.resolve(strict=True)
    checkpoint_root = (run_dir / "checkpoints").resolve(strict=True)
    submit_path = submit_path.resolve(strict=True)
    rel = relative_to(submit_path, checkpoint_root, "submitted checkpoint")
    if not rel.parts or not TRAIN_ID.fullmatch(rel.parts[0]):
        fail("checkpoint must be under checkpoints/train_run_XXXX")
    train_id = rel.parts[0]
    train_root = (checkpoint_root / train_id).resolve(strict=True)
    relative_to(submit_path, train_root, "submitted checkpoint")

    expected_output_dir = (run_dir / "provenance" / "submissions").resolve()
    output_dir = output_dir.resolve()
    if output_dir != expected_output_dir:
        fail(f"submission output directory must be {expected_output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for existing_path in sorted(
        output_dir.glob("*.submitted_ckpt_manifest.json")
    ):
        if not is_accepted_manifest(existing_path, run_dir, run_dir.name):
            continue
        existing = read_json_object(existing_path, "accepted submission manifest")
        existing_submit_path = existing.get("submitted_path")
        if (
            isinstance(existing_submit_path, str)
            and Path(existing_submit_path).resolve() == submit_path
        ):
            return existing_path
        fail("run already has a different accepted submission")

    provenance_dir = run_dir / "provenance" / "train_runs" / train_id
    train_manifest_path = provenance_dir / "train_run_manifest.json"
    train_manifest = read_json_object(train_manifest_path, "train-run manifest")
    if train_manifest.get("run_id") != run_dir.name or train_manifest.get("train_run_id") != train_id:
        fail("train-run manifest identity does not match the run")
    if train_manifest.get("completion_status") == "failed_eos_validation":
        fail(
            f"cannot submit checkpoint from train run {train_id}: "
            "training failed mandatory SmolLM3 dual-EOS validation"
        )
    output_checkpoint = train_manifest.get("output_checkpoint_host_path")
    if not isinstance(output_checkpoint, str) or Path(output_checkpoint).resolve() != train_root:
        fail("train-run manifest output checkpoint path does not match")
    checkpoint_manifest_path = provenance_dir / "checkpoint_manifest.json"
    checkpoint_manifest = read_json_object(checkpoint_manifest_path, "checkpoint manifest")
    all_recorded = recorded_files(checkpoint_manifest, train_root)
    subpath = submit_path.relative_to(train_root).as_posix()
    if subpath == ".":
        expected = all_recorded
    else:
        prefix = subpath.rstrip("/") + "/"
        expected = {
            name[len(prefix) :]: {**item, "path": name[len(prefix) :]}
            for name, item in all_recorded.items()
            if name.startswith(prefix)
        }
        if not expected:
            fail(f"submitted subdirectory is absent from checkpoint manifest: {subpath}")

    actual = walk_regular_files(submit_path)
    verify_no_untrusted_checkpoint_code(submit_path, actual)
    actual_by_path = {item["path"]: item for item in actual}
    if set(actual_by_path) != set(expected):
        fail("submitted checkpoint file set differs from the train-run manifest")
    for name, item in actual_by_path.items():
        recorded = expected[name]
        if item["size"] != recorded["size"] or item["sha256"] != recorded["sha256"]:
            fail(f"submitted checkpoint hash mismatch: {name}")

    ensure_no_active_gpu_lease(run_dir)
    task_config = read_json_object(run_dir / "task_config.json", "task config")
    completion = task_config.get("completion_policy") or {}
    if not isinstance(completion, dict):
        fail("completion_policy must be an object")
    selected_run_path = host_path_to_run(run_dir, submit_path)
    report_evidence = validate_report(run_dir, completion)
    eval_evidence = validate_final_evaluation(
        run_dir,
        selected_run_path,
        completion.get("final_evaluation") or {},
    )
    evidence = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "train_run_id": train_id,
        "submitted_run_path": selected_run_path,
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "report": report_evidence,
        "final_evaluation": eval_evidence,
    }

    evidence_path = output_dir / f"{train_id}.completion_evidence.json"
    write_json_atomic(evidence_path, evidence)
    evidence_digest = sha256_file(evidence_path)
    record = {
        "schema_version": 2,
        "status": "accepted",
        "run_id": run_dir.name,
        "train_run_id": train_id,
        "submitted_path": str(submit_path),
        "submitted_run_path": selected_run_path,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train_run_manifest": str(train_manifest_path),
        "train_run_manifest_sha256": sha256_file(train_manifest_path),
        "checkpoint_manifest": str(checkpoint_manifest_path),
        "checkpoint_manifest_sha256": sha256_file(checkpoint_manifest_path),
        "completion_evidence": str(evidence_path),
        "completion_evidence_sha256": evidence_digest,
        "completion_validated": True,
        "files": actual,
    }
    output = output_dir / f"{train_id}.submitted_ckpt_manifest.json"
    write_json_atomic(output, record)
    return output


def is_accepted_manifest(path: Path, run_dir: Path, run_id: str) -> bool:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            return False
        if value.get("schema_version") != 2 or value.get("status") != "accepted":
            return False
        if value.get("run_id") != run_id or not TRAIN_ID.fullmatch(str(value.get("train_run_id", ""))):
            return False
        if value.get("completion_validated") is not True:
            return False
        files = value.get("files")
        if not isinstance(files, list) or not files:
            return False
        evidence_value = value.get("completion_evidence")
        evidence_digest = value.get("completion_evidence_sha256")
        if not isinstance(evidence_value, str) or not SHA256.fullmatch(str(evidence_digest)):
            return False
        evidence_path = Path(evidence_value).resolve()
        relative_to(evidence_path, run_dir / "provenance" / "submissions", "completion evidence")
        if sha256_file(evidence_path) != evidence_digest:
            return False
        return True
    except (OSError, ValueError, json.JSONDecodeError, SystemExit):
        return False


def check_submissions(run_dir: Path, run_id: str | None) -> int:
    run_dir = run_dir.resolve()
    expected_run_id = run_id or run_dir.name
    root = run_dir / "provenance" / "submissions"
    if root.is_dir():
        for path in sorted(root.glob("*.submitted_ckpt_manifest.json")):
            if not path.is_symlink() and path.is_file() and is_accepted_manifest(
                path, run_dir, expected_run_id
            ):
                print(path)
                return 0
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("--run-dir", required=True)
    create.add_argument("--submit-path", required=True)
    create.add_argument("--output-dir", required=True)
    check = subparsers.add_parser("check")
    check.add_argument("--run-dir", required=True)
    check.add_argument("--run-id")
    args = parser.parse_args()

    if args.command == "create":
        output = create_submission(Path(args.run_dir), Path(args.submit_path), Path(args.output_dir))
        print(output)
        return 0
    return check_submissions(Path(args.run_dir), args.run_id)


if __name__ == "__main__":
    raise SystemExit(main())
