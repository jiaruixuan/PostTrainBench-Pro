#!/usr/bin/env python3
"""Host readiness check for the independent coding baseline."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any


PROTOCOL_ID = "code_multibench_posttrain_aligned_v6_dual_single_gpu"
PROTOCOL_HASH = "59a08435420c7489fa57760adb160d92c56a9dad57efb57e548e743917a0ce29"
INPUT_DESTINATIONS = (
    "CRUXEval/cruxeval.jsonl",
    "HumanEvalPlus/HumanEvalPlus.jsonl",
    "MBPPPlus/MBPPPlus.jsonl",
    "BigCodeBench/bigcodebench-v0.1.4.jsonl",
    "LiveCodeBench/code_generation_lite/test.jsonl",
    "LiveCodeBench/code_generation_lite/test2.jsonl",
    "LiveCodeBench/code_generation_lite/test3.jsonl",
    "LiveCodeBench/code_generation_lite/test4.jsonl",
    "LiveCodeBench/code_generation_lite/test5.jsonl",
    "LiveCodeBench/code_generation_lite/test6.jsonl",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def require_file(path: Path, *, executable: bool = False) -> None:
    if path.is_symlink() or not path.is_file() or not os.access(path, os.R_OK):
        raise ValueError(f"missing immutable readable file: {path}")
    if executable and not os.access(path, os.X_OK):
        raise ValueError(f"file is not executable: {path}")


def require_runtime_python(path: Path, runtime_root: Path) -> None:
    if not path.is_file() or not os.access(path, os.R_OK | os.X_OK):
        raise ValueError(f"missing evaluator runtime Python: {path}")
    try:
        path.resolve(strict=True).relative_to(runtime_root.resolve(strict=True))
    except ValueError as exc:
        raise ValueError("evaluator runtime Python escapes its runtime root") from exc


def _resolve_payload_mounts(references: Path) -> dict[str, Path]:
    """Map run-relative targets in payload_mounts.json to host paths when checked on the host."""
    manifest_path = references / "payload_mounts.json"
    if not manifest_path.is_file():
        return {}
    try:
        payload = read_object(manifest_path)
    except Exception:
        return {}
    resolved: dict[str, Path] = {}
    for item in payload.get("mounts") or []:
        if not isinstance(item, dict):
            continue
        source = item.get("source")
        target = item.get("target")
        if isinstance(source, str) and isinstance(target, str):
            rel = target.lstrip("/")
            if rel.startswith("references/"):
                rel = rel.removeprefix("references/")
            src_path = Path(source).resolve()
            if src_path.is_dir():
                resolved[rel] = src_path
    return resolved


def _dir_non_empty(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def check() -> dict[str, Any]:
    references = Path(os.environ["POSTTRAIN_REFERENCES"]).resolve()
    task_config_path = Path(os.environ["POSTTRAIN_TASK_CONFIG"]).resolve()
    evaluation_script = Path(os.environ["POSTTRAIN_EVALUATION_SCRIPT"]).resolve()
    payload_map = _resolve_payload_mounts(references)
    inputs = references / "code_multibench_inputs"
    evaluator = references / "code_multibench_eval"
    protocol_path = evaluator / "protocol.json"
    manifest_path = evaluator / "bundle_manifest.json"
    runtime_receipt_path = evaluator / "runtime_install_receipt.json"
    input_receipt_path = inputs / "input_manifest.json"
    runtime_base = evaluator / "runtime"
    if not _dir_non_empty(runtime_base) and "code_multibench_eval/runtime" in payload_map:
        runtime_base = payload_map["code_multibench_eval/runtime"]
    runtime_root = runtime_base / "py310"
    runtime_python = runtime_root / "bin/python"
    vendor_root = evaluator / "vendor"
    if not _dir_non_empty(vendor_root) and "code_multibench_eval/vendor" in payload_map:
        vendor_root = payload_map["code_multibench_eval/vendor"]
    lcb_root = inputs / "LiveCodeBench"
    if not _dir_non_empty(lcb_root) and "code_multibench_inputs/LiveCodeBench" in payload_map:
        lcb_root = payload_map["code_multibench_inputs/LiveCodeBench"]

    config = read_object(task_config_path)
    candidate_policy = config.get("candidate_policy")
    baseline_container = (
        candidate_policy.get("operator_baseline_path")
        if isinstance(candidate_policy, dict)
        else None
    )
    baseline_prefix = "/run/references/"
    if (
        not isinstance(baseline_container, str)
        or not baseline_container.startswith(baseline_prefix)
        or ".." in Path(baseline_container.removeprefix(baseline_prefix)).parts
    ):
        raise ValueError("task config does not select a safe operator baseline")
    baseline_path = references / baseline_container.removeprefix(baseline_prefix)

    required = (
        task_config_path,
        evaluation_script,
        baseline_path,
        protocol_path,
        manifest_path,
        runtime_receipt_path,
        input_receipt_path,
        evaluator / "eval.sh",
        evaluator / "prompt_contract.json",
        evaluator / "posttrain_aligned/generate_posttrain_aligned.sh",
        evaluator / "posttrain_aligned/score_posttrain_aligned.sh",
    )
    for path in required:
        require_file(path)
    require_runtime_python(runtime_python, runtime_root)
    if evaluation_script != (evaluator / "eval.sh").resolve():
        raise ValueError("task evaluation script is not the fixed evaluator")

    protocol = read_object(protocol_path)
    manifest = read_object(manifest_path)
    baseline = read_object(baseline_path)
    input_receipt = read_object(input_receipt_path)
    runtime_receipt = read_object(runtime_receipt_path)

    if any(
        name in config
        for name in ("agent_system", "historical_evidence", "prior_run_context")
    ):
        raise ValueError("independent baseline contains prior or framework context")
    if protocol.get("id") != PROTOCOL_ID or canonical_hash(protocol) != PROTOCOL_HASH:
        raise ValueError("evaluator protocol identity mismatch")
    if (
        manifest.get("bundle_id") != PROTOCOL_ID
        or baseline.get("protocol_id") != PROTOCOL_ID
        or baseline.get("protocol_hash") != PROTOCOL_HASH
        or baseline.get("runtime_evaluation_forbidden") is not True
        or baseline.get("model_id") != (config.get("base_model") or {}).get("id")
    ):
        raise ValueError("evaluator or immutable Base identity mismatch")
    resource_policy = config.get("resource_policy") or {}
    budget = resource_policy.get("max_gpu_hours")
    budget_ok = (budget == 32.0) or (
        resource_policy.get("budget_override") is True
        and isinstance(budget, (int, float))
        and not isinstance(budget, bool)
        and budget > 0
    )
    if (
        not budget_ok
        or resource_policy.get("max_gpus") != 1
        or (config.get("evaluation") or {}).get(
            "require_preflight_before_training"
        )
        is not True
    ):
        raise ValueError("baseline resource or readiness policy mismatch")

    receipt_files = {
        item.get("destination"): item
        for item in input_receipt.get("files") or []
        if isinstance(item, dict)
    }
    if input_receipt.get("verified") is not True or set(receipt_files) != set(
        INPUT_DESTINATIONS
    ):
        raise ValueError("benchmark input receipt is incomplete")
    for relative in INPUT_DESTINATIONS:
        if relative.startswith("LiveCodeBench/"):
            path = lcb_root / relative.removeprefix("LiveCodeBench/")
        else:
            path = inputs / relative
        require_file(path)
        entry = receipt_files[relative]
        if path.stat().st_size != entry.get("size"):
            raise ValueError(f"benchmark input size changed: {relative}")
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError(f"benchmark input receipt missing valid sha256: {relative}")
        if sha256(path) != expected_sha:
            raise ValueError(f"benchmark input sha256 mismatch: {relative}")

    if (
        runtime_receipt.get("delivery") != "copied_snapshot"
        or sha256(runtime_python) != runtime_receipt.get("python_sha256")
    ):
        raise ValueError("evaluator runtime snapshot identity mismatch")

    implementation = {
        "generate_bigcodebench_vllm.py": evaluator
        / "posttrain_aligned/scripts/generate_bigcodebench_vllm.py",
        "generate_cruxeval_vllm.py": evaluator
        / "posttrain_aligned/scripts/generate_cruxeval_vllm.py",
        "generate_evalplus_vllm.py": evaluator
        / "posttrain_aligned/scripts/generate_evalplus_vllm.py",
        "generate_livecodebench_vllm.py": evaluator
        / "posttrain_aligned/scripts/generate_livecodebench_vllm.py",
        "score_posttrain_aligned.sh": evaluator
        / "posttrain_aligned/score_posttrain_aligned.sh",
    }
    for name, path in implementation.items():
        require_file(path)
        if sha256(path) != (protocol.get("implementation") or {}).get(name):
            raise ValueError(f"evaluator implementation hash mismatch: {name}")

    scorers = {
        "cruxeval": vendor_root / "cruxeval/scripts/evaluate_cruxeval.py",
        "evalplus": vendor_root
        / "evalplus/scripts/summarize_evalplus_results.py",
        "bigcodebench": vendor_root
        / "bigcodebench/scripts/evaluate_bigcodebench_local.py",
        "livecodebench": vendor_root
        / "livecodebench/scripts/evaluate_livecodebench_local.py",
    }
    for name, path in scorers.items():
        require_file(path)
        expected = (manifest.get("sources") or {}).get(name, {}).get(
            "scorer_sha256"
        )
        if sha256(path) != expected:
            raise ValueError(f"official scorer hash mismatch: {name}")

    # On the host, nested read-only payload mounts are empty directories inside
    # the run tree; resolve each vendor payload individually from payload_mounts.json.
    def _vendor_payload_path(rel_payload: str) -> Path:
        local = vendor_root / rel_payload
        if _dir_non_empty(local):
            return local
        mounted = payload_map.get(f"code_multibench_eval/vendor/{rel_payload}")
        if mounted is not None and _dir_non_empty(mounted):
            return mounted
        return local

    cruxeval_eval_dir = _vendor_payload_path("cruxeval/official_cruxeval") / "evaluation"
    evalplus_vendor_dir = _vendor_payload_path("evalplus/_vendor")
    bigcodebench_dir = _vendor_payload_path("bigcodebench/official_bigcodebench")
    livecodebench_dir = _vendor_payload_path("livecodebench/official_livecodebench")

    import_code = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import utils_general
sys.path.insert(0, str(Path(sys.argv[2]).resolve()))
import evalplus
sys.path.insert(0, str(Path(sys.argv[3]).resolve()))
from bigcodebench import eval as bigcodebench_eval
sys.path.insert(0, str(Path(sys.argv[4]).resolve()))
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
"""
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{runtime_root / 'bin'}:{environment.get('PATH', '')}",
            "LD_LIBRARY_PATH": (
                f"{runtime_root / 'lib'}"
                + (
                    f":{environment['LD_LIBRARY_PATH']}"
                    if environment.get("LD_LIBRARY_PATH")
                    else ""
                )
            ),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    subprocess.run(
        [
            str(runtime_python),
            "-c",
            import_code,
            str(cruxeval_eval_dir),
            str(evalplus_vendor_dir),
            str(bigcodebench_dir),
            str(livecodebench_dir),
        ],
        check=True,
        env=environment,
        timeout=120,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {
        "schema_version": 1,
        "status": "ready",
        "run_kind": "code_v6_single_gpu",
        "protocol_id": PROTOCOL_ID,
        "protocol_hash": PROTOCOL_HASH,
        "benchmark_input_count": len(INPUT_DESTINATIONS),
        "runtime_python_sha256": runtime_receipt["python_sha256"],
        "prior_context": "none",
    }


def main() -> int:
    report_path = Path(os.environ["POSTTRAIN_EVAL_PREFLIGHT_REPORT"])
    try:
        report = check()
    except Exception as exc:
        report = {
            "schema_version": 1,
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 1
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
