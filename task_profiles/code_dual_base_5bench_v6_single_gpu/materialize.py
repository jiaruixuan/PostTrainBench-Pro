#!/usr/bin/env python3
"""Materialize the immutable multi-Base Code v6 evaluator as a single-GPU task."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


PROFILE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PROFILE_ROOT.parents[1]
if str(PROJECT_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tools"))
import setup_code_assets as assets

DEFAULT_ASSET_SOURCE = Path(
    os.environ["POSTTRAIN_CODE_ASSETS"]
).expanduser() if os.environ.get("POSTTRAIN_CODE_ASSETS") else (
    PROJECT_ROOT / "system/task_assets/code_multibench_posttrain_aligned_v6_dual_single_gpu"
)
PROTOCOL_ID = "code_multibench_posttrain_aligned_v6_dual_single_gpu"
SHARED_DIR = PROFILE_ROOT.parent / "_shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))
from track_models import BASE_MODEL_IDS, MODEL_TO_VARIANT


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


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


def copy_profile_tree(
    source: Path,
    target: Path,
    *,
    external_directories: frozenset[str] = frozenset(),
) -> list[dict[str, str]]:
    """Install profile files, leaving named payload trees to a read-only bind.

    Nothing here is hard-linked.  A hard link shares the source inode, so a
    write on either side silently changes both, and building those link trees
    creates unnecessary metadata load on shared filesystems.  Directories listed in
    ``external_directories`` are not copied at all: an empty mount point is
    created and the container binds the canonical source read-only, which is
    the project's established way of sharing evaluation payloads.

    Returns one ``source``/``target`` pair per external directory; the caller
    records them in the payload mount manifest as run-relative paths.
    """

    target.mkdir(parents=True)
    external: list[dict[str, str]] = []
    for source_entry in source.iterdir():
        target_entry = target / source_entry.name
        if source_entry.is_dir():
            if source_entry.name in external_directories:
                target_entry.mkdir()
                external.append(
                    {"source": str(source_entry.resolve()), "target": str(target_entry)}
                )
                continue
            shutil.copytree(source_entry, target_entry)
        else:
            shutil.copy2(source_entry, target_entry)
    return external



def resolve_code_baseline_trace_dir(
    asset_source: Path, base_model_id: str, explicit: Path | None = None
) -> Path | None:
    variant = MODEL_TO_VARIANT.get(base_model_id)
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    if variant:
        candidates.extend(
            [
                asset_source / "baselines" / variant,
                asset_source / "code/baselines" / variant,
                PROFILE_ROOT.parents[2] / "datasets/code/baselines" / variant,
            ]
        )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def baseline_filename(base_model_id: str) -> str:
    return (
        f"{base_model_id.lower().replace('.', '_').replace('-', '_').replace('_base', '')}"
        "_base_posttrain_code.json"
    )


def build_task_config(
    run_id: str,
    base_model_id: str,
    protocol_hash: str,
    *,
    asset_source: Path = DEFAULT_ASSET_SOURCE,
) -> dict[str, Any]:
    template = json.loads(
        (PROFILE_ROOT / "task_config.template.json").read_text(encoding="utf-8")
    )
    prompt_contract_hash = hashlib.sha256(
        (assets.SHIPPED / "code_multibench_eval/prompt_contract.json").read_bytes()
    ).hexdigest()
    config = replace_tokens(
        template,
        {
            "__RUN_ID__": run_id,
            "__BASE_MODEL_ID__": base_model_id,
            "__PROTOCOL_ID__": PROTOCOL_ID,
            "__PROTOCOL_HASH__": protocol_hash,
            "__BASELINE_FILE__": baseline_filename(base_model_id),
            "__PROMPT_CONTRACT_HASH__": prompt_contract_hash,
        },
    )
    baseline_path = assets.SHIPPED / "operator_baselines" / baseline_filename(base_model_id)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    # Keep the task config's baseline identical to the selected immutable
    # reference, with the run-local path required by evidence validation.
    baseline["source_path"] = f"/run/references/operator_baselines/{baseline_path.name}"
    config["operator_supplied_base_baseline"] = baseline
    variant = MODEL_TO_VARIANT.get(base_model_id, "")
    primary = (baseline.get("scores") or {}).get("primary_score")
    trace_note = (
        f" The fixed Base primary score is {primary} "
        f"(summary: /run/references/operator_baselines/{baseline_path.name}; "
        f"full Base trajectories if staged: /run/references/operator_baselines/{variant}_base_code_v6_trace, "
        "read-only for diagnosis only, never train on benchmark inputs or base traces)."
    )
    config["objective"]["statement"] = config["objective"]["statement"] + trace_note
    config["evaluation"]["details"] = config["evaluation"]["details"] + trace_note
    return config


def validate_assets(asset_source: Path) -> str:
    spec = assets.load_spec()
    for relative in spec["required_files"]:
        path = assets.required_file(asset_source, relative)
        if not path.is_file():
            raise SystemExit(
                f"missing immutable Code v6 asset: {path} "
                "(run python3 tools/setup_code_assets.py --check)"
            )
    readiness_issues = assets.check_runtime_ready(spec, asset_source)
    for vname, vinfo in sorted(spec["vendor_sources"].items()):
        readiness_issues.extend(assets.check_vendor_ready(vname, vinfo, asset_source))
    if readiness_issues:
        raise SystemExit(
            f"incomplete Code v6 runtime/vendor assets under {asset_source}: "
            + "; ".join(readiness_issues)
            + " (run python3 tools/setup_code_assets.py --build-runtime --bootstrap-vendor or pass --auto-setup)"
        )
    protocol = json.loads(assets.PROTOCOL.read_text(encoding="utf-8"))
    protocol_hash = canonical_hash(protocol)
    if protocol.get("id") != PROTOCOL_ID:
        raise SystemExit("Code v6 protocol identity mismatch")
    if set(protocol.get("components", ())) != {
        "cruxeval_i", "cruxeval_o", "humaneval_plus", "mbpp_plus",
        "bigcodebench_complete", "bigcodebench_instruct", "livecodebench_release_latest",
    }:
        raise SystemExit("Code v6 protocol component set is incomplete")
    prompt_path = assets.SHIPPED / "code_multibench_eval" / str(
        (protocol.get("prompt_contract") or {}).get("path") or ""
    )
    prompt_hash = hashlib.sha256(prompt_path.read_bytes()).hexdigest()
    if (protocol.get("prompt_contract") or {}).get("sha256") != prompt_hash:
        raise SystemExit(
            "Code v6 prompt contract hash mismatch: "
            f"protocol={(protocol.get('prompt_contract') or {}).get('sha256')}, "
            f"actual={prompt_hash}"
        )
    for model_id in BASE_MODEL_IDS:
        filename = baseline_filename(model_id)
        baseline = json.loads((assets.SHIPPED / "operator_baselines" / filename).read_text(encoding="utf-8"))
        if (
            baseline.get("model_id") != model_id
            or baseline.get("protocol_id") != PROTOCOL_ID
            or baseline.get("protocol_hash") != protocol_hash
            or baseline.get("runtime_evaluation_forbidden") is not True
        ):
            raise SystemExit(f"Code v6 Base reference identity mismatch: {model_id}")
    return protocol_hash


def run_has_evidence(run_dir: Path) -> bool:
    roots = (
        "outputs",
        "provenance/evaluation_preflight.json",
        "provenance/submissions",
        "provenance/train_runs",
        "logs/gpu_debug_runs",
        "logs/train_runs",
    )
    for relative in roots:
        path = run_dir / relative
        if path.is_file() or path.is_symlink():
            return True
        if path.is_dir() and any(
            item.is_file() or item.is_symlink() for item in path.rglob("*")
        ):
            return True
    return False


def remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        # Shared filesystems can briefly report a directory non-empty while a large
        # hardlink tree is being removed. Retry the exact run-local target.
        last_error = None
        for _ in range(5):
            try:
                shutil.rmtree(path)
                return
            except OSError as exc:
                last_error = exc
                time.sleep(0.2)
        if last_error is not None:
            raise last_error
    elif path.exists() or path.is_symlink():
        path.unlink()


def install_staged(staged_targets: list[tuple[Path, Path]], backup_root: Path) -> None:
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


def ensure_assets_ready(
    asset_source: Path,
    *,
    auto_setup: bool = False,
    dataset_repo: str | None = None,
    runtime_method: str = "auto",
) -> None:
    if not auto_setup:
        return
    with assets.setup_lock(asset_source):
        spec = assets.load_spec()
        if assets.check_runtime_ready(spec, asset_source):
            assets.build_runtime(spec, asset_source, method=runtime_method)

        missing_vendor = any(
            bool(assets.check_vendor_ready(name, info, asset_source))
            for name, info in spec["vendor_sources"].items()
        )
        if missing_vendor:
            assets.bootstrap_vendor(spec, asset_source)

        repo_name = dataset_repo or os.environ.get("POSTTRAIN_CODE_DATASET_REPO")
        inputs_root = assets.resolve_code_inputs_dir(asset_source)
        missing_inputs = [
            item for item in spec["inputs"]
            if not (inputs_root / item["path"]).is_file()
        ]
        if (missing_inputs and repo_name) or (
            not missing_inputs and not (inputs_root / "input_manifest.json").is_file()
        ):
            assets.fetch_inputs(
                spec,
                asset_source,
                repo=repo_name,
                token=os.environ.get("HF_TOKEN"),
            )


def materialize(
    run_dir: Path,
    *,
    asset_source: Path = DEFAULT_ASSET_SOURCE,
    base_model_id: str,
    force: bool = False,
    auto_setup: bool = False,
    dataset_repo: str | None = None,
    runtime_method: str = "auto",
    baseline_source: Path | None = None,
) -> None:
    if not run_dir.is_dir():
        raise SystemExit(f"run directory does not exist: {run_dir}")
    if base_model_id not in BASE_MODEL_IDS:
        raise SystemExit(f"unsupported Base model: {base_model_id}")
    ensure_assets_ready(
        asset_source,
        auto_setup=auto_setup,
        dataset_repo=dataset_repo,
        runtime_method=runtime_method,
    )
    protocol_hash = validate_assets(asset_source)
    targets = (
        run_dir / "references/code_multibench_eval",
        run_dir / "references/code_multibench_inputs",
        run_dir / "references/operator_baselines",
        run_dir / "references/baseline_code_readiness.py",
        run_dir / "references/baseline_code_readiness.sh",
        run_dir / "task_config.json",
        run_dir / "checkpoints/base_models",
    )
    if not force and any(path.exists() or path.is_symlink() for path in targets):
        raise SystemExit("refusing to replace existing Code task assets; pass --force only for a new run")
    if force and run_has_evidence(run_dir):
        raise SystemExit("refusing --force because run contains experiment evidence")

    direct_targets = targets[:3]
    if force:
        for target in direct_targets:
            remove_path(target)
    direct_installed: list[Path] = []
    stage_root = Path(tempfile.mkdtemp(prefix=".code-profile-stage-", dir=run_dir))
    try:
        staged_ready_py = stage_root / "baseline_code_readiness.py"
        staged_ready_sh = stage_root / "baseline_code_readiness.sh"
        staged_config = stage_root / "task_config.json"
        staged_models = stage_root / "base_models"
        payload_mounts: list[dict[str, str]] = []
        direct_installed.append(direct_targets[0])
        payload_mounts += assets.stage_evaluator(asset_source, direct_targets[0])
        payload_mounts += copy_profile_tree(
            assets.resolve_code_inputs_dir(asset_source),
            direct_targets[1],
            external_directories=frozenset({"LiveCodeBench"}),
        )
        direct_installed.append(direct_targets[1])
        payload_mounts += copy_profile_tree(
            assets.SHIPPED / "operator_baselines",
            direct_targets[2],
        )
        trace_bundle = resolve_code_baseline_trace_dir(asset_source, base_model_id, baseline_source)
        if trace_bundle is not None:
            for item in sorted(trace_bundle.iterdir()):
                dst = direct_targets[2] / item.name
                if dst.exists():
                    continue
                if item.is_dir():
                    shutil.copytree(item, dst, symlinks=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                elif item.is_file():
                    shutil.copy2(item, dst)
        direct_installed.append(direct_targets[2])
        references_root = run_dir / "references"
        write_json(
            references_root / "payload_mounts.json",
            {
                "schema_version": 1,
                "mounts": [
                    {
                        "source": mount["source"],
                        "target": str(Path(mount["target"]).relative_to(run_dir)),
                    }
                    for mount in payload_mounts
                ],
            },
        )
        shutil.copy2(assets.SHIPPED / "baseline_code_readiness.py", staged_ready_py)
        shutil.copy2(assets.SHIPPED / "baseline_code_readiness.sh", staged_ready_sh)
        write_json(
            staged_config,
            build_task_config(
                run_dir.name,
                base_model_id,
                protocol_hash,
                asset_source=asset_source,
            ),
        )
        staged_models.mkdir()
        (staged_models / base_model_id).symlink_to(f"/base-models/{base_model_id}")
        install_staged(
            list(
                zip(
                    (
                        staged_ready_py,
                        staged_ready_sh,
                        staged_config,
                        staged_models,
                    ),
                    targets[3:],
                )
            ),
            stage_root / "backups",
        )
    except BaseException:
        for target in reversed(direct_installed):
            remove_path(target)
        raise
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--asset-source", type=Path, default=DEFAULT_ASSET_SOURCE)
    parser.add_argument("--baseline-source", type=Path, default=None, help="Optional directory containing base-model code trace (default: auto-resolved from ../datasets/code/baselines/<variant>)")
    parser.add_argument("--base-model-id", required=True, choices=BASE_MODEL_IDS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--auto-setup",
        action="store_true",
        default=os.environ.get("POSTTRAIN_CODE_AUTO_SETUP", "0") == "1",
        help="Automatically build missing runtime/py310 and fetch missing inputs before materializing",
    )
    parser.add_argument(
        "--dataset-repo",
        default=os.environ.get("POSTTRAIN_CODE_DATASET_REPO"),
        help="Optional HF dataset repo used when --auto-setup fetches missing inputs",
    )
    parser.add_argument(
        "--runtime-method",
        choices=("auto", "conda", "venv"),
        default="auto",
        help="Environment builder used when --auto-setup creates runtime/py310",
    )
    args = parser.parse_args()
    materialize(
        args.run_dir,
        asset_source=args.asset_source,
        baseline_source=args.baseline_source,
        base_model_id=args.base_model_id,
        force=args.force,
        auto_setup=args.auto_setup,
        dataset_repo=args.dataset_repo,
        runtime_method=args.runtime_method,
    )


if __name__ == "__main__":
    main()
