#!/usr/bin/env python3
"""Materialize the composable Joint v2 track (Math 32k + Code v6 + Tool-use)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import sys
from pathlib import Path
from typing import Any

PROFILE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROFILE_ROOT.parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))
import setup_code_assets as assets
if str(PROFILE_ROOT) not in sys.path:
    sys.path.insert(0, str(PROFILE_ROOT))
import joint_baseline as bundles

RELEASE_MANIFEST = REPO_ROOT / "datasets/manifest.json"

SHARED_DIR = REPO_ROOT / "task_profiles" / "_shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))
from math_protocol import IMPLEMENTATIONS as MATH_IMPLEMENTATIONS

SHARED_REFS = SHARED_DIR / "references"
MATH_PROFILE = REPO_ROOT / "task_profiles" / "math_5bench_32k_v1"
CODE_PROFILE = REPO_ROOT / "task_profiles" / "code_dual_base_5bench_v6_single_gpu"
TOOLUSE_PROFILE = REPO_ROOT / "task_profiles" / "tooluse_bfcl_tau_v1"

PROTOCOL_ID = "joint_qwen3_4b_math_code_tooluse_v2"
SUPPORTED_BASE_MODELS = ("Qwen3-4B-Base",)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_unit_score(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemExit(f"invalid {label}: expected numeric score in [0, 1], got {value!r}")
    score = float(value)
    if not math.isfinite(score) or not (0.0 <= score <= 1.0):
        raise SystemExit(f"invalid {label}: expected finite score in [0, 1], got {score!r}")
    return score


def _copy_dir(src: Path, dst: Path, *, skip_subdirs: frozenset[str] = frozenset()) -> list[dict[str, str]]:
    dst.mkdir(parents=True, exist_ok=True)
    external: list[dict[str, str]] = []
    for entry in sorted(src.iterdir()):
        if entry.name in {"__pycache__"} or entry.name.endswith(".pyc"):
            continue
        target = dst / entry.name
        if entry.is_dir():
            if entry.name in skip_subdirs:
                target.mkdir(parents=True, exist_ok=True)
                external.append({"source": str(entry.resolve()), "target": str(target)})
                continue
            shutil.copytree(
                entry,
                target,
                dirs_exist_ok=True,
                symlinks=False,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        else:
            shutil.copy2(entry, target)
    return external


def _resolve_datasets_root(
    *,
    datasets_root: Path | None,
    math_benchmark_source: Path,
    code_asset_source: Path,
    tooluse_asset_source: Path,
) -> Path | None:
    if datasets_root is not None:
        return datasets_root.expanduser().resolve()
    env_root = os.environ.get("POSTTRAIN_DATASETS_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    candidates: list[Path] = []
    # Infer from .../datasets/math/data if applicable
    m_res = math_benchmark_source.expanduser().resolve()
    if m_res.name == "data" and m_res.parent.name == "math":
        candidates.append(m_res.parent.parent)
    for base in (code_asset_source.expanduser().resolve(), tooluse_asset_source.expanduser().resolve()):
        if base.name in ("code", "tooluse"):
            candidates.append(base.parent)
        candidates.append(base)
    candidates.append((REPO_ROOT.parent / "datasets").resolve())
    for cand in candidates:
        if all(
            (cand / rel).is_dir()
            for rel in (
                "math/baselines/qwen3_4b",
                "code/baselines/qwen3_4b",
                "tooluse/baselines/qwen3_4b",
            )
        ):
            return cand
    return None


def _load_joint_preflight_module():
    import importlib.util

    pf_path = PROFILE_ROOT / "references" / "joint_eval" / "preflight.py"
    spec = importlib.util.spec_from_file_location("_joint_preflight_verify", pf_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load joint preflight verifier: {pf_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _install_release_joint_baseline(
    *,
    datasets_root: Path,
    ob_dir: Path,
    base_model_id: str,
) -> tuple[dict[str, Any], list[str]]:
    """Assemble trajectory-backed Joint baseline and install all 4 Base trace trees.

    Reads ONLY the trajectory-backed per-domain release baselines under
    ``datasets/{math,code,tooluse}/baselines/qwen3_4b/`` (never the shipped
    Code readiness baseline JSON, which is a different sample).
    """
    ob_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ob_dir) as tmp:
        stage = Path(tmp)
        try:
            bundles.copy_bundles(datasets_root, stage, RELEASE_MANIFEST)
            bundles.assemble(stage, assets.SHIPPED / "operator_baselines" / bundles.CODE_FILE)
        except (OSError, ValueError, KeyError) as exc:
            raise SystemExit(f"invalid Joint release bundle: {exc}") from exc
        # Keep only verified files. Never reread the external tree after hashing.
        for name in (*bundles.SUMMARIES.values(), *bundles.TRACES.values(), bundles.CODE_FILE):
            (stage / name).replace(ob_dir / name)
    math_json, code_json, tool_json = (ob_dir / bundles.SUMMARIES[k] for k in bundles.DOMAINS)
    math_trace_src, code_trace_src, bfcl_trace_src, tau_trace_src = (
        ob_dir / bundles.TRACES[k] for k in ("math", "code", "bfcl", "tau")
    )

    math_data = json.loads(math_json.read_text(encoding="utf-8"))
    code_data = json.loads(code_json.read_text(encoding="utf-8"))
    tool_data = json.loads(tool_json.read_text(encoding="utf-8"))

    math_score = _finite_unit_score(math_data.get("primary_score"), "Math baseline primary_score")
    code_scores = code_data.get("scores") if isinstance(code_data.get("scores"), dict) else {}
    code_score = _finite_unit_score(code_scores.get("primary_score"), "Code baseline scores.primary_score")
    tool_score = _finite_unit_score(tool_data.get("primary_score"), "Tool-use baseline primary_score")
    primary_score = (math_score + code_score + tool_score) / 3.0

    ob_dir.mkdir(parents=True, exist_ok=True)
    trace_install_map = {
        "math": (math_trace_src, ob_dir / "math_base_trace", "/run/references/operator_baselines/math_base_trace"),
        "code": (code_trace_src, ob_dir / "code_base_trace", "/run/references/operator_baselines/code_base_trace"),
        "bfcl": (bfcl_trace_src, ob_dir / "bfcl_base_trace", "/run/references/operator_baselines/bfcl_base_trace"),
        "tau": (tau_trace_src, ob_dir / "tau_base_trace", "/run/references/operator_baselines/tau_base_trace"),
    }
    for _key, (src_dir, dst_dir, _container_path) in trace_install_map.items():
        if src_dir != dst_dir:
            src_dir.rename(dst_dir)

    # Independently recompute all three domain scores from the staged trajectories
    # and hash every verified trace artifact into trace_manifest_sha256.
    pf = _load_joint_preflight_module()
    try:
        math_re, math_files = pf.recompute_math_trace_score(ob_dir / "math_base_trace")
        code_re, code_files = pf.recompute_code_trace_score(ob_dir / "code_base_trace", ob_dir.parent)
        bfcl_re, bfcl_files = pf.recompute_bfcl_trace_score(ob_dir / "bfcl_base_trace", ob_dir.parent)
        tau_re, tau_files = pf.recompute_tau_trace_score(ob_dir / "tau_base_trace", ob_dir.parent)
    except ValueError as exc:
        raise SystemExit(f"Joint trajectory-backed baseline verification failed: {exc}") from exc

    tool_re = (bfcl_re + tau_re) / 2.0
    for domain_name, reported, recomputed in (
        ("math", math_score, math_re),
        ("code", code_score, code_re),
        ("tooluse", tool_score, tool_re),
    ):
        if not math.isclose(reported, recomputed, rel_tol=1e-5, abs_tol=1e-5):
            raise SystemExit(
                f"Joint baseline {domain_name} summary score ({reported}) disagrees with "
                f"recomputed trajectory score ({recomputed})"
            )

    tool_components = tool_data.get("component_scores") if isinstance(tool_data.get("component_scores"), dict) else {}
    if "bfcl" in tool_components:
        rep_bfcl = _finite_unit_score(tool_components["bfcl"], "Tool-use component bfcl")
        if not math.isclose(rep_bfcl, bfcl_re, rel_tol=1e-5, abs_tol=1e-5):
            raise SystemExit(f"Joint baseline BFCL summary ({rep_bfcl}) disagrees with trace ({bfcl_re})")
    if "tau" in tool_components:
        rep_tau = _finite_unit_score(tool_components["tau"], "Tool-use component tau")
        if not math.isclose(rep_tau, tau_re, rel_tol=1e-5, abs_tol=1e-5):
            raise SystemExit(f"Joint baseline Tau summary ({rep_tau}) disagrees with trace ({tau_re})")

    attested_trace_files = [f"operator_baselines/{n}" for n in (*bundles.SUMMARIES.values(), bundles.CODE_FILE)]
    trace_manifest_sha256: dict[str, str] = {}
    refs_root = ob_dir.parent
    for trace_file in (*math_files, *code_files, *bfcl_files, *tau_files):
        if trace_file.is_symlink() or not trace_file.is_file():
            raise SystemExit(f"required Joint baseline trace artifact missing or symlink: {trace_file}")
        rel = trace_file.relative_to(refs_root).as_posix()
        trace_manifest_sha256[rel] = _sha256_file(trace_file)
        attested_trace_files.append(rel)

    joint_baseline_obj: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "model_id": base_model_id,
        "protocol_complete": True,
        "runtime_evaluation_forbidden": True,
        "baseline_kind": "trajectory_backed_release_reference",
        "aggregation": "equal_weight_mean(math, code, tooluse)",
        "domain_scores": {
            "math": math_score,
            "code": code_score,
            "tooluse": tool_score,
        },
        "tooluse_component_scores": {
            "bfcl": bfcl_re,
            "tau": tau_re,
        },
        "primary_score": primary_score,
        "component_sources": {
            "math": {
                "filename": math_json.name,
                "sha256": _sha256_file(math_json),
                "protocol_id": math_data.get("protocol_id"),
                "protocol_hash": math_data.get("protocol_hash"),
                "same_protocol_control": math_data.get("same_protocol_control"),
                "source_run_id": math_data.get("source_run_id"),
            },
            "code": {
                "filename": code_json.name,
                "sha256": _sha256_file(code_json),
                "protocol_id": code_data.get("protocol_id"),
                "protocol_hash": code_data.get("protocol_hash"),
            },
            "tooluse": {
                "filename": tool_json.name,
                "sha256": _sha256_file(tool_json),
                "same_protocol_control": tool_data.get("same_protocol_control"),
                "source_run_ids": tool_data.get("source_run_ids"),
            },
        },
        "trace_paths": {
            key: container_path for key, (_s, _d, container_path) in trace_install_map.items()
        },
        "trace_manifest_sha256": trace_manifest_sha256,
        "provenance_note": (
            "Auto-assembled from the trajectory-backed Qwen3-4B-Base release references "
            "(Math 32k, Code v6 trajectory-backed baseline, Tool-use BFCL+Tau). "
            "The dated Tau simulator snapshot was not independently verified. "
            "Distinct from historical pre-release single-seed reference 31.85%."
        ),
    }
    (ob_dir / "joint_base.json").write_text(
        json.dumps(joint_baseline_obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return joint_baseline_obj, attested_trace_files


def _validate_explicit_joint_baseline(path: Path, refs: Path) -> tuple[dict[str, Any], list[str]]:
    if not path.is_file() or path.is_symlink():
        raise SystemExit(f"missing --joint-baseline file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"invalid --joint-baseline JSON object: {path}")
    if data.get("protocol_complete") is not True:
        raise SystemExit(f"--joint-baseline must set protocol_complete=true: {path}")
    if data.get("protocol_id") != PROTOCOL_ID:
        raise SystemExit(
            f"--joint-baseline protocol_id mismatch: {data.get('protocol_id')!r} != {PROTOCOL_ID!r}"
        )
    if data.get("model_id") != "Qwen3-4B-Base":
        raise SystemExit(
            f"--joint-baseline model_id mismatch: {data.get('model_id')!r} != 'Qwen3-4B-Base'"
        )
    ds = data.get("domain_scores")
    if not isinstance(ds, dict) or set(ds.keys()) != {"math", "code", "tooluse"}:
        raise SystemExit(f"--joint-baseline must declare domain_scores for math, code, tooluse: {path}")
    scores = {k: _finite_unit_score(ds[k], f"joint_baseline.domain_scores.{k}") for k in ("math", "code", "tooluse")}
    expected_primary = sum(scores.values()) / 3.0
    if "primary_score" in data and data["primary_score"] is not None:
        declared = _finite_unit_score(data["primary_score"], "joint_baseline.primary_score")
        if not math.isclose(declared, expected_primary, rel_tol=1e-6, abs_tol=1e-6):
            raise SystemExit(
                f"--joint-baseline primary_score mismatch: declared={declared}, mean={expected_primary}"
            )
    else:
        data = dict(data)
        data["primary_score"] = expected_primary
    # Require trajectory-backed evidence (trace_paths + trace_manifest_sha256) on all
    # protocol_complete=true Joint baselines so summary-only numbers cannot bypass verification.
    staged = refs / "operator_baselines" / "joint_base.json"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pf = _load_joint_preflight_module()
    try:
        pf._validate_joint_baseline(refs, staged)
    except ValueError as exc:
        staged.unlink(missing_ok=True)
        raise SystemExit(f"--joint-baseline trajectory validation failed: {exc}") from exc
    trace_hashes = data.get("trace_manifest_sha256")
    attested = sorted(trace_hashes.keys()) if isinstance(trace_hashes, dict) else []
    return data, attested


def materialize(
    run_dir: Path,
    *,
    math_benchmark_source: Path,
    code_asset_source: Path,
    tooluse_asset_source: Path,
    base_model_id: str = "Qwen3-4B-Base",
    joint_baseline: Path | None = None,
    datasets_root: Path | None = None,
) -> Path:
    run_dir = run_dir.resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"run directory does not exist: {run_dir}")
    if base_model_id not in SUPPORTED_BASE_MODELS:
        raise SystemExit(
            f"Joint v2 currently supports only {', '.join(SUPPORTED_BASE_MODELS)} "
            f"(got {base_model_id!r})"
        )

    if not math_benchmark_source.is_dir():
        raise SystemExit(f"missing Math benchmark source directory: {math_benchmark_source}")
    code_spec = assets.load_spec()
    code_readiness_issues = assets.check_runtime_ready(code_spec, code_asset_source)
    for vname, vinfo in sorted(code_spec["vendor_sources"].items()):
        code_readiness_issues.extend(assets.check_vendor_ready(vname, vinfo, code_asset_source))
    if code_readiness_issues:
        raise SystemExit(
            f"incomplete Code v6 runtime/vendor assets under {code_asset_source}: "
            + "; ".join(code_readiness_issues)
            + " (run python3 tools/setup_code_assets.py --build-runtime --bootstrap-vendor)"
        )
    code_inputs_dir = assets.resolve_code_inputs_dir(code_asset_source)
    if not code_inputs_dir.is_dir():
        raise SystemExit(
            f"missing Code v6 inputs directory: {code_inputs_dir} "
            "(run python3 tools/setup_code_assets.py --print-plan)"
        )

    refs = run_dir / "references"
    refs.mkdir(parents=True, exist_ok=True)

    # 1. Stage Joint orchestrator & aggregator
    _copy_dir(PROFILE_ROOT / "references" / "joint_eval", refs / "joint_eval")

    # 2. Stage Math 32k evaluator + data (recomputing implementation hashes like standalone Math)
    math_eval_dst = refs / "math_5bench_eval"
    _copy_dir(SHARED_REFS / "math_5bench_eval", math_eval_dst)
    shutil.copy2(
        MATH_PROFILE / "protocols" / "qwen3_4b" / "prompt_contract.json",
        math_eval_dst / "prompt_contract.json",
    )
    math_proto = json.loads(
        (MATH_PROFILE / "protocols" / "qwen3_4b" / "protocol.json").read_text(encoding="utf-8")
    )
    math_proto["implementation"] = {
        name: _sha256_file(math_eval_dst / name) for name in sorted(MATH_IMPLEMENTATIONS)
    }
    (math_eval_dst / "protocol.json").write_text(
        json.dumps(math_proto, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _copy_dir(math_benchmark_source, refs / "math" / "data")

    # 3. Stage Code v6 evaluator + read-only payload mounts (no copying huge runtime/vendor/LiveCodeBench)
    payload_mounts = assets.stage_evaluator(code_asset_source, refs / "code_multibench_eval")
    payload_mounts += _copy_dir(
        code_inputs_dir,
        refs / "code_multibench_inputs",
        skip_subdirs=frozenset({"LiveCodeBench"}),
    )
    _copy_dir(assets.SHIPPED / "operator_baselines", refs / "operator_baselines")
    shutil.copy2(assets.SHIPPED / "baseline_code_readiness.py", refs / "joint_eval" / "code_readiness.py")

    (refs / "payload_mounts.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "mounts": [
                    {
                        "source": item["source"],
                        "target": str(Path(item["target"]).relative_to(run_dir)),
                    }
                    for item in payload_mounts
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # 4. Stage Tool-use (BFCL + Tau) evaluator & encoder
    for sub in sorted((TOOLUSE_PROFILE / "references").iterdir()):
        if sub.is_dir():
            _copy_dir(sub, refs / sub.name)
    _copy_dir(SHARED_REFS / "eval_tooluse_four_gpu", refs / "eval_tooluse")
    for sub in ("simulations", "voice"):
        (refs / "tau_data" / sub).mkdir(parents=True, exist_ok=True)
    enc_candidates = [
        tooluse_asset_source / "cache" / "models" / "all-MiniLM-L6-v2",
        tooluse_asset_source / "tooluse" / "cache" / "models" / "all-MiniLM-L6-v2",
        tooluse_asset_source.parent / "tooluse" / "cache" / "models" / "all-MiniLM-L6-v2",
    ]
    if datasets_root is not None:
        enc_candidates.append(datasets_root / "tooluse" / "cache" / "models" / "all-MiniLM-L6-v2")
    env_enc = os.environ.get("POSTTRAIN_BFCL_ENCODER_PATH", "").strip()
    if env_enc:
        enc_candidates.append(Path(env_enc).expanduser())
    enc_src = next((cand for cand in enc_candidates if cand.is_dir()), None)
    if enc_src is not None:
        _copy_dir(enc_src, refs / "bfcl_encoder" / "all-MiniLM-L6-v2")
        _copy_dir(enc_src, run_dir / "cache" / "models" / "all-MiniLM-L6-v2")

    # 5. Joint Base reference + trajectory bundles
    ob_dir = refs / "operator_baselines"
    ob_dir.mkdir(parents=True, exist_ok=True)
    joint_baseline_obj: dict[str, Any] | None = None
    attested_trace_files: list[str] = []
    if joint_baseline is not None:
        # Explicit override: require trajectory-backed validation (never accept summary-only claims).
        joint_baseline_obj, attested_trace_files = _validate_explicit_joint_baseline(joint_baseline, refs)
    else:
        resolved_ds = _resolve_datasets_root(
            datasets_root=datasets_root,
            math_benchmark_source=math_benchmark_source,
            code_asset_source=code_asset_source,
            tooluse_asset_source=tooluse_asset_source,
        )
        if resolved_ds is None:
            raise SystemExit(
                "Joint v2 materialization requires either --joint-baseline or a complete "
                "3-domain --datasets-root containing math/code/tooluse Qwen3-4B baseline bundles "
                "(runtime Base evaluation is forbidden)."
            )
        joint_baseline_obj, attested_trace_files = _install_release_joint_baseline(
            datasets_root=resolved_ds,
            ob_dir=ob_dir,
            base_model_id=base_model_id,
        )

    # 6. Synthesize domain sub-configs so math_5bench_eval/eval_math.py and code_readiness.py validate cleanly
    math_proto_path = math_eval_dst / "protocol.json"
    math_proto_hash = _sha256_file(math_proto_path)
    math_task_cfg = {
        "run_id": run_dir.name,
        "base_model": {
            "id": base_model_id,
            "container_path": f"/checkpoints/base_models/{base_model_id}",
            "runtime_evaluation_forbidden": True,
        },
        "candidate_policy": {
            "protocol_id": math_proto["id"],
            "protocol_hash": math_proto_hash,
            "runtime_base_evaluation_forbidden": True,
        },
        "evaluation": {
            "protocol_id": math_proto["id"],
            "protocol_hash": math_proto_hash,
            "script": "/run/references/math_5bench_eval/eval.sh",
            "preflight_script": "/run/references/math_5bench_eval/preflight.sh",
            "require_preflight_before_training": True,
        },
        "completion_policy": {
            "final_operator_evaluation": {
                "outside_agent_quota": True,
                "protocol_id": math_proto["id"],
                "protocol_hash": math_proto_hash,
                "scope": "full",
            }
        },
    }
    (refs / "joint_eval" / "math_task_config.json").write_text(
        json.dumps(math_task_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    code_proto_path = refs / "code_multibench_eval" / "protocol.json"
    code_prompt_path = refs / "code_multibench_eval" / "prompt_contract.json"
    code_hash = ""
    code_prompt_hash = ""
    if code_proto_path.is_file():
        code_proto = json.loads(code_proto_path.read_text(encoding="utf-8"))
        code_hash = hashlib.sha256(
            json.dumps(code_proto, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    if code_prompt_path.is_file():
        code_prompt_hash = _sha256_file(code_prompt_path)

    code_task_cfg = {
        "run_id": run_dir.name,
        "base_model": {
            "id": base_model_id,
            "container_path": f"/checkpoints/base_models/{base_model_id}",
            "runtime_evaluation_forbidden": True,
        },
        "candidate_policy": {
            "operator_baseline_path": "/run/references/operator_baselines/qwen3_4b_base_posttrain_code.json",
            "protocol_id": "code_multibench_posttrain_aligned_v6_dual_single_gpu",
            "protocol_hash": code_hash,
            "runtime_base_evaluation_forbidden": True,
        },
        "evaluation": {
            "protocol_id": "code_multibench_posttrain_aligned_v6_dual_single_gpu",
            "protocol_hash": code_hash,
            "script": "/run/references/code_multibench_eval/eval.sh",
            "require_preflight_before_training": True,
        },
        "resource_policy": {
            "max_gpus": 1,
            "max_gpu_hours": 100.0,
            "budget_override": True,
        },
    }
    (refs / "joint_eval" / "code_task_config.json").write_text(
        json.dumps(code_task_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # 7. Write joint_eval/asset_manifest.json covering immutable joint evaluator & baseline files
    manifest_files: dict[str, str] = {}
    manifest_targets = [
        "joint_eval/eval_all.sh",
        "joint_eval/evaluate.py",
        "joint_eval/aggregate.py",
        "joint_eval/preflight.sh",
        "joint_eval/preflight.py",
        "joint_eval/run_domain_gpu.sh",
        "joint_eval/math_task_config.json",
        "joint_eval/code_task_config.json",
        "math_5bench_eval/protocol.json",
        "math_5bench_eval/prompt_contract.json",
        "code_multibench_eval/protocol.json",
        "code_multibench_eval/prompt_contract.json",
    ]
    if (ob_dir / "joint_base.json").is_file():
        manifest_targets.append("operator_baselines/joint_base.json")
    manifest_targets.extend(attested_trace_files)
    for rel_path in manifest_targets:
        target = refs / rel_path
        if target.is_file() and not target.is_symlink():
            manifest_files[rel_path] = _sha256_file(target)
    (refs / "joint_eval" / "asset_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "files": manifest_files,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # 8. Write unified Joint task_config.json
    template = (PROFILE_ROOT / "task_config.template.json").read_text(encoding="utf-8")
    rendered = (
        template.replace("__RUN_ID__", run_dir.name)
        .replace("__BASE_MODEL_ID__", base_model_id)
        .replace("__PROMPT_CONTRACT_HASH__", code_prompt_hash)
    )
    cfg = json.loads(rendered)
    if code_hash:
        cfg.setdefault("evaluation", {})["code_protocol_hash"] = code_hash
    cfg.setdefault("evaluation", {})["math_protocol_hash"] = math_proto_hash
    if joint_baseline_obj is not None:
        cfg["operator_supplied_base_baseline"] = joint_baseline_obj
        attested = list(cfg.setdefault("evaluation", {}).get("attested_assets") or [])
        if "/run/references/operator_baselines/joint_base.json" not in attested:
            attested.append("/run/references/operator_baselines/joint_base.json")
        cfg["evaluation"]["attested_assets"] = attested
        ds = joint_baseline_obj["domain_scores"]
        ps = joint_baseline_obj["primary_score"]
        trace_paths = joint_baseline_obj.get("trace_paths") or {}
        trace_clause = ""
        if trace_paths:
            trace_list = ", ".join(f"{k}={v}" for k, v in sorted(trace_paths.items()))
            trace_clause = (
                f" Read-only Base trajectories are staged at {trace_list} "
                "(for diagnosis only; never train on benchmark inputs or Base traces)."
            )
        base_note = (
            f" Operator-supplied Base reference (/run/references/operator_baselines/joint_base.json): "
            f"primary={ps:.6f} (Math={ds['math']:.6f}, Code={ds['code']:.6f}, Tool-use={ds['tooluse']:.6f})."
            + trace_clause
        )
        cfg["objective"]["statement"] = cfg["objective"]["statement"] + base_note
        cfg["evaluation"]["details"] = cfg["evaluation"]["details"] + base_note

    task_cfg_path = run_dir / "task_config.json"
    task_cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Base model link
    base_models_dir = run_dir / "checkpoints" / "base_models"
    base_models_dir.mkdir(parents=True, exist_ok=True)
    link_path = base_models_dir / base_model_id
    if not link_path.exists() and not link_path.is_symlink():
        link_path.symlink_to(f"/base-models/{base_model_id}")

    return task_cfg_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--base-model-id", default="Qwen3-4B-Base", choices=SUPPORTED_BASE_MODELS)
    parser.add_argument(
        "--math-benchmark-source",
        type=Path,
        default=REPO_ROOT.parent / "datasets" / "math" / "data",
    )
    parser.add_argument(
        "--code-asset-source",
        type=Path,
        default=Path(os.environ["POSTTRAIN_CODE_ASSETS"]).expanduser()
        if os.environ.get("POSTTRAIN_CODE_ASSETS")
        else REPO_ROOT / "system" / "task_assets" / "code_multibench_posttrain_aligned_v6_dual_single_gpu",
    )
    parser.add_argument(
        "--tooluse-asset-source",
        type=Path,
        default=Path(os.environ["POSTTRAIN_TOOL_ASSETS"]).expanduser()
        if os.environ.get("POSTTRAIN_TOOL_ASSETS")
        else REPO_ROOT / "system" / "task_assets" / "tooluse_bfcl_tau_v1",
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=None,
        help="Root directory containing {math,code,tooluse}/baselines/qwen3_4b/ for auto-assembling joint_base.json",
    )
    parser.add_argument("--joint-baseline", type=Path, default=None)
    args = parser.parse_args(argv)
    materialize(
        args.run_dir,
        math_benchmark_source=args.math_benchmark_source,
        code_asset_source=args.code_asset_source,
        tooluse_asset_source=args.tooluse_asset_source,
        base_model_id=args.base_model_id,
        joint_baseline=args.joint_baseline,
        datasets_root=args.datasets_root,
    )
    print(f"Materialized Joint v2 run at {args.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
