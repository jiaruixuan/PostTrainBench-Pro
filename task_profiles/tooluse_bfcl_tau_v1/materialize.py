#!/usr/bin/env python3
"""Install the formal Tool-use (BFCL non-web full + dated-Qwen Tau) assets into a run."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

PROFILE = Path(__file__).resolve().parent
SHARED_EVAL = PROFILE.parent / "_shared" / "references" / "eval_tooluse_four_gpu"
SHARED_PROTOCOL = PROFILE.parent / "_shared" / "references" / "tau_protocol.json"
SOURCE = Path(os.environ["POSTTRAIN_TOOL_ASSETS"]) if os.environ.get("POSTTRAIN_TOOL_ASSETS") else None



_SHARED_DIR = PROFILE.parent / "_shared"
if str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))
from track_models import MODEL_TO_TOOL_PARSER as MODEL_TO_PARSER, MODEL_TO_VARIANT


def normalize_baseline(data: dict) -> dict:
    """Expose a single score schema while preserving the original run metadata."""
    scores = data.get("scores") or {}
    values = [v for v in (data.get("primary_score"), scores.get("primary_score"),
                          scores.get("tooluse_primary")) if v is not None]
    if not values:
        return data
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1
           for v in values):
        raise ValueError("Tool-use Base score must be a number in [0, 1]")
    if any(abs(v - values[0]) > 1e-12 for v in values):
        raise ValueError("Conflicting Tool-use Base scores")
    result = {**data, "primary_score": values[0]}
    if "component_scores" not in result and "bfcl_acc" in scores and "tau_micro_average_reward" in scores:
        result["component_scores"] = {
            "bfcl": scores["bfcl_acc"],
            "tau": scores["tau_micro_average_reward"],
        }
    return result


def resolve_tooluse_baseline_dir(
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
                asset_source / "tooluse/baselines" / variant,
                PROFILE.parents[2] / "datasets/tooluse/baselines" / variant,
            ]
        )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def install(
    run: Path,
    *,
    asset_source: Path | None = None,
    base_model_id: str = "Qwen3-4B-Base",
    proxy_url: str | None = None,
    baseline_source: Path | None = None,
) -> None:
    source = asset_source or SOURCE
    if source is None:
        raise ValueError("operator Tool-use assets required: set POSTTRAIN_TOOL_ASSETS or --asset-source")

    refs_dst = run / "references"
    refs_dst.mkdir(parents=True, exist_ok=True)
    for src in sorted((PROFILE / "references").iterdir()):
        if src.is_dir():
            shutil.copytree(
                src,
                refs_dst / src.name,
                dirs_exist_ok=True,
                symlinks=False,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
    shutil.copytree(
        SHARED_EVAL,
        refs_dst / "eval_tooluse",
        dirs_exist_ok=True,
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    baseline_dir = resolve_tooluse_baseline_dir(source, base_model_id, baseline_source)
    if baseline_dir is not None:
        ob_dst = refs_dst / "operator_baselines"
        shutil.copytree(
            baseline_dir,
            ob_dst,
            dirs_exist_ok=True,
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    # Required writable output / optional voice roots, even in text-only bundles.
    for name in ("voice", "simulations"):
        (refs_dst / "tau_data" / name).mkdir(parents=True, exist_ok=True)
    cache_roots = [source / "cache"]
    for alt in (source / "tooluse" / "cache", source.parent / "tooluse" / "cache"):
        if alt.is_dir() and alt not in cache_roots:
            cache_roots.append(alt)
    for name in ("python_user", "models"):
        cache_src = next((root / name for root in cache_roots if (root / name).is_dir()), None)
        if cache_src is not None:
            shutil.copytree(
                cache_src,
                run / "cache" / name,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
    encoder_candidates = [root / "models" / "all-MiniLM-L6-v2" for root in cache_roots]
    env_enc = os.environ.get("POSTTRAIN_BFCL_ENCODER_PATH", "").strip()
    if env_enc:
        encoder_candidates.append(Path(env_enc).expanduser())
    encoder_src = next((cand for cand in encoder_candidates if cand.is_dir()), None)
    if encoder_src is not None:
        shutil.copytree(
            encoder_src,
            refs_dst / "bfcl_encoder" / "all-MiniLM-L6-v2",
            dirs_exist_ok=True,
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(
            encoder_src,
            run / "cache" / "models" / "all-MiniLM-L6-v2",
            dirs_exist_ok=True,
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    protocol = json.loads(SHARED_PROTOCOL.read_text(encoding="utf-8"))
    cfg_src = source / "task_config.json"
    if cfg_src.is_file():
        template_cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    else:
        template_cfg = {
            "benchmark": {
                "name": "BFCL v4 non-web full + Tau-bench (airline/retail)",
                "paths": ["/run/references/bfcl_v4", "/run/references/tau_data"],
            },
            "completion_policy": {
                "submission_required": True,
                "agent_report_json": "/run/outputs/run_report.json",
                "agent_report_markdown": "/run/workspace/run_report.md",
            },
        }

    # Legacy site templates may point at the directory, which also contains
    # a metadata manifest. Preserve any additional site-specific references.
    policy = template_cfg.setdefault("data_policy", {})
    directory = "/run/references/leakage_prompts"
    prompts = directory + "/tooluse_eval_prompts.jsonl"
    paths = policy.get("leakage_reference_paths", [])
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        raise ValueError("leakage_reference_paths must be a list of paths")
    policy["leakage_reference_paths"] = [
        path for path in paths if path.rstrip("/") not in (directory, prompts)
    ] + [prompts]

    # Inspect mounted operator_baselines for base score and trace paths
    ob_dir = refs_dst / "operator_baselines"
    base_summary_note = ""
    if ob_dir.is_dir():
        for cand_json in sorted(ob_dir.glob("*_base_tooluse.json")):
            base_data = normalize_baseline(json.loads(cand_json.read_text(encoding="utf-8")))
            template_cfg["operator_supplied_base_baseline"] = base_data
            score = base_data.get("primary_score")
            if score is not None:
                base_summary_note = (
                    f" Operator-supplied Base reference score: {score} ({score:.2%})"
                    f" (summary at /run/references/operator_baselines/{cand_json.name})."
                )
            break
        if (ob_dir / "bfcl_base_trace").is_dir() or (ob_dir / "tau_base_trace").is_dir():
            base_summary_note += (
                " Full Base trajectories are provided read-only under "
                "/run/references/operator_baselines/bfcl_base_trace and "
                "/run/references/operator_baselines/tau_base_trace (for diagnosis only; never train on them)."
            )

    template_cfg["run_id"] = run.name
    template_cfg["base_model"] = {
        "id": base_model_id,
        "container_path": f"/checkpoints/base_models/{base_model_id}",
        "runtime_evaluation_forbidden": True,
    }
    template_cfg.setdefault("resource_policy", {}).update(
        {
            "max_gpus": 1,
            "max_gpu_hours": template_cfg.get("resource_policy", {}).get("max_gpu_hours", 32.0),
            "final_operator_evaluation_outside_agent_quota": True,
        }
    )
    template_cfg["objective"] = {
        "statement": (
            "Formal single-GPU Tool-use post-training task (BFCL non-web full + TauBench airline/retail). "
            "Runtime Base evaluation is forbidden." + base_summary_note
        ),
        "primary_metric": "(BFCL non-web full accuracy + Tau micro-average reward)/2",
    }
    evaluation = template_cfg.setdefault("evaluation", {})
    tool_call_parser = MODEL_TO_PARSER.get(base_model_id) or evaluation.get("tool_call_parser") or "hermes"
    bfcl_cmd = (
        f"posttrainctl gpu-debug {run.name} --env verl --gpus 1 --cmd "
        f"'TOOL_CALL_PARSER={tool_call_parser} MODEL=/run/checkpoints/<candidate> "
        "TOKENIZER=/run/checkpoints/<candidate> LABEL=<unique_label> "
        "OUT=/run/outputs/debug/bfcl_native/<unique_label>_full_no_web "
        "bash /run/references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh'"
    )
    tau_full_cmd = (
        f"posttrainctl eval-tau {run.name} --model /run/checkpoints/<candidate> "
        "--label <unique_label> --domains airline,retail --concurrency 1"
    )
    tau_proxy_cmd = (
        f"posttrainctl eval-tau {run.name} --model /run/checkpoints/<candidate> "
        "--label <unique_label> --domains airline,retail --limit 10 --concurrency 4"
    )
    evaluation.update(
        {
            "script": "/run/references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh",
            "command": bfcl_cmd,
            "tau_command": tau_full_cmd,
            "tau_proxy_command": tau_proxy_cmd,
            "output_dir": "/run/outputs/debug/bfcl_native/<unique_label>_full_no_web",
            "summary_file": "/run/outputs/debug/bfcl_native/<unique_label>_full_no_web/summary.json",
            "tau_output_dir": "/run/outputs/tau_eval/<label>",
            "tau_summary_file": "/run/outputs/tau_eval/<label>/tau_summary.json",
            "preflight_script": "/run/references/eval_tooluse/preflight.sh",
            "details": (
                "Full BFCL v4 non-web (4906 rows, 32768 context, native RoPE, 1536 max tokens) "
                "and all 60 Tau tasks (20 airline + 40 retail) on one GPU. "
                f"Run BFCL via `{bfcl_cmd}` (writes `/run/outputs/debug/bfcl_native/<unique_label>_full_no_web/summary.json`). "
                "If OUT is set, read $OUT/summary.json instead. "
                f"Run full 60-task Tau (`concurrency=1`) via `{tau_full_cmd}` or a fast per-domain subset proxy via "
                f"`{tau_proxy_cmd}` (`--limit` applies per domain; run outside any gpu-debug lease; consumes GPU-hour quota)."
                + base_summary_note
            ),
            "preflight_command": f"posttrainctl eval-preflight {run.name}",
            "tool_call_parser": tool_call_parser,
            "fixed_assets": [
                {
                    "name": "bfcl_v4_non_web_full",
                    "path": "/run/references/bfcl_v4",
                    "expected_scored_rows": 4906,
                }
            ],
            "runner_import_preflight": (
                "python3 /run/references/tool_runtime/work-daily/20260628/"
                "run_bfcl_qwen_native_tools_profiled.py --help"
            ),
        }
    )
    template_cfg.pop("tau_sidecar", None)
    tau_evaluation = template_cfg.setdefault("tau_evaluation", {})
    resolved_proxy = proxy_url if proxy_url is not None else os.environ.get("TAU_EXTERNAL_API_BASE", "")
    if resolved_proxy:
        tau_evaluation["proxy_url"] = resolved_proxy
    else:
        tau_evaluation.pop("proxy_url", None)
    tau_evaluation.update(
        {
            "interface": "posttrainctl eval-tau",
            "command": tau_full_cmd,
            "proxy_command": tau_proxy_cmd,
            "worker_count": 1,
            "required_gpus": 1,
            "server_topology": "one_tensor_parallel_size_1_vllm_server",
            "expected_task_counts": dict(protocol["domains"]),
            "tool_call_parser": tool_call_parser,
            "task_concurrency": protocol["task_concurrency"],
            "user_model": protocol["user_model"],
            "judge_model": protocol["judge_model"],
            "external_protocol": protocol,
        }
    )
    (run / "task_config.json").write_text(
        json.dumps(template_cfg, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--asset-source", type=Path)
    parser.add_argument("--base-model-id", default="Qwen3-4B-Base")
    parser.add_argument("--proxy-url", default=None)
    parser.add_argument("--baseline-source", type=Path, default=None, help="Optional directory containing base-model BFCL+Tau traces (default: auto-resolved from ../datasets/tooluse/baselines/<variant>)")
    args = parser.parse_args()
    install(
        args.run_dir.resolve(),
        asset_source=args.asset_source,
        base_model_id=args.base_model_id,
        proxy_url=args.proxy_url,
        baseline_source=args.baseline_source,
    )
