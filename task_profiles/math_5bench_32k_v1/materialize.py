#!/usr/bin/env python3
"""Materialize the formal 32k Math task without rewriting historical baselines."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "_shared"
sys.path.insert(0, str(SHARED))
from math_materialize import (install_staged, link_base_models, replace_tokens, sha256,
                              stage_benchmarks, write_json)
from math_protocol import BENCHMARKS, IMPLEMENTATIONS, file_hashes, find_trace_summary, formal_protocol, historical_model, validate_baseline, verify_bundle

EVALUATOR = SHARED / "references/math_5bench_eval"
VARIANTS = {
    "qwen3_4b": {"model_id": "Qwen3-4B-Base", "prompt_mode": "chatml", "prompt_date": "", "protocol_dir": "qwen3_4b"},
    "smollm3": {"model_id": "SmolLM3-3B-Base", "prompt_mode": "smollm3", "prompt_date": "03 September 2026", "protocol_dir": "model_native"},
    "granite": {"model_id": "Granite-3.3-2B-Base",
                "prompt_mode": "granite", "prompt_date": "September 03, 2026", "protocol_dir": "model_native"},
}
MODEL_ID_TO_VARIANT = {spec["model_id"]: name for name, spec in VARIANTS.items()}


def resolve_variant(variant: str | None, base_model_id: str | None) -> str:
    """Accept either --variant or --base-model-id (aligned with Code/Tool-use/Joint)."""
    mapped = None
    if base_model_id is not None:
        mapped = MODEL_ID_TO_VARIANT.get(base_model_id)
        if mapped is None:
            known = ", ".join(sorted(MODEL_ID_TO_VARIANT))
            raise ValueError(f"unsupported --base-model-id {base_model_id!r} (supported: {known})")
    if variant and mapped and variant != mapped:
        raise ValueError(f"--variant {variant!r} conflicts with --base-model-id {base_model_id!r}")
    resolved = variant or mapped
    if not resolved:
        raise ValueError("either --variant or --base-model-id is required")
    return resolved


def resolve_from_asset_source(asset_source: Path, variant_name: str) -> dict[str, Path | str]:
    """Resolve benchmark data and operator baseline files from a unified asset directory.

    Accepts either the shared datasets root (containing ``math/data`` and
    ``math/baselines/<variant>``) or the math directory itself (containing
    ``data`` and ``baselines/<variant>``).
    """
    root = asset_source.resolve()
    if not root.is_dir():
        raise ValueError(f"--asset-source does not exist or is not a directory: {root}")

    benchmark_dir = None
    for candidate in (root / "data", root / "math/data"):
        if candidate.is_dir():
            benchmark_dir = candidate
            break
    if benchmark_dir is None:
        raise ValueError(
            f"cannot find Math benchmark directory under {root} (expected data/ or math/data/)"
        )

    baseline_dir = None
    for candidate in (root / "baselines" / variant_name, root / "math/baselines" / variant_name):
        if candidate.is_dir():
            baseline_dir = candidate
            break
    if baseline_dir is None:
        raise ValueError(
            f"cannot find Math baseline directory for {variant_name!r} under {root} "
            f"(expected baselines/{variant_name}/ or math/baselines/{variant_name}/)"
        )

    baseline_file = baseline_dir / "baseline.json"
    if not baseline_file.is_file():
        alt = baseline_dir / "summary.json"
        if alt.is_file():
            baseline_file = alt
        else:
            raise ValueError(f"missing baseline.json (or summary.json) in {baseline_dir}")

    trace_dir = baseline_dir / "trace"
    if not trace_dir.is_dir():
        raise ValueError(f"missing trace/ directory in {baseline_dir}")

    protocol_file = baseline_dir / "protocol.json"
    if not protocol_file.is_file():
        raise ValueError(f"missing protocol.json in {baseline_dir}")

    sha_file = baseline_dir / "summary.sha256"
    if sha_file.is_file():
        summary_sha = sha_file.read_text(encoding="utf-8").strip().split()[0]
    else:
        summary_sha = sha256(find_trace_summary(trace_dir))

    return {
        "benchmark_source": benchmark_dir,
        "operator_baseline": baseline_file,
        "operator_trace": trace_dir,
        "baseline_protocol": protocol_file,
        "summary_sha256": summary_sha,
    }


def materialize(run: Path, variant_name: str, baseline: Path, trace: Path,
                original_protocol: Path, summary_hash: str, benchmarks: Path,
                base_port: int = 8123) -> None:
    variant = VARIANTS[variant_name]
    cfg = json.loads((run / "provenance/run_config.json").read_text())
    if cfg.get("default_base_model") != variant["model_id"]:
        raise ValueError("run Base model does not match the selected variant")
    if not 1024 <= base_port <= 65535:
        raise ValueError("invalid base port")
    # Materialization is a one-time operator action before execution.
    if (run / "host_control/math_baseline.json").exists():
        raise ValueError("formal Math assets have already been installed")
    for relative in ("outputs", "data", "provenance/train_runs", "provenance/submissions"):
        area = run / relative
        if area.exists() and any(
            not (path == run / "outputs/debug" and path.is_dir() and not path.is_symlink())
            for path in area.rglob("*")
        ):
            raise ValueError("run already contains execution evidence")
    sys.path.insert(0, str(ROOT.parents[1] / "lib"))
    from host_control import create
    control = create(run)
    stage = Path(tempfile.mkdtemp(prefix="math-stage-", dir=control))
    try:
        bundle = stage / "evaluator"
        shutil.copytree(EVALUATOR, bundle, ignore=shutil.ignore_patterns("__pycache__"))
        protocol_dir = ROOT / "protocols" / variant["protocol_dir"]
        shutil.copy2(protocol_dir / "prompt_contract.json", bundle / "prompt_contract.json")
        protocol = json.loads((protocol_dir / "protocol.json").read_text())
        protocol["implementation"] = {name: sha256(bundle / name) for name in sorted(IMPLEMENTATIONS)}
        write_json(bundle / "protocol.json", protocol)
        verify_bundle(bundle)
        evidence = stage / "baseline"
        evidence.mkdir()
        shutil.copy2(baseline, evidence / "baseline.json")
        source_model = historical_model(variant["model_id"], summary_hash)
        if source_model:
            # The dataset ships the 32k target contract next to the historical trace.
            archived = protocol_dir / "historical_16k.json"
            if sha256(original_protocol) != sha256(archived):
                if formal_protocol(json.loads(original_protocol.read_text())) != formal_protocol(protocol):
                    raise ValueError("Math target protocol mismatch")
            original_protocol = archived
        shutil.copy2(original_protocol, evidence / "protocol.json")
        # Preserve all trace files byte-for-byte; no renaming of old summary files.
        file_hashes(trace)  # refuse symlinks before copying
        shutil.copytree(trace, evidence / "trace")
        data = stage / "data"
        stage_benchmarks(benchmarks, data, (*BENCHMARKS, "olympiadbench"))
        provenance = validate_baseline(evidence / "baseline.json", evidence / "trace",
            evidence / "protocol.json", protocol, variant, summary_hash, bundle, data)
        provenance.update({"variant": variant_name, "variant_contract": {k: v for k, v in variant.items() if k != "protocol_dir"},
                           "evaluator_protocol_hash": sha256(bundle / "protocol.json"),
                           "evaluator_files_sha256": file_hashes(bundle),
                           "artifact_sha256": file_hashes(evidence)})
        template = json.loads((ROOT / "task_config.template.json").read_text())
        baseline_value = json.loads(baseline.read_text())
        task = replace_tokens(template, {
            "__RUN_ID__": run.name, "__BASE_MODEL_ID__": variant["model_id"],
            "__PROMPT_MODE__": variant["prompt_mode"], "__PROMPT_DATE__": variant["prompt_date"],
            "__BASE_PORT__": str(base_port), "__PROTOCOL_ID__": protocol["id"],
            "__PROTOCOL_HASH__": provenance["evaluator_protocol_hash"],
            "__BASELINE_NAME__": "baseline.json", "__TRACE_NAME__": "trace",
            "__BASELINE_SCORE__": str(baseline_value["primary_score"]),
        })
        task["operator_supplied_base_reference"]["primary_score"] = baseline_value["primary_score"]
        task["operator_supplied_base_reference"]["provenance"] = provenance
        if source_model:
            task["operator_supplied_base_reference"].update(
                same_protocol_control=False, model_id=source_model,
                protocol_id=baseline_value["protocol_id"], max_model_len=16384, max_new_tokens=12288,
            )
            task["candidate_policy"]["control_requirement"] = (
                "Use the historical 16k Base reference for context only. "
                "Evaluate candidates at 32k. Do not reevaluate Base."
            )
            task["objective"]["statement"] = task["objective"]["statement"].replace(
                "exact same-protocol", "historical 16k"
            )
            task["evaluation"]["details"] = task["evaluation"]["details"].replace(
                "uses the same protocol, native reasoning prompt, prompt date, decoding settings, repeated-sampling counts, input hashes, scorer, and aggregation as the external Base control.",
                "evaluates candidates at 32,768 context / 30,720 max new tokens using the frozen native reasoning prompt, prompt date, decoding settings, repeated-sampling counts, input hashes, scorer, and aggregation (the supplied external Base reference is an archived 16,384/12,288 historical run provided for context only).",
            )
        task["completion_policy"]["final_operator_evaluation"]["baseline_revalidation_required"] = True
        write_json(stage / "task_config.json", task)
        write_json(stage / "receipt.json", provenance)
        models = stage / "models"
        link_base_models(models, (variant["model_id"],))
        install_staged([
            (bundle, run / "references/math_5bench_eval"),
            (evidence, run / "references/operator_baselines"),
            (data, run / "references/math/data"),
            (models, run / "checkpoints/base_models"),
            (stage / "task_config.json", run / "task_config.json"),
            (stage / "receipt.json", control / "math_baseline.json"),
        ], stage / "backups")
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def revalidate(run: Path) -> dict:
    """Recompute evidence and both semantic hashes at operator final time."""
    receipt = json.loads((run / "host_control/math_baseline.json").read_text())
    evidence = run / "references/operator_baselines"
    bundle = run / "references/math_5bench_eval"
    if file_hashes(bundle) != receipt["evaluator_files_sha256"]:
        raise ValueError("evaluator bundle changed since materialization")
    protocol = verify_bundle(bundle)
    if sha256(bundle / "protocol.json") != receipt["evaluator_protocol_hash"]:
        raise ValueError("evaluator protocol changed since materialization")
    if file_hashes(evidence) != receipt["artifact_sha256"]:
        raise ValueError("baseline evidence changed since materialization")
    actual = validate_baseline(evidence / "baseline.json", evidence / "trace",
        evidence / "protocol.json", protocol, VARIANTS[receipt["variant"]],
        receipt["summary_sha256"], bundle, run / "references/math/data")
    if any(receipt.get(key) != value for key, value in actual.items()):
        raise ValueError("baseline provenance changed since materialization")
    task = json.loads((run / "task_config.json").read_text())
    if task["operator_supplied_base_reference"]["provenance"] != receipt:
        raise ValueError("task baseline provenance differs from host receipt")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--revalidate", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument(
        "--base-model-id",
        choices=sorted(MODEL_ID_TO_VARIANT),
        help="base model ID (unified alternative to --variant)",
    )
    parser.add_argument(
        "--asset-source",
        type=Path,
        default=None,
        help="unified asset root (e.g. ../datasets or ../datasets/math) containing data/ and baselines/<variant>/",
    )
    parser.add_argument("--operator-baseline", type=Path)
    parser.add_argument("--operator-trace", type=Path)
    parser.add_argument("--baseline-protocol", type=Path)
    parser.add_argument("--summary-sha256", help="operator-provided hash; required even for legacy baseline JSON without this field")
    parser.add_argument("--benchmark-source", type=Path)
    parser.add_argument("--base-port", type=int, default=8123)
    args = parser.parse_args()
    try:
        if args.revalidate:
            print(json.dumps(revalidate(args.run_dir.resolve()), sort_keys=True))
        else:
            variant_name = resolve_variant(args.variant, args.base_model_id)
            asset_source = args.asset_source
            if asset_source is None and os.environ.get("POSTTRAIN_MATH_ASSETS"):
                asset_source = Path(os.environ["POSTTRAIN_MATH_ASSETS"])

            resolved: dict[str, Path | str] = {}
            if asset_source is not None:
                resolved = resolve_from_asset_source(asset_source, variant_name)

            operator_baseline = args.operator_baseline or resolved.get("operator_baseline")
            operator_trace = args.operator_trace or resolved.get("operator_trace")
            baseline_protocol = args.baseline_protocol or resolved.get("baseline_protocol")
            summary_sha256 = args.summary_sha256 or resolved.get("summary_sha256")
            benchmark_source = args.benchmark_source or resolved.get("benchmark_source")

            for name, value in (
                ("operator-baseline", operator_baseline),
                ("operator-trace", operator_trace),
                ("baseline-protocol", baseline_protocol),
                ("summary-sha256", summary_sha256),
                ("benchmark-source", benchmark_source),
            ):
                if value is None:
                    parser.error(f"--{name} is required (or pass --asset-source)")

            materialize(
                args.run_dir.resolve(),
                variant_name,
                Path(operator_baseline),
                Path(operator_trace),
                Path(baseline_protocol),
                str(summary_sha256),
                Path(benchmark_source),
                args.base_port,
            )
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"formal Math: {error}\n")


if __name__ == "__main__":
    main()
