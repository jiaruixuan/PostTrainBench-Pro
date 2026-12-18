#!/usr/bin/env python3
"""Start a single fresh Harbor trial with the selected task's release assets."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[2]
TRACKS = {
    "math": "math_5bench_32k_v1",
    "code": "code_dual_base_5bench_v6_single_gpu",
    "tooluse": "tooluse_bfcl_tau_v1",
    "joint": "joint_qwen3_4b_math_code_tooluse_v2",
}


def materialize_args(track, model, datasets, code, tooluse):
    args = ["--base-model-id", model]
    if track == "joint":
        if model != "Qwen3-4B-Base":
            raise ValueError("Joint requires Qwen3-4B-Base")
        return args + ["--math-benchmark-source", str(datasets / "math/data"),
                       "--code-asset-source", str(code), "--tooluse-asset-source", str(tooluse),
                       "--datasets-root", str(datasets)]
    source = {"math": datasets, "code": code, "tooluse": tooluse}[track]
    args.extend(["--asset-source", str(source)])
    if track == "code":
        args.append("--force")  # Only to replace the fresh init-run scaffold.
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=TRACKS)
    parser.add_argument("--base-model", default="Qwen3-4B-Base",
                        choices=["Qwen3-4B-Base", "Granite-3.3-2B-Base", "SmolLM3-3B-Base"])
    parser.add_argument("--datasets", type=Path, default=ROOT.parent / "datasets")
    parser.add_argument("--code-assets", type=Path, default=os.getenv("POSTTRAIN_CODE_ASSETS"))
    parser.add_argument("--tooluse-assets", type=Path, default=os.getenv("POSTTRAIN_TOOL_ASSETS"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Check installation and RPC without training")
    mode.add_argument("--codex", action="store_true", help="Use native codex-run with max effort")
    mode.add_argument("--agent", help="Harbor agent name or module:Class")
    parser.add_argument("--model", help="Agent model for Harbor")
    parser.add_argument("--jobs-dir", type=Path, default=ROOT / "jobs")
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    if os.environ.get("POSTTRAIN_HARBOR_RUN_ID"):
        parser.error("Unset POSTTRAIN_HARBOR_RUN_ID for a fresh trial")
    datasets = opts.datasets.resolve()
    code = (opts.code_assets or datasets / "code").resolve()
    tooluse = (opts.tooluse_assets or datasets / "tooluse").resolve()
    try:
        args = materialize_args(opts.track, opts.base_model, datasets, code, tooluse)
    except ValueError as exc:
        parser.error(str(exc))
    track = TRACKS[opts.track]
    agent = "integrations.harbor.smoke:SmokeAgent" if opts.smoke else opts.agent
    if opts.codex:
        agent = "integrations.harbor.codex:PostTrainCodex"
        opts.model = opts.model or "gpt-5.6-sol"
    if opts.smoke and opts.model:
        parser.error("--smoke does not use --model")
    cmd = ["harbor", "run", "-p", str(ROOT / "integrations/harbor/tasks" / track),
           "-e", "integrations.harbor.environment:PostTrainEnvironment", "-a", agent,
           "--jobs-dir", str(opts.jobs_dir.resolve())]
    job = f"ptb-{opts.track}-{uuid.uuid4().hex[:12]}"
    cmd.extend(["--job-name", job])
    if opts.model:
        cmd.extend(["-m", opts.model])
    env = dict(os.environ, POSTTRAIN_HARBOR_TRACK=track, PT_MODEL=opts.base_model,
               POSTTRAIN_HARBOR_MATERIALIZE_ARGS=shlex.join(args),
               PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.getenv("PYTHONPATH")])))
    if opts.dry_run:
        print("POSTTRAIN_HARBOR_MATERIALIZE_ARGS=" + shlex.quote(shlex.join(args)))
        print(shlex.join(cmd))
        return
    if not opts.smoke and opts.track in {"joint", "tooluse"}:
        if not all(os.environ.get(k) for k in ("TAU_EXTERNAL_API_BASE", "TAU_EXTERNAL_API_KEY")):
            parser.error("Set TAU_EXTERNAL_API_BASE and TAU_EXTERNAL_API_KEY on the host for Tau")
    if not shutil.which("harbor"):
        parser.error("Install harbor==0.28.0 in a Python 3.12 virtual environment")
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    if result.returncode:
        raise SystemExit(result.returncode)
    # Harbor can exit successfully after a failed trial. Inspect the trial itself.
    check_result(opts.jobs_dir.resolve() / job, track, opts.smoke,
                 env.get("POSTTRAIN_HARBOR_RUN_OPERATOR_FINAL", "1") == "1")


def check_result(job: Path, track: str, smoke: bool, require_final: bool) -> None:
    results = list(job.glob("*/result.json"))
    if len(results) != 1:
        raise SystemExit(f"Expected one Harbor trial under {job}, found {len(results)}")
    trial = results[0].parent
    data = json.loads(results[0].read_text())
    if data.get("exception_info") or not data.get("verifier_result"):
        raise SystemExit(f"Harbor trial failed. Inspect {trial}/exception.txt and trial.log")
    report = trial / "verifier/verification_report.json"
    if not report.is_file():
        raise SystemExit(f"Missing verifier report: {report}")
    summary = json.loads(report.read_text())
    if summary.get("track") != track:
        raise SystemExit(f"Unexpected track in {report}")
    if smoke:
        if summary.get("submission_valid") is not False or summary.get("reward") != 0:
            raise SystemExit(f"Unexpected smoke reward or submission in {report}")
        print(f"Smoke passed for {track}. No submission, expected reward 0. Report: {report}")
    elif require_final and summary.get("score_source") != "operator_final":
        raise SystemExit(f"No completed operator final: {summary.get('reason')}. See {report}")


if __name__ == "__main__":
    main()
