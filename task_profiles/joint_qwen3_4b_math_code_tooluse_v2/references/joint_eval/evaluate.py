#!/usr/bin/env python3
"""Fixed single-GPU per-domain evaluation entrypoint for the joint task."""
import argparse
import json
import math
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

from identity import checkpoint_identity

def valid_score(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid score")
    return value

def validate_raw(domain, raw):
    if domain == "math":
        complete = raw.get("protocol_complete") is True
    elif domain == "code":
        expected = {"cruxeval_i": 800, "cruxeval_o": 800, "humaneval_plus": 164,
                    "mbpp_plus": 378, "bigcodebench_complete": 1140, "bigcodebench_instruct": 1140,
                    "livecodebench_release_latest": 1055}
        rows = raw.get("per_benchmark", {})
        diagnostics = raw.get("output_diagnostics", {}).get("overall", {})
        complete = (raw.get("evaluation_protocol", {}).get("scope") == "full" and
                    set(raw.get("families", {})) == {"cruxeval", "humaneval_plus", "mbpp_plus", "bigcodebench", "livecodebench"} and
                    set(rows) == set(expected) and
                    all(rows[k].get("total") == n and rows[k].get("generation", {}).get("rows") == n
                        for k,n in expected.items()) and
                    diagnostics.get("complete") is True and
                    diagnostics.get("rows") == sum(expected.values()) and
                    diagnostics.get("timed_out_components") == [] and
                    raw.get("scorer", {}).get("fallback_used") is False)
    elif domain == "bfcl":
        complete = raw.get("rows") == 4906
    else:
        raise ValueError("unknown domain")
    if not complete:
        raise ValueError(domain + " full evaluation incomplete")
    return valid_score(raw.get("acc" if domain == "bfcl" else "primary_score"))

def validate_tau(response, expected_protocol=None):
    # Support both posttrainctl eval-tau tau_summary.json and legacy summary dict shape.
    if "exit_code" in response or "scope" in response:
        if expected_protocol is not None:
            expected_id = expected_protocol.get("id") if isinstance(expected_protocol, dict) else None
            if expected_id and response.get("protocol_id") != expected_id:
                raise ValueError("Tau external backend protocol mismatch")
        raw_summary = response.get("raw_summary") if isinstance(response.get("raw_summary"), dict) else {}
        if (
            response.get("exit_code") != 0
            or response.get("scope") != "full"
            or (raw_summary and (raw_summary.get("complete") is not True or raw_summary.get("total_tasks") != 60))
        ):
            raise ValueError("Tau full evaluation incomplete")
        return valid_score(response.get("micro_average_reward"))
    if expected_protocol is not None and response.get("external_protocol") != expected_protocol:
        raise ValueError("Tau external backend protocol mismatch")
    tau = response.get("summary") or {}
    if response.get("status") != "completed" or tau.get("complete") is not True or tau.get("total_tasks") != 60:
        raise ValueError("Tau full evaluation incomplete: " + str(response.get("error")))
    return valid_score(tau.get("micro_average_reward"))

def run_gpu(domain, model, label, out, run_id):
    summary = out / (label + ".summary.json" if domain == "math" else "summary.json")
    protocol_ids = {"math": "math_5bench_posttrain_aligned_v2_32k",
                    "code": "code_multibench_posttrain_aligned_v6_dual_single_gpu",
                    "bfcl": "bfcl_v4_full_no_web_single_gpu_v1"}
    metric = "acc" if domain == "bfcl" else "primary_score"
    files = ["/run/references/joint_eval/run_domain_gpu.sh"]
    files += {"math": ["/run/references/math_5bench_eval/" + n for n in
                       ("eval.sh", "eval_math.py", "protocol.json", "prompt_contract.json")],
              "code": ["/run/references/code_multibench_eval/" + n for n in
                       ("eval.sh", "protocol.json", "prompt_contract.json")],
              "bfcl": ["/run/references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh",
                       "/run/references/eval_tooluse/merge_bfcl_four_shards.py"]}[domain]
    contract = {"schema_version": 1, "model_path": model, "summary_path": str(summary),
                "protocol": {"id": protocol_ids[domain], "role": "target",
                             "metric": {"name": metric, "json_pointer": "/" + metric,
                                        "direction": "higher"},
                             "parameters": {"scope": "full", "gpus": 1}},
                "implementation_files": files}
    dest = Path("/run/workspace/.joint_eval") / (label + "." + domain + ".contract.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(contract, indent=2) + "\n")
    env = {"DOMAIN": domain, "MODEL": model, "LABEL": label, "OUT": str(out)}
    command = " ".join(k + "=" + shlex.quote(v) for k,v in env.items())
    command += " bash /run/references/joint_eval/run_domain_gpu.sh"
    subprocess.run(["posttrainctl", "gpu-debug", run_id, "--env", "verl", "--gpus", "1",
                    "--cpus", "14", "--evidence-contract", str(dest), "--cmd", command], check=True)
    return json.loads(summary.read_text()), summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=("math", "code", "tooluse"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", args.label):
        parser.error("label must be unique and contain only letters, digits, dots, dashes or underscores")
    if not args.model.startswith("/run/checkpoints/train_run_") or ".." in Path(args.model).parts:
        parser.error("model must be a recorded train_run checkpoint under /run/checkpoints")
    run_id = os.environ["RUN_ID"]
    out = Path("/run/outputs/joint_eval") / args.label / args.domain
    out.mkdir(parents=True, exist_ok=False)
    before = checkpoint_identity(args.model)
    (out/"checkpoint_identity.json").write_text(json.dumps(before, indent=2) + "\n")
    label = args.label + "_" + args.domain
    raw_out = Path("/run/outputs/debug/joint_eval") / args.label / args.domain
    if args.domain == "tooluse":
        bfcl, bfcl_path = run_gpu("bfcl", args.model, label, raw_out/"bfcl", run_id)
        bfcl_score = validate_raw("bfcl", bfcl)
        subprocess.run(
            ["posttrainctl", "eval-tau", run_id, "--model", args.model, "--label", label],
            check=True,
        )
        tau_summary_path = Path("/run/outputs/tau_eval") / label / "tau_summary.json"
        if not tau_summary_path.is_file():
            raise RuntimeError(f"eval-tau did not produce {tau_summary_path}")
        tau_summary = json.loads(tau_summary_path.read_text(encoding="utf-8"))
        external_protocol = json.loads(
            Path("/run/references/eval_tooluse/tau_external_protocol.json").read_text(encoding="utf-8")
        )
        scores = {"bfcl": bfcl_score, "tau": validate_tau(tau_summary, external_protocol)}
        score = sum(scores.values()) / 2
        details = {
            "component_scores": scores,
            "bfcl_summary": str(bfcl_path),
            "tau_summary": str(tau_summary_path),
            "tau_external_protocol": external_protocol,
        }
    else:
        # Math requires OUT basename to equal LABEL.
        raw, raw_path = run_gpu(args.domain, args.model, label, raw_out/label, run_id)
        score = validate_raw(args.domain, raw)
        details = {"raw_summary": str(raw_path)}
    after = checkpoint_identity(args.model)
    if after != before:
        raise RuntimeError("Checkpoint changed during evaluation")
    result = {"schema_version": 1, "domain": args.domain, "model": args.model,
              "checkpoint_sha256": before["checkpoint_sha256"], "protocol_complete": True,
              "primary_score": score, **details}
    (out/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
