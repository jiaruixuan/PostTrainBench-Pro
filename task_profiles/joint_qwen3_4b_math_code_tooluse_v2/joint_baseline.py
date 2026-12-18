"""Assemble a run-local Joint reference from the published Qwen bundles."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

MODEL = "Qwen3-4B-Base"
DOMAINS = ("math", "code", "tooluse")
PREFIX = "/run/references/operator_baselines/"
CODE_FILE = "qwen3_4b_base_posttrain_code.json"
SUMMARIES = {
    "math": "math_base.json",
    "code": "qwen3_4b_base_posttrain_code_v6.json",
    "tooluse": "qwen3_4b_base_tooluse.json",
}
TRACES = {
    "math": "math_base_v2_trace",
    "code": "qwen3_4b_base_code_v6_trace",
    "bfcl": "bfcl_base_trace",
    "tau": "tau_base_trace",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def score(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"invalid Joint Base score: {value!r}")
    return value


def check_score(actual, expected, name):
    if not math.isclose(score(actual), score(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{name} Base score mismatch: {actual} vs {expected}")


def copy_bundles(root, dest, manifest):
    bundles = {b["name"]: b["files"] for b in read(manifest)["bundles"]}
    for domain in DOMAINS:
        for item in bundles[domain + "_baselines"]:
            rel = Path(item["path"])
            if not rel.parts or rel.parts[0] != "qwen3_4b":
                continue
            if ".." in rel.parts:
                raise ValueError(f"invalid baseline path: {rel}")
            source = root / domain / "baselines" / rel
            if source.is_symlink() or not source.is_file():
                raise FileNotFoundError(f"Missing Joint Base file {source}. Fetch the three baseline bundles "
                                        "or pass --datasets-root pointing to the datasets directory.")
            name = rel.relative_to("qwen3_4b")
            if domain == "math":
                if name.parts[0] == "trace":
                    name = Path(TRACES["math"]) / name.relative_to("trace")
                elif name.name == "baseline.json":
                    name = Path(SUMMARIES["math"])
                else:
                    name = Path("math_metadata") / name
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with source.open("rb") as src, target.open("xb") as dst:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    digest.update(chunk)
                    dst.write(chunk)
            if target.stat().st_size != item["bytes"] or digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Joint Base manifest mismatch: {source}")


def assemble(dest, code_contract):
    m, c, t = (read(dest / SUMMARIES[k]) for k in DOMAINS)
    if m.get("model_id") != MODEL or c.get("model_id") != MODEL:
        raise ValueError("Joint Base model mismatch")
    if m.get("protocol_id") != "math_5bench_posttrain_aligned_v2_32k" or m.get("protocol_complete") is not True:
        raise ValueError("Joint requires the complete Math 32k reference")
    if t.get("protocol_complete") is not True:
        raise ValueError("Incomplete Tool-use Base reference")
    for key, pattern in (("math", "*.part*.jsonl"), ("code", "answers/*.jsonl"),
                         ("bfcl", "results.jsonl"), ("tau", "airline/results.json"),
                         ("tau", "retail/results.json")):
        folder = TRACES[key]
        if not any(f.is_file() for f in (dest / folder).glob(pattern)):
            raise ValueError(f"missing Joint Base trace: {folder}/{pattern}")

    math_summary, = (dest / TRACES["math"]).glob("*.summary.json")
    check_score(m["primary_score"], read(math_summary)["primary_score"], "Math")
    code_score = c["scores"]["primary_score"]
    check_score(code_score, read(dest / TRACES["code"] / "summary.json")["primary_score"], "Code")
    parts = t["component_scores"]
    bfcl = read(dest / TRACES["bfcl"] / "summary.json")
    if bfcl["rows"] != 4906:
        raise ValueError("Incomplete BFCL reference")
    check_score(parts["bfcl"], bfcl["acc"], "BFCL")
    tau = read(dest / "qwen3_4b_base_tau.json")
    if tau.get("model_id") != MODEL or tau.get("complete") is not True:
        raise ValueError("Incomplete or mismatched Tau reference")
    if any(tau["domains"][k]["count"] != n for k, n in (("airline", 20), ("retail", 40))):
        raise ValueError("Incomplete Tau domains")
    check_score(parts["tau"], tau["micro_average_reward"], "Tau")
    check_score(t["primary_score"], (parts["bfcl"] + parts["tau"]) / 2, "Tool-use")

    # The Code readiness check expects the current evaluator hash. Preserve
    # the unmodified sampled summary separately and only accept known revisions.
    contract = read(code_contract)
    if c["protocol_id"] != contract["protocol_id"] or c["protocol_hash"] not in (
        contract["protocol_hash"], contract.get("source_protocol_hash", "")
    ):
        raise ValueError("Joint Code Base protocol mismatch")
    write(dest / CODE_FILE, {**c, "source_protocol_hash": c["protocol_hash"],
                             "protocol_hash": contract["protocol_hash"]})
    scores = {"math": m["primary_score"], "code": code_score, "tooluse": t["primary_score"]}
    return {
        "model_id": MODEL, "domain": "joint", "protocol_complete": True,
        "reference_kind": "release_domain_baselines", "same_protocol_control": False,
        "domain_scores": scores, "primary_score": sum(scores.values()) / 3,
        "summary_paths": {k: PREFIX + v for k, v in SUMMARIES.items()},
        "trace_paths": {k: PREFIX + v for k, v in TRACES.items()},
        "provenance_note": "Release reference assembled from separate evaluations. "
                           "The dated Tau simulator snapshot was not independently verified.",
    }
