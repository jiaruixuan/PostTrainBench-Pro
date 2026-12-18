"""Host-only validation of formal Math protocol and immutable baseline evidence."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
import sys

from math_materialize import find_trace_summary, jsonl_rows, sha256

BENCHMARKS = ("amc23", "aime24", "aime25", "math500", "gsm8k")
IMPLEMENTATIONS = {"eval.sh", "eval_math.py", "preflight.sh", "render_model_prompt.py"}
# Every field (including nested fields) is classified. New protocol fields must
# be reviewed here instead of silently disappearing from the semantic digest.
SEMANTIC_SCHEMA = {
    "schema_version": None, "id": None, "components": None,
    "aggregation": {"family": None, "primary": None},
    "completion_semantics": {"infrastructure_failure": None,
        "successful_api_response": None, "unparseable_answer": None},
    "diagnostics": {"metrics": None, "non_blocking": None},
    "full_evaluation": {"scope": None, "components": {
        name: {"input_sha256": None, "problems": None, "repeats_per_problem": None}
        for name in BENCHMARKS}},
    "generation": {key: None for key in (
        "dtype", "enable_thinking", "engine", "max_model_len", "max_new_tokens",
        "no_system_prompt", "prompt_mode", "repetition_penalty", "seed", "temperature", "top_p")},
    "leakage_exclusions": {"olympiadbench": {"input_sha256": None, "problems": None}},
    "prompt_contract": {"path": None, "sha256": None},
    "scorer": {"fallback_allowed": None, "name": None},
}
IMPLEMENTATION_ONLY_FIELDS = {"implementation"}


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _classified(value, schema, location="protocol"):
    if schema is None:
        if isinstance(value, dict) or (isinstance(value, list) and
                                      any(isinstance(x, (dict, list)) for x in value)):
            raise ValueError(f"unclassified structured field: {location}")
        return
    if not isinstance(value, dict) or set(value) != set(schema):
        raise ValueError(f"unclassified or missing fields: {location}")
    for key, child in schema.items():
        _classified(value[key], child, f"{location}.{key}")


def semantic_hash(protocol: dict) -> str:
    if set(protocol) != set(SEMANTIC_SCHEMA) | IMPLEMENTATION_ONLY_FIELDS:
        raise ValueError("unclassified or missing fields: protocol")
    semantics = {key: protocol[key] for key in SEMANTIC_SCHEMA}
    _classified(semantics, SEMANTIC_SCHEMA)
    implementation = protocol["implementation"]
    if not isinstance(implementation, dict) or not implementation or set(implementation) - IMPLEMENTATIONS:
        raise ValueError("unclassified implementation file")
    return digest_json(semantics)


def formal_protocol(protocol: dict) -> str:
    digest = semantic_hash(protocol)
    generation = protocol["generation"]
    if generation["max_model_len"] != 32768 or generation["max_new_tokens"] != 30720:
        raise ValueError("formal Math requires max_model_len=32768 and max_new_tokens=30720")
    if tuple(protocol["components"]) != BENCHMARKS:
        raise ValueError("formal Math component mismatch")
    return digest


def verify_bundle(root: Path) -> dict:
    protocol = json.loads((root / "protocol.json").read_text())
    formal_protocol(protocol)
    for name, expected in protocol["implementation"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"evaluator implementation hash mismatch: {name}")
    prompt = protocol["prompt_contract"]
    if prompt["path"] != "prompt_contract.json" or sha256(root / prompt["path"]) != prompt["sha256"]:
        raise ValueError("prompt contract hash mismatch")
    return protocol


def file_hashes(root: Path) -> dict:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"evidence symlink is forbidden: {path}")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = sha256(path)
    return result


def trace_parts(trace: Path) -> list[Path]:
    def number(path):
        match = re.search(r"\.part(\d+)(?:\.|$)", path.name)
        if not match:
            raise ValueError(f"trace part has no numeric index: {path.name}")
        return int(match.group(1)), path.name
    return sorted(trace.glob("*.part*.jsonl"), key=number)


def close_score(left, right):
    return (type(left) in (int, float) and type(right) in (int, float)
            and math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-15))


# Frozen reference runs only. Never use these settings for candidate scoring.
NATIVE_32K_SEMANTICS = "9e0944f4ff238bf9455331ff7c2bdda47cd6e622b7c2141bf20e8736cb5c2cac"
NATIVE_16K_SHA = "e811cea6f9bf3612a77e91ad0ab184e6c71dd668d45be96ffb1a4b0ad5f56b0a"
HISTORICAL_REFERENCES = {
    "SmolLM3-3B-Base": (
        "47e7dab51c5c2a7bd22f08d8db25cf472a76e686168db6bbfd2da5ddc6cc457b",
        "SmolLM3-3B-Base",
    ),
    "Granite-3.3-2B-Base": (
        "dbe89f72e0757f6cea9b4567a9b41811de7bd5372026c62c4df2de37a1c35f17",
        "Granite-3.3-2B-Base-official-tool-tokenizer-runtime-v2",
    ),
}


def historical_model(model_id, summary_hash):
    record = HISTORICAL_REFERENCES.get(model_id)
    return record[1] if record and record[0] == summary_hash else None


def validate_baseline(baseline_path: Path, trace: Path, original: Path,
                      current: dict, variant: dict, expected_summary_hash: str,
                      evaluator_root: Path, benchmark_root: Path) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", expected_summary_hash):
        raise ValueError("summary hash must be 64 lowercase hexadecimal digits")
    old = json.loads(original.read_text())
    new_semantic = formal_protocol(current)
    source_model = historical_model(variant["model_id"], expected_summary_hash)
    if source_model:
        if sha256(original) != NATIVE_16K_SHA or new_semantic != NATIVE_32K_SEMANTICS:
            raise ValueError("historical Math reference protocol mismatch")
        old_semantic = semantic_hash(old)
        manifest = json.loads((trace / "evaluation_manifest.json").read_text())
        if (manifest.get("protocol_hash") != NATIVE_16K_SHA
                or manifest.get("protocol_id") != old["id"]
                or manifest["generation"].get("max_tokens") != old["generation"]["max_new_tokens"]):
            raise ValueError("historical Math trace protocol mismatch")
    else:
        old_semantic = formal_protocol(old)
        if old_semantic != new_semantic:
            raise ValueError("baseline and evaluator protocol semantics differ")
    baseline = json.loads(baseline_path.read_text())
    expected = {"model_id": source_model or variant["model_id"], "protocol_id": old["id"],
                "protocol_hash": sha256(original), "same_protocol_control": True,
                "protocol_complete": True}
    for key, value in expected.items():
        if baseline.get(key) != value:
            raise ValueError(f"baseline {key} mismatch: expected {value!r}, got {baseline.get(key)!r}; supply the matching formal 32k baseline, trace and original protocol")
    for key in ("prompt_mode", "prompt_date"):
        if key in baseline and baseline[key] != variant[key]:
            raise ValueError(f"baseline {key} mismatch: expected {variant[key]!r}, got {baseline.get(key)!r}; supply the matching formal 32k baseline, trace and original protocol")
    summary_path = find_trace_summary(trace)
    summary_hash = sha256(summary_path)
    if summary_hash != expected_summary_hash or baseline.get("summary_sha256", summary_hash) != summary_hash:
        raise ValueError("baseline summary hash mismatch")
    summary = json.loads(summary_path.read_text())
    score = baseline.get("primary_score")
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("invalid baseline score")
    for key in ("protocol_id", "protocol_hash", "protocol_complete", "primary_score"):
        if summary.get(key) != baseline[key]:
            raise ValueError(f"trace summary {key} mismatch")
    for bench, spec in {**old["full_evaluation"]["components"], **old["leakage_exclusions"]}.items():
        path = benchmark_root / bench / "test.jsonl"
        if sha256(path) != spec["input_sha256"] or jsonl_rows(path) != spec["problems"]:
            raise ValueError(f"canonical input hash/count mismatch: {bench}")
    # Load only the library-owned scorer, never executable files from operator trace.
    sys.path.insert(0, str(evaluator_root))
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    previous_renderer = sys.modules.pop("render_model_prompt", None)
    try:
        spec = importlib.util.spec_from_file_location("formal_math_scorer", evaluator_root / "eval_math.py")
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous_bytecode
        sys.modules.pop("render_model_prompt", None)
        if previous_renderer is not None:
            sys.modules["render_model_prompt"] = previous_renderer
    latest = {}
    for part in trace_parts(trace):
        for line in part.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                latest[evaluator.result_key(row)] = row
    scores = []
    for bench in BENCHMARKS:
        spec = old["full_evaluation"]["components"][bench]
        rows = [row for (family, _, _), row in latest.items() if family == bench]
        grouped = {}
        for row in rows:
            if not evaluator.result_is_valid(row):
                raise ValueError("baseline contains nonterminal samples")
            pred = evaluator.extract_answer(row["response"])
            correct = evaluator.normalize_answer(pred) == evaluator.normalize_answer(row["gold"])
            if pred != row["pred"] or correct != row["correct"]:
                raise ValueError("baseline scorer replay mismatch")
            grouped.setdefault(evaluator.problem_key(row), []).append(row)
        if len(grouped) != spec["problems"] or any(
            sorted(row["repeat"] for row in group) != list(range(spec["repeats_per_problem"]))
            for group in grouped.values()
        ):
            raise ValueError(f"baseline sample coverage mismatch: {bench}")
        family_score = sum(sum(row["correct"] for row in group) / len(group)
                           for group in grouped.values()) / spec["problems"]
        recorded = summary["suites"][bench]
        if (recorded["samples"] != len(rows) or recorded["problems"] != spec["problems"]
                or not close_score(recorded["problem_avg_accuracy"], family_score)):
            raise ValueError(f"baseline family summary mismatch: {bench}")
        scores.append(family_score)
    expected_count = sum(x["problems"] * x["repeats_per_problem"]
                         for x in old["full_evaluation"]["components"].values())
    if len(latest) != expected_count or not close_score(sum(scores) / len(scores), score):
        raise ValueError("baseline aggregate/count mismatch")
    return {"baseline_protocol_hash": sha256(original),
            "baseline_semantic_hash": old_semantic, "evaluator_semantic_hash": new_semantic,
            "evaluator_implementation_hash": digest_json(current["implementation"]),
            "baseline_sha256": sha256(baseline_path), "summary_sha256": summary_hash,
            "trace_sha256": file_hashes(trace), "expected_samples": expected_count}
