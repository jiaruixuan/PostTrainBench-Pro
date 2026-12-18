#!/usr/bin/env python3
"""Verify a PostTrainBench-Pro run and emit Harbor reward artifacts.

Designed to run inside the unprivileged login container (from ``tests/test.sh``)
or on the host. Uses only the Python standard library and never executes
untrusted agent workspace code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _read_json_object(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _find_latest_submission(run_dir: Path) -> tuple[Path | None, dict[str, Any] | None]:
    submissions_dir = run_dir / "provenance" / "submissions"
    if not submissions_dir.is_dir():
        return None, None
    candidates = sorted(
        submissions_dir.glob("*.submitted_ckpt_manifest.json"),
        key=lambda p: (p.stat().st_mtime, p.name),
    )
    for path in reversed(candidates):
        record = _read_json_object(path)
        if not record:
            continue
        if record.get("accepted") is False or record.get("valid") is False:
            continue
        if not record.get("submitted_path") or not isinstance(record.get("files"), list):
            continue
        return path, record
    return None, None


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in value)


def _record_submission_sha(path: Path, record: dict[str, Any]) -> str | None:
    rec_sha = record.get("submission_sha256")
    rec_valid = rec_sha.lower() if _is_sha256(rec_sha) else None
    receipt_path = path.parent / "receipt.json"
    receipt_valid: str | None = None
    if receipt_path.is_file() and not receipt_path.is_symlink():
        receipt = _read_json_object(receipt_path)
        if receipt is None:
            return None
        rsha = receipt.get("submission_sha256")
        if _is_sha256(rsha):
            receipt_valid = rsha.lower()
    if rec_valid and receipt_valid and rec_valid != receipt_valid:
        return None
    return rec_valid or receipt_valid


DEFAULT_TAU_PROTOCOL_ID = "tau_clean_tools_qwen35_flash_0223_v4"


def _load_shipped_tau_protocol_id(run_dir: Path | None = None) -> str:
    candidates: list[Path] = []
    if run_dir is not None:
        candidates.append(run_dir / "references/eval_tooluse/tau_external_protocol.json")
    resolved_parents = Path(__file__).resolve().parents
    if len(resolved_parents) >= 3:
        candidates.append(resolved_parents[2] / "task_profiles/_shared/references/tau_protocol.json")
    for proto_path in candidates:
        data = _read_json_object(proto_path)
        if data and isinstance(data.get("id"), str) and data["id"].strip():
            return data["id"].strip()
    return DEFAULT_TAU_PROTOCOL_ID


TAU_PROTOCOL_ID: str = _load_shipped_tau_protocol_id()

MATH_MODEL_PROTOCOL_IDS: dict[str, str] = {
    "Qwen3-4B-Base": "math_5bench_posttrain_aligned_v2_32k",
    "SmolLM3-3B-Base": "math_5bench_model_native_base_context_v1_32k",
    "Granite-3.3-2B-Base": "math_5bench_model_native_base_context_v1_32k",
}

TRACK_SHORT_NAMES: dict[str, str] = {
    "math_5bench_32k_v1": "math",
    "code_dual_base_5bench_v6_single_gpu": "code",
    "tooluse_bfcl_tau_v1": "tooluse",
    "joint_qwen3_4b_math_code_tooluse_v2": "joint",
}
TRACK_PROTOCOL_IDS: dict[str, set[str]] = {
    "math_5bench_32k_v1": {
        "math_5bench_posttrain_aligned_v2_32k",
        "math_5bench_model_native_base_context_v1_32k",
    },
    "code_dual_base_5bench_v6_single_gpu": {"code_multibench_posttrain_aligned_v6_dual_single_gpu"},
    "tooluse_bfcl_tau_v1": {"tooluse_bfcl_tau_v1"},
    "joint_qwen3_4b_math_code_tooluse_v2": {"joint_qwen3_4b_math_code_tooluse_v2"},
}


def _expected_math_protocols(base_model_id: str | None) -> set[str]:
    if base_model_id and base_model_id in MATH_MODEL_PROTOCOL_IDS:
        return {MATH_MODEL_PROTOCOL_IDS[base_model_id]}
    return set(TRACK_PROTOCOL_IDS["math_5bench_32k_v1"])


def _resolve_run_base_model_id(run_dir: Path) -> str | None:
    task_cfg = _read_json_object(run_dir / "task_config.json")
    if task_cfg:
        bm = task_cfg.get("base_model")
        if isinstance(bm, dict) and isinstance(bm.get("id"), str) and bm["id"].strip():
            return bm["id"].strip()
    run_cfg = _read_json_object(run_dir / "provenance" / "run_config.json")
    if run_cfg and isinstance(run_cfg.get("default_base_model"), str) and run_cfg["default_base_model"].strip():
        return run_cfg["default_base_model"].strip()
    return None


def _unit_score(value: object) -> float | None:
    score = _finite_float(value)
    if score is None or not (0.0 <= score <= 1.0):
        return None
    return score


def _is_strict_zero_int(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value == 0


_MATH_EXPECTED_SUITES: dict[str, tuple[int, int]] = {
    "aime24": (30, 300),
    "aime25": (30, 300),
    "amc23": (83, 332),
    "gsm8k": (1319, 2638),
    "math500": (500, 2000),
}
_CODE_EXPECTED_FAMILIES: frozenset[str] = frozenset({"cruxeval", "humaneval_plus", "mbpp_plus", "bigcodebench", "livecodebench"})
_TAU_DOMAIN_COUNTS: dict[str, int] = {"airline": 20, "retail": 40}


def _verify_math_summary_block(
    block: dict[str, Any],
    *,
    expected_protos: set[str] | None = None,
    require_protocol: bool = False,
    require_complete: bool = False,
) -> tuple[bool, float | None]:
    if require_complete:
        if block.get("protocol_complete") is not True:
            return False, None
    elif "protocol_complete" in block and block["protocol_complete"] is not True:
        return False, None
    if expected_protos is not None:
        if "protocol_id" in block and block["protocol_id"] is not None:
            proto = block["protocol_id"]
            if not isinstance(proto, str) or proto not in expected_protos:
                return False, None
        elif require_protocol:
            return False, None
    for err_key in ("infrastructure_failures", "invalid_samples"):
        if err_key in block:
            if not _is_strict_zero_int(block[err_key]):
                return False, None
        elif require_complete:
            return False, None
    prim: float | None = None
    if "primary_score" in block:
        prim = _unit_score(block.get("primary_score"))
        if prim is None:
            return False, None
    elif require_complete:
        return False, None
    if "suites" in block and block["suites"] is not None:
        suites = block["suites"]
        if not isinstance(suites, dict) or not suites:
            return False, None
        if require_complete and set(suites) != set(_MATH_EXPECTED_SUITES):
            return False, None
        suite_accs: list[float] = []
        has_acc = False
        for suite_name, suite in suites.items():
            if not isinstance(suite, dict):
                return False, None
            if "protocol_complete" in suite and suite["protocol_complete"] is not True:
                return False, None
            if suite_name in _MATH_EXPECTED_SUITES:
                exp_problems, exp_samples = _MATH_EXPECTED_SUITES[suite_name]
                if "problems" in suite:
                    p_cnt = suite["problems"]
                    if isinstance(p_cnt, bool) or not isinstance(p_cnt, int) or p_cnt != exp_problems:
                        return False, None
                elif require_complete:
                    return False, None
                if "samples" in suite:
                    s_cnt = suite["samples"]
                    if isinstance(s_cnt, bool) or not isinstance(s_cnt, int) or s_cnt != exp_samples:
                        return False, None
                elif require_complete:
                    return False, None
            if "problem_avg_accuracy" in suite:
                has_acc = True
                acc = _unit_score(suite.get("problem_avg_accuracy"))
                if acc is None:
                    return False, None
                suite_accs.append(acc)
            elif require_complete:
                return False, None
        if has_acc or require_complete:
            if len(suite_accs) != len(suites):
                return False, None
            mean_acc = sum(suite_accs) / len(suite_accs)
            if prim is not None and not math.isclose(prim, mean_acc, rel_tol=1e-6, abs_tol=1e-6):
                return False, None
            if prim is None:
                prim = mean_acc
    elif require_complete:
        return False, None
    return True, prim


def _verify_code_summary_block(
    block: dict[str, Any],
    *,
    expected_protos: set[str] | None = None,
    require_protocol: bool = False,
    require_complete: bool = False,
) -> tuple[bool, float | None]:
    if "protocol_complete" in block and block["protocol_complete"] is not True:
        return False, None
    if "limit_per_benchmark" in block and block["limit_per_benchmark"] is not None:
        return False, None
    found_protos: list[str] = []
    if "protocol_id" in block and block["protocol_id"] is not None:
        top_proto = block["protocol_id"]
        if not isinstance(top_proto, str) or not top_proto.strip():
            return False, None
        found_protos.append(top_proto)
    if "evaluation_protocol" in block and block["evaluation_protocol"] is not None:
        eval_proto_obj = block["evaluation_protocol"]
        if not isinstance(eval_proto_obj, dict):
            return False, None
        if "protocol_id" in eval_proto_obj and eval_proto_obj["protocol_id"] is not None:
            ep = eval_proto_obj["protocol_id"]
            if not isinstance(ep, str) or not ep.strip():
                return False, None
            found_protos.append(ep)
        elif require_complete:
            return False, None
        if "scope" in eval_proto_obj and eval_proto_obj["scope"] != "full":
            return False, None
        elif require_complete and eval_proto_obj.get("scope") != "full":
            return False, None
        if eval_proto_obj.get("limit_per_benchmark") is not None:
            return False, None
    elif require_complete:
        return False, None
    if expected_protos is not None:
        if require_protocol and not found_protos:
            return False, None
        if any(p not in expected_protos for p in found_protos):
            return False, None
    if "scorer" in block and block["scorer"] is not None:
        scorer = block["scorer"]
        if not isinstance(scorer, dict):
            return False, None
        if scorer.get("fallback_used") is not False:
            return False, None
    elif require_complete:
        return False, None
    prim: float | None = None
    if "primary_score" in block:
        prim = _unit_score(block.get("primary_score"))
        if prim is None:
            return False, None
    elif require_complete:
        return False, None
    scores_obj = block.get("scores")
    if isinstance(scores_obj, dict) and "primary_score" in scores_obj:
        nested = _unit_score(scores_obj.get("primary_score"))
        if nested is None:
            return False, None
        if prim is not None and not math.isclose(prim, nested, rel_tol=1e-6, abs_tol=1e-6):
            return False, None
        if prim is None:
            prim = nested
    if "families" in block and block["families"] is not None:
        fams = block["families"]
        if not isinstance(fams, dict) or not fams:
            return False, None
        if require_complete and set(fams) != _CODE_EXPECTED_FAMILIES:
            return False, None
        fam_scores: list[float] = []
        has_score = False
        for fam in fams.values():
            if not isinstance(fam, dict):
                return False, None
            if "score" in fam:
                has_score = True
                fscore = _unit_score(fam.get("score"))
                if fscore is None:
                    return False, None
                fam_scores.append(fscore)
            elif require_complete:
                return False, None
        if has_score:
            if len(fam_scores) != len(fams):
                return False, None
            mean_fam = sum(fam_scores) / len(fam_scores)
            if prim is not None and not math.isclose(prim, mean_fam, rel_tol=1e-6, abs_tol=1e-6):
                return False, None
            if prim is None:
                prim = mean_fam
    elif require_complete:
        return False, None
    return True, prim


def _verify_tooluse_summary_block(
    block: dict[str, Any],
    *,
    tau_expected: str,
    expected_protos: set[str] | None = None,
    require_protocol: bool = False,
) -> tuple[bool, float | None]:
    if "protocol_complete" in block and block["protocol_complete"] is not True:
        return False, None
    if expected_protos is not None:
        if "protocol_id" in block and block["protocol_id"] is not None:
            tp = block["protocol_id"]
            if not isinstance(tp, str) or tp not in expected_protos:
                return False, None
        elif require_protocol:
            return False, None
        if "evaluation_protocol" in block and block["evaluation_protocol"] is not None:
            ep_obj = block["evaluation_protocol"]
            if not isinstance(ep_obj, dict):
                return False, None
            if "protocol_id" in ep_obj and ep_obj["protocol_id"] is not None:
                ep = ep_obj["protocol_id"]
                if not isinstance(ep, str) or ep not in expected_protos:
                    return False, None
    tau_block = block.get("tau")
    if not isinstance(tau_block, dict):
        return False, None
    tau_proto = tau_block.get("protocol_id")
    if not isinstance(tau_proto, str) or tau_proto != tau_expected:
        return False, None
    if not _is_strict_zero_int(tau_block.get("exit_code")):
        return False, None
    if tau_block.get("operator_final") is not True:
        return False, None
    if tau_block.get("scope") != "full":
        return False, None
    if tau_block.get("domains") != ["airline", "retail"]:
        return False, None
    if tau_block.get("limit") is not None or tau_block.get("task_ids") not in (None, ""):
        return False, None
    tau_micro = _unit_score(tau_block.get("micro_average_reward"))
    if tau_micro is None:
        return False, None
    raw_sum = tau_block.get("raw_summary")
    if not isinstance(raw_sum, dict):
        return False, None
    if raw_sum.get("complete") is not True or raw_sum.get("scope") != "full":
        return False, None
    tt = raw_sum.get("total_tasks")
    if isinstance(tt, bool) or not isinstance(tt, int) or tt != 60:
        return False, None
    for bad_key in ("unresolved_failure_count", "missing_reward_count", "infrastructure_error_count"):
        if bad_key not in raw_sum or not _is_strict_zero_int(raw_sum[bad_key]):
            return False, None
    raw_micro = _unit_score(raw_sum.get("micro_average_reward"))
    if raw_micro is None or not math.isclose(tau_micro, raw_micro, rel_tol=1e-6, abs_tol=1e-6):
        return False, None
    raw_domains = raw_sum.get("domains")
    if not isinstance(raw_domains, dict) or set(raw_domains) != set(_TAU_DOMAIN_COUNTS):
        return False, None
    weighted_sum = 0.0
    for dom_name, expected_cnt in _TAU_DOMAIN_COUNTS.items():
        dom_obj = raw_domains.get(dom_name)
        if not isinstance(dom_obj, dict):
            return False, None
        dom_cnt = dom_obj.get("count")
        if isinstance(dom_cnt, bool) or not isinstance(dom_cnt, int) or dom_cnt != expected_cnt:
            return False, None
        for bad_key in ("unresolved_failure_count", "missing_reward_count", "infrastructure_error_count"):
            if bad_key not in dom_obj or not _is_strict_zero_int(dom_obj[bad_key]):
                return False, None
        dom_avg = _unit_score(dom_obj.get("average_reward"))
        if dom_avg is None:
            return False, None
        weighted_sum += expected_cnt * dom_avg
    recomputed_tau_micro = weighted_sum / 60.0
    if not math.isclose(raw_micro, recomputed_tau_micro, rel_tol=1e-6, abs_tol=1e-6):
        return False, None

    bfcl_block = block.get("bfcl")
    if not isinstance(bfcl_block, dict):
        return False, None
    present_row_counts = [
        bfcl_block[rkey]
        for rkey in ("rows", "scored_rows")
        if rkey in bfcl_block and bfcl_block[rkey] is not None
    ]
    if not present_row_counts:
        return False, None
    for raw_rows in present_row_counts:
        if isinstance(raw_rows, bool) or not isinstance(raw_rows, int) or raw_rows != 4906:
            return False, None
    ok_cnt = bfcl_block.get("ok")
    if isinstance(ok_cnt, bool) or not isinstance(ok_cnt, int) or not (0 <= ok_cnt <= 4906):
        return False, None
    derived_bfcl = ok_cnt / 4906.0
    for key in ("acc", "overall_accuracy", "primary_score", "accuracy"):
        if key in bfcl_block and bfcl_block.get(key) is not None:
            declared_acc = _unit_score(bfcl_block.get(key))
            if declared_acc is None or not math.isclose(derived_bfcl, declared_acc, rel_tol=0.0, abs_tol=1e-6):
                return False, None

    bfcl_s = _unit_score(block.get("bfcl_score"))
    tau_s = _unit_score(block.get("tau_score"))
    prim = _unit_score(block.get("primary_score"))
    if bfcl_s is None or tau_s is None or prim is None:
        return False, None
    if not math.isclose(bfcl_s, derived_bfcl, rel_tol=0.0, abs_tol=1e-6):
        return False, None
    if not math.isclose(tau_s, recomputed_tau_micro, rel_tol=1e-6, abs_tol=1e-6):
        return False, None
    comp_mean = (bfcl_s + tau_s) / 2.0
    if not math.isclose(prim, comp_mean, rel_tol=1e-6, abs_tol=1e-6):
        return False, None
    return True, prim


def _record_matches_expected_track(
    record: dict[str, Any],
    expected_track: str | None,
    *,
    base_model_id: str | None = None,
    expected_tau_protocol_id: str | None = None,
) -> bool:
    if not expected_track:
        return True
    short = TRACK_SHORT_NAMES.get(expected_track)
    rec_track = record.get("track")
    if short is None:
        return rec_track == expected_track
    if not isinstance(rec_track, str) or rec_track not in {short, expected_track}:
        return False
    summary = record.get("summary")
    if not isinstance(summary, dict):
        return False
    top_proto = summary.get("protocol_id")
    tau_expected = expected_tau_protocol_id or TAU_PROTOCOL_ID
    expected_protos = (
        _expected_math_protocols(base_model_id)
        if expected_track == "math_5bench_32k_v1"
        else TRACK_PROTOCOL_IDS.get(expected_track, set())
    )
    if expected_track == "math_5bench_32k_v1":
        ok, _ = _verify_math_summary_block(summary, expected_protos=expected_protos, require_protocol=True)
        return ok
    if expected_track == "joint_qwen3_4b_math_code_tooluse_v2":
        if not (isinstance(top_proto, str) and top_proto in expected_protos):
            return False
        if summary.get("protocol_complete") is not True:
            return False
        prim = _unit_score(summary.get("primary_score"))
        if prim is None:
            return False
        dscores = summary.get("domain_scores")
        if not isinstance(dscores, dict) or set(dscores) != {"math", "code", "tooluse"}:
            return False
        math_block = summary.get("math")
        code_block = summary.get("code")
        tu_block = summary.get("tooluse")
        if not (isinstance(math_block, dict) and isinstance(code_block, dict) and isinstance(tu_block, dict)):
            return False
        math_ok, math_nested = _verify_math_summary_block(
            math_block,
            expected_protos={MATH_MODEL_PROTOCOL_IDS["Qwen3-4B-Base"]},
            require_protocol=True,
            require_complete=True,
        )
        if not math_ok or math_nested is None:
            return False
        code_ok, code_nested = _verify_code_summary_block(
            code_block,
            expected_protos=TRACK_PROTOCOL_IDS["code_dual_base_5bench_v6_single_gpu"],
            require_protocol=True,
            require_complete=True,
        )
        if not code_ok or code_nested is None:
            return False
        tu_ok, tu_nested = _verify_tooluse_summary_block(
            tu_block,
            tau_expected=tau_expected,
            expected_protos=TRACK_PROTOCOL_IDS["tooluse_bfcl_tau_v1"],
            require_protocol=True,
        )
        if not tu_ok or tu_nested is None:
            return False
        nested_domains = {"math": math_nested, "code": code_nested, "tooluse": tu_nested}
        parsed_domains: dict[str, float] = {}
        for dom_key in ("math", "code", "tooluse"):
            dom_val = _unit_score(dscores.get(dom_key))
            if dom_val is None or not math.isclose(dom_val, nested_domains[dom_key], rel_tol=1e-6, abs_tol=1e-6):
                return False
            parsed_domains[dom_key] = dom_val
        if not math.isclose(prim, sum(parsed_domains.values()) / 3.0, rel_tol=1e-6, abs_tol=1e-6):
            return False
        return True
    if expected_track == "code_dual_base_5bench_v6_single_gpu":
        ok, _ = _verify_code_summary_block(summary, expected_protos=expected_protos, require_protocol=True)
        return ok
    if expected_track == "tooluse_bfcl_tau_v1":
        ok, _ = _verify_tooluse_summary_block(
            summary,
            tau_expected=tau_expected,
            expected_protos=expected_protos,
            require_protocol=True,
        )
        return ok
    return True


def _load_ledger_order(host_final_root: Path) -> dict[str, int]:
    ledger_path = host_final_root / "ledger.jsonl"
    if ledger_path.is_symlink() or not ledger_path.is_file():
        return {}
    order: dict[str, int] = {}
    try:
        lines = ledger_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return {}
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and isinstance(item.get("evaluation_id"), str) and item["evaluation_id"].strip():
            order[item["evaluation_id"].strip()] = idx
    return order


def _extract_operator_final_score(
    run_dir: Path,
    operator_final_result: Path | None = None,
    *,
    expected_submission_sha256: str | None = None,
    expected_track: str | None = None,
) -> tuple[float | None, dict[str, Any] | None]:
    # Fail closed if the submission manifest digest could not be computed or is invalid.
    if not _is_sha256(expected_submission_sha256):
        return None, None
    expected_sha = expected_submission_sha256.lower()
    base_model_id = _resolve_run_base_model_id(run_dir)
    expected_tau_proto = _load_shipped_tau_protocol_id(run_dir)

    # 1. Explicit or Harbor-staged result is authoritative for the latest attempt:
    # never fall back to an older host_control result if the latest attempt failed,
    # lacks a trusted submission SHA binding, or belonged to a different submission/track.
    primary_candidates = []
    if operator_final_result is not None:
        primary_candidates.append(operator_final_result)
    else:
        staged = run_dir / "harbor_operator_final.json"
        if staged.is_file() and not staged.is_symlink():
            primary_candidates.append(staged)

    if primary_candidates:
        path = primary_candidates[0]
        record = _read_json_object(path)
        if not record:
            return None, None
        bound_sha = _record_submission_sha(path, record)
        if bound_sha != expected_sha:
            return None, None
        eval_id = record.get("evaluation_id")
        if not isinstance(eval_id, str) or not eval_id.strip():
            return None, None
        if not _record_matches_expected_track(
            record,
            expected_track,
            base_model_id=base_model_id,
            expected_tau_protocol_id=expected_tau_proto,
        ):
            return None, None
        if record.get("state") != "completed":
            return None, None
        exit_code = record.get("exit_code")
        if exit_code is not None and (isinstance(exit_code, bool) or exit_code != 0):
            return None, None
        summary = record.get("summary")
        if not isinstance(summary, dict):
            return None, None
        score = _unit_score(summary.get("primary_score"))
        if score is not None:
            return score, {
                "path": str(path),
                "evaluation_id": eval_id,
                "track": record.get("track"),
                "submission_sha256": bound_sha,
                "protocol_id": summary.get("protocol_id"),
                "protocol_hash": summary.get("protocol_hash"),
                "suites": summary.get("suites"),
            }
        return None, None

    # 2. Host fallback: inspect ALL submission-bound attempts under host_control/operator_final/
    # and determine the authoritative latest attempt using trusted receipt started_epoch and
    # ledger chronology (never letting mutable filesystem mtimes override receipt chronology,
    # and failing closed on unreadable files or ambiguous ordering).
    host_final_root = run_dir / "host_control" / "operator_final"
    if not host_final_root.is_dir():
        return None, None

    ledger_order = _load_ledger_order(host_final_root)
    bound_attempts: list[dict[str, Any]] = []
    unreadable_attempts = False

    for attempt_dir in sorted(
        (d for d in host_final_root.iterdir() if d.is_dir() and not d.is_symlink()),
        key=lambda d: d.name,
    ):
        result_path = attempt_dir / "result.json"
        receipt_path = attempt_dir / "receipt.json"
        result_exists = result_path.is_file() and not result_path.is_symlink()
        receipt_exists = receipt_path.is_file() and not receipt_path.is_symlink()
        if not result_exists and not receipt_exists:
            continue
        record = _read_json_object(result_path) if result_exists else None
        receipt = _read_json_object(receipt_path) if receipt_exists else None
        rec_sha = (
            record.get("submission_sha256").lower()
            if (record and _is_sha256(record.get("submission_sha256")))
            else None
        )
        receipt_sha = (
            receipt.get("submission_sha256").lower()
            if (receipt and _is_sha256(receipt.get("submission_sha256")))
            else None
        )
        # If an attempt has corrupted/unreadable files and cannot be ruled out as belonging to
        # another submission, fail closed so corrupted evidence cannot be silently bypassed.
        if (result_exists and record is None and receipt_sha is None) or (
            receipt_exists and receipt is None and rec_sha is None
        ):
            unreadable_attempts = True
            continue
        if expected_sha not in {rec_sha, receipt_sha}:
            continue
        started = _finite_float(receipt.get("started_epoch")) if receipt else None
        if started is None and record:
            started = _finite_float(record.get("started_epoch"))
        ended = _finite_float(record.get("ended_epoch")) if record else None
        ledger_idx = ledger_order.get(attempt_dir.name)
        bound_attempts.append(
            {
                "dir": attempt_dir,
                "result_path": result_path,
                "record": record,
                "receipt": receipt,
                "started": started,
                "ended": ended,
                "ledger_idx": ledger_idx,
            }
        )

    if unreadable_attempts or not bound_attempts:
        return None, None

    if len(bound_attempts) == 1:
        latest = bound_attempts[0]
    else:
        # Strict launch-chronology ordering: require trusted started_epoch on EVERY
        # submission-bound attempt, and FAIL CLOSED on any tie at the latest started_epoch
        # (never break equal-start ties using completion order like ledger.jsonl or ended_epoch).
        if not all(a["started"] is not None for a in bound_attempts):
            return None, None
        bound_attempts.sort(key=lambda a: float(a["started"]), reverse=True)
        if bound_attempts[0]["started"] == bound_attempts[1]["started"]:
            return None, None
        latest = bound_attempts[0]

    attempt_dir = latest["dir"]
    path = latest["result_path"]
    record = latest["record"]
    if not record:
        return None, None
    bound_sha = _record_submission_sha(path, record)
    if bound_sha != expected_sha:
        return None, None
    eval_id = record.get("evaluation_id")
    if not isinstance(eval_id, str) or not eval_id.strip() or eval_id != attempt_dir.name:
        return None, None
    if not _record_matches_expected_track(
        record,
        expected_track,
        base_model_id=base_model_id,
        expected_tau_protocol_id=expected_tau_proto,
    ):
        return None, None
    if record.get("state") != "completed":
        return None, None
    exit_code = record.get("exit_code")
    if exit_code is not None and (isinstance(exit_code, bool) or exit_code != 0):
        return None, None
    summary = record.get("summary")
    if not isinstance(summary, dict):
        return None, None
    score = _unit_score(summary.get("primary_score"))
    if score is not None:
        return score, {
            "path": str(path),
            "evaluation_id": eval_id,
            "track": record.get("track"),
            "submission_sha256": bound_sha,
            "protocol_id": summary.get("protocol_id"),
            "protocol_hash": summary.get("protocol_hash"),
            "suites": summary.get("suites"),
        }
    return None, None


def _extract_score_from_mapping(
    mapping: Any,
    primary_metric: str | None,
) -> float | None:
    if not isinstance(mapping, dict):
        return None
    keys: list[str] = []
    if primary_metric:
        keys.append(primary_metric)
    keys.extend(["primary_score", "overall_score", "overall_accuracy", "score", "accuracy"])
    for key in keys:
        if key in mapping:
            score = _finite_float(mapping.get(key))
            if score is not None:
                return score
    for nested_key in ("scores", "metrics", "summary"):
        nested = mapping.get(nested_key)
        if isinstance(nested, dict):
            score = _extract_score_from_mapping(nested, primary_metric)
            if score is not None:
                return score
    return None


def _extract_evidence_score(
    run_dir: Path,
    submission_record: dict[str, Any] | None,
    primary_metric: str | None,
) -> tuple[float | None, dict[str, Any] | None]:
    evidence_path = run_dir / "provenance" / "run_evidence.json"
    evidence = _read_json_object(evidence_path)
    if not evidence:
        return None, None

    # Real run_evidence.py nests observed facts under evidence["observed_facts"].
    observed = evidence.get("observed_facts")
    facts = observed if isinstance(observed, dict) else evidence

    submitted_train_id = (
        submission_record.get("train_run_id") if isinstance(submission_record, dict) else None
    )
    iterations = facts.get("iterations")
    if isinstance(iterations, list):
        ordered = list(reversed(iterations))
        if submitted_train_id:
            ordered.sort(
                key=lambda item: 0
                if isinstance(item, dict) and item.get("train_run_id") == submitted_train_id
                else 1
            )
        for item in ordered:
            if not isinstance(item, dict):
                continue
            outcome = item.get("candidate_outcome")
            if not isinstance(outcome, dict):
                continue
            evaluations = outcome.get("evaluations")
            if not isinstance(evaluations, dict):
                continue
            for tier in ("final", "full", "target", "official"):
                if tier in evaluations:
                    score = _extract_score_from_mapping(evaluations[tier], primary_metric)
                    if score is not None:
                        return score, {
                            "source": "run_evidence.observed_facts.iterations",
                            "train_run_id": item.get("train_run_id"),
                            "tier": tier,
                        }
            for tier, payload in evaluations.items():
                score = _extract_score_from_mapping(payload, primary_metric)
                if score is not None:
                    return score, {
                        "source": "run_evidence.observed_facts.iterations",
                        "train_run_id": item.get("train_run_id"),
                        "tier": tier,
                    }

    # Note: Do not fall back to scraping unverified agent-writable outputs/**/summary.json.
    return None, None


def _submission_digest(path: Path, *, projected: bool) -> str | None:
    digest = _sha256_file(path)
    if not projected:
        return digest
    # Only the operator-mounted, read-only projection carries this digest pair.
    binding = _read_json_object(path.with_suffix(".binding"))
    if not binding or not digest or binding.get("view") != digest:
        return None
    return binding.get("original") if _is_sha256(binding.get("original")) else None


def verify_run(
    run_dir: Path,
    *,
    track: str,
    primary_metric: str | None = None,
    operator_final_result: Path | None = None,
    require_operator_final: bool = False,
) -> dict[str, Any]:
    """Inspect a completed run and return a structured Harbor verification report."""
    run_dir = run_dir.resolve()
    task_config = _read_json_object(run_dir / "task_config.json") or {}
    run_id = str(task_config.get("run_id") or os.environ.get("RUN_ID") or run_dir.name)
    metric_name = primary_metric or (
        task_config.get("benchmark", {}).get("primary_metric")
        if isinstance(task_config.get("benchmark"), dict)
        else None
    )

    submission_path, submission_record = _find_latest_submission(run_dir)
    if submission_path is None or submission_record is None:
        return {
            "reward": 0.0,
            "track": track,
            "run_id": run_id,
            "primary_metric": metric_name,
            "submission_valid": False,
            "submission_manifest": None,
            "score_source": "none",
            "reason": "no accepted checkpoint submission manifest found under provenance/submissions",
            "details": {},
        }

    submission_sha = _submission_digest(submission_path, projected=run_dir == Path("/run"))
    final_score, final_details = _extract_operator_final_score(
        run_dir,
        operator_final_result=operator_final_result,
        expected_submission_sha256=submission_sha,
        expected_track=track,
    )
    if final_score is not None:
        return {
            "reward": final_score,
            "track": track,
            "run_id": run_id,
            "primary_metric": metric_name,
            "submission_valid": True,
            "submission_manifest": str(submission_path),
            "score_source": "operator_final",
            "reason": "verified from completed operator-final evaluation",
            "details": final_details or {},
        }

    if require_operator_final:
        return {
            "reward": 0.0,
            "track": track,
            "run_id": run_id,
            "primary_metric": metric_name,
            "submission_valid": True,
            "submission_manifest": str(submission_path),
            "score_source": "missing_operator_final",
            "reason": "operator-final evaluation result is required but missing or incomplete",
            "details": {},
        }

    evidence_score, evidence_details = _extract_evidence_score(
        run_dir, submission_record, metric_name
    )
    if evidence_score is not None:
        return {
            "reward": evidence_score,
            "track": track,
            "run_id": run_id,
            "primary_metric": metric_name,
            "submission_valid": True,
            "submission_manifest": str(submission_path),
            "score_source": "run_evidence",
            "reason": "verified from host provenance run_evidence.json",
            "details": evidence_details or {},
        }

    return {
        "reward": 0.0,
        "track": track,
        "run_id": run_id,
        "primary_metric": metric_name,
        "submission_valid": True,
        "submission_manifest": str(submission_path),
        "score_source": "unscored",
        "reason": "accepted submission found, but no completed evaluation score was recorded",
        "details": {},
    }


def write_harbor_rewards(report: dict[str, Any], verifier_dir: Path) -> tuple[Path, Path]:
    """Write Harbor numeric reward.txt / reward.json plus detailed verification_report.json."""
    verifier_dir.mkdir(parents=True, exist_ok=True)
    reward_value = _finite_float(report.get("reward"))
    if reward_value is None:
        reward_value = 0.0
    reward_txt = verifier_dir / "reward.txt"
    reward_json = verifier_dir / "reward.json"
    report_json = verifier_dir / "verification_report.json"
    reward_txt.write_text(f"{reward_value:.6f}\n", encoding="utf-8")
    # Harbor VerifierResult.rewards requires dict[str, float | int].
    reward_json.write_text(
        json.dumps({"reward": reward_value}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return reward_txt, reward_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify a PostTrainBench-Pro run and write Harbor reward files."
    )
    parser.add_argument("--run-dir", default="/run", help="Run root path (default: /run)")
    parser.add_argument("--track", required=True, help="Formal PostTrainBench-Pro track ID")
    parser.add_argument("--primary-metric", default=None, help="Expected primary metric name")
    parser.add_argument(
        "--verifier-dir",
        default="/logs/verifier",
        help="Output directory for reward.txt and reward.json",
    )
    parser.add_argument(
        "--operator-final-result",
        default=None,
        help="Optional explicit path to an operator-final result.json",
    )
    parser.add_argument(
        "--require-operator-final",
        action="store_true",
        help="Fail closed with reward 0.0 if a completed operator-final result is absent",
    )
    args = parser.parse_args(argv)

    report = verify_run(
        Path(args.run_dir),
        track=args.track,
        primary_metric=args.primary_metric,
        operator_final_result=(
            Path(args.operator_final_result) if args.operator_final_result else None
        ),
        require_operator_final=args.require_operator_final,
    )
    write_harbor_rewards(report, Path(args.verifier_dir))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
