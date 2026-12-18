#!/usr/bin/env python3
"""Host-side joint readiness: original scorers plus fixed joint configuration."""
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import traceback
from pathlib import Path


MATH_EXPECTED_SUITES: dict[str, tuple[int, int]] = {
    "amc23": (83, 4),
    "aime24": (30, 10),
    "aime25": (30, 10),
    "math500": (500, 4),
    "gsm8k": (1319, 2),
}
CODE_EXPECTED_EVAL_TOTALS: dict[str, int] = {
    "cruxeval_i": 800,
    "cruxeval_o": 800,
    "humaneval_plus": 164,
    "mbpp_plus": 378,
    "bigcodebench_complete": 1140,
    "bigcodebench_instruct": 1140,
    "livecodebench_release_latest": 1055,
}
CODE_ANSWER_FILENAMES: dict[str, tuple[str, ...]] = {
    "cruxeval_i": ("cruxeval_i.jsonl",),
    "cruxeval_o": ("cruxeval_o.jsonl",),
    "humaneval_plus": ("humaneval_plus.jsonl",),
    "mbpp_plus": ("mbpp_plus.jsonl",),
    "bigcodebench_complete": ("bigcodebench_complete.jsonl", "complete.jsonl"),
    "bigcodebench_instruct": ("bigcodebench_instruct.jsonl", "instruct.jsonl"),
    "livecodebench_release_latest": ("livecodebench_release_latest.jsonl",),
}
CODE_ANSWER_ID_KEYS: dict[str, str] = {
    "cruxeval_i": "sample_id",
    "cruxeval_o": "sample_id",
    "humaneval_plus": "task_id",
    "mbpp_plus": "task_id",
    "bigcodebench_complete": "task_id",
    "bigcodebench_instruct": "task_id",
    "livecodebench_release_latest": "question_id",
}
BFCL_EXPECTED_ROWS = 4906
BFCL_CATEGORY_COUNTS: dict[str, int] = {
    "irrelevance": 240,
    "live_irrelevance": 884,
    "live_multiple": 1053,
    "live_parallel": 16,
    "live_parallel_multiple": 24,
    "live_relevance": 16,
    "live_simple": 258,
    "memory_kv": 155,
    "memory_rec_sum": 155,
    "memory_vector": 155,
    "multi_turn_base": 200,
    "multi_turn_long_context": 200,
    "multi_turn_miss_func": 200,
    "multi_turn_miss_param": 200,
    "multiple": 200,
    "parallel": 200,
    "parallel_multiple": 200,
    "simple_java": 100,
    "simple_javascript": 50,
    "simple_python": 400,
}
TAU_EXPECTED_COUNTS: dict[str, int] = {"airline": 20, "retail": 40}
def _load_tau_classifier():
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "eval_tooluse/summarize_tau_full.py",
        here.parents[3] / "_shared/references/eval_tooluse_four_gpu/summarize_tau_full.py",
    ]
    path = next((p for p in candidates if p.is_file() and not p.is_symlink()), None)
    if path is None:
        raise RuntimeError(f"missing canonical summarize_tau_full.py (checked {candidates})")
    spec = importlib.util.spec_from_file_location("_ptbp_joint_summarize_tau_full", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load Tau classifier module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TAU_CLASSIFIER = _load_tau_classifier()
TAU_NORMAL_TERMINATIONS = _TAU_CLASSIFIER.TAU_NORMAL_TERMINATIONS
TAU_PROTOCOL_ZERO_TERMINATIONS = _TAU_CLASSIFIER.TAU_PROTOCOL_ZERO_TERMINATIONS
TAU_OVERFLOW_TERMINATIONS = _TAU_CLASSIFIER.TAU_OVERFLOW_TERMINATIONS
TAU_INFRA_TERMINATIONS = _TAU_CLASSIFIER.TAU_INFRA_TERMINATIONS
TAU_KNOWN_TERMINATIONS = _TAU_CLASSIFIER.TAU_KNOWN_TERMINATIONS
is_context_overflow_error = _TAU_CLASSIFIER.is_context_overflow_error
_tau_trace_container_error = _TAU_CLASSIFIER._tau_container_error
_tau_trace_sim_is_context_overflow = _TAU_CLASSIFIER._tau_sim_is_context_overflow
_tau_trace_sim_has_explicit_infra_error = _TAU_CLASSIFIER._tau_sim_has_explicit_infra_error
_extract_tau_reward_status = _TAU_CLASSIFIER._extract_tau_reward_status
_extract_tau_reward_value = _TAU_CLASSIFIER._extract_tau_reward_value


def _require_unit_score(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid {label}: {value!r}")
    score = float(value)
    if not math.isfinite(score) or not (0.0 <= score <= 1.0):
        raise ValueError(f"out-of-range {label}: {score!r}")
    return score


def _strict_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"invalid integer {label}: {value!r}")
    return value


def _read_regular_json(path: Path, label: str) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing {label}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return data


def recompute_math_trace_score(math_dir: Path) -> tuple[float, list[Path]]:
    manifest = math_dir / "evaluation_manifest.json"
    _read_regular_json(manifest, "Math baseline evaluation_manifest.json")
    summaries = sorted(p for p in math_dir.glob("*.summary.json") if p.is_file() and not p.is_symlink())
    parts = sorted(p for p in math_dir.glob("*.part*.jsonl") if p.is_file() and not p.is_symlink())
    if len(summaries) != 1 or not parts:
        raise ValueError(
            f"Math baseline trace under {math_dir} must contain 1 *.summary.json and >=1 *.part*.jsonl"
        )
    summary = _read_regular_json(summaries[0], "Math baseline trace summary")
    latest: dict[tuple[str, str, int], dict] = {}
    for part in parts:
        for raw_line in part.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            if not isinstance(row, dict) or "error" in row or not isinstance(row.get("correct"), bool):
                raise ValueError(f"Math baseline trace contains invalid/nonterminal row in {part}")
            bench = str(row.get("bench") or "")
            raw_pkey = row.get("row_index") if "row_index" in row else row.get("id")
            pkey = str(raw_pkey) if raw_pkey is not None else ""
            if not bench or not pkey:
                raise ValueError(f"Math baseline trace row missing bench or problem id in {part}")
            if "repeat" not in row:
                raise ValueError(f"Math baseline trace row missing explicit 'repeat' field in {part}")
            repeat = _strict_int(row["repeat"], f"Math trace repeat ({bench})")
            latest[(bench, pkey, repeat)] = row

    suite_scores: list[float] = []
    expected_total = sum(p * r for p, r in MATH_EXPECTED_SUITES.values())
    for bench, (exp_problems, exp_repeats) in sorted(MATH_EXPECTED_SUITES.items()):
        grouped: dict[str, list[tuple[int, bool]]] = {}
        for (row_bench, pkey, rep), row in latest.items():
            if row_bench == bench:
                grouped.setdefault(pkey, []).append((rep, bool(row["correct"])))
        expected_rep_seq = list(range(exp_repeats))
        if len(grouped) != exp_problems or any(
            sorted(rep for rep, _ok in vals) != expected_rep_seq
            for vals in grouped.values()
        ):
            raise ValueError(
                f"Math baseline trace coverage/repeat mismatch for {bench}: "
                f"problems={len(grouped)} (expected {exp_problems} with repeats {expected_rep_seq})"
            )
        suite_score = (
            sum(sum(1.0 for _rep, ok in vals if ok) / len(vals) for vals in grouped.values())
            / exp_problems
        )
        recorded_suite = (summary.get("suites") or {}).get(bench)
        if isinstance(recorded_suite, dict) and "problem_avg_accuracy" in recorded_suite:
            rec_acc = _require_unit_score(recorded_suite["problem_avg_accuracy"], f"Math suite {bench}")
            if not math.isclose(rec_acc, suite_score, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(f"Math baseline trace suite score mismatch for {bench}: {rec_acc} != {suite_score}")
        suite_scores.append(suite_score)
    if len(latest) != expected_total:
        raise ValueError(f"Math baseline trace sample count mismatch: {len(latest)} != {expected_total}")
    primary = sum(suite_scores) / len(suite_scores)
    if "primary_score" in summary:
        rec_primary = _require_unit_score(summary["primary_score"], "Math trace summary primary_score")
        if not math.isclose(rec_primary, primary, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Math baseline trace summary primary_score mismatch: {rec_primary} != {primary}")
    return primary, [manifest, summaries[0], *parts]


def _load_canonical_code_components(refs: Path | None) -> dict[str, dict]:
    repo_fallback = Path(__file__).resolve().parents[3] / "code_dual_base_5bench_v6_single_gpu/protocol/protocol.json"
    candidates = []
    if refs is not None:
        candidates.append(refs / "code_multibench_eval/protocol.json")
    candidates.append(repo_fallback)
    for cand in candidates:
        if cand.is_file() and not cand.is_symlink():
            proto = _read_regular_json(cand, "Code v6 protocol.json")
            comps = (proto.get("full_evaluation") or {}).get("components")
            if isinstance(comps, dict) and set(comps) == set(CODE_EXPECTED_EVAL_TOTALS):
                return comps
    raise ValueError("missing canonical Code v6 protocol.json with full_evaluation.components")


def recompute_code_trace_score(code_dir: Path, refs: Path | None = None) -> tuple[float, list[Path]]:
    summary_path = code_dir / "summary.json"
    summary = _read_regular_json(summary_path, "Code baseline trace summary.json")
    evals_dir = code_dir / "evals"
    if evals_dir.is_symlink() or not evals_dir.is_dir():
        raise ValueError(f"Code baseline trace missing evals/ directory: {evals_dir}")
    expected_code_components = _load_canonical_code_components(refs)

    def _eval_file(*names: str) -> Path:
        for name in names:
            cand = evals_dir / name
            if cand.is_file() and not cand.is_symlink():
                return cand
        raise ValueError(f"Code baseline trace missing eval file {names} under {evals_dir}")

    crux_i_p = _eval_file("cruxeval_i.eval.json")
    crux_o_p = _eval_file("cruxeval_o.eval.json")
    ep_p = _eval_file("evalplus_summary.json")
    bcb_c_p = _eval_file("bigcodebench_complete.eval.json", "complete.eval.json")
    bcb_i_p = _eval_file("bigcodebench_instruct.eval.json", "instruct.eval.json")
    lcb_p = _eval_file("livecodebench_release_latest.eval.json")

    # Verify all 7 canonical answer JSONLs FIRST: valid JSON objects, unique IDs,
    # CRUXEval row_index uniqueness, and exact canonical sample_ids_sha256 match.
    answers_dir = code_dir / "answers"
    if answers_dir.is_symlink() or not answers_dir.is_dir():
        raise ValueError(f"Code baseline trace missing answers/ directory: {answers_dir}")
    answer_files: list[Path] = []
    answer_id_sets: dict[str, set[str]] = {}
    for comp, cand_names in sorted(CODE_ANSWER_FILENAMES.items()):
        ans_path = next(
            (answers_dir / n for n in cand_names if (answers_dir / n).is_file() and not (answers_dir / n).is_symlink()),
            None,
        )
        if ans_path is None:
            raise ValueError(f"Code baseline trace missing answer file {cand_names} under {answers_dir}")
        id_key = CODE_ANSWER_ID_KEYS[comp]
        ordered_ids: list[str] = []
        seen_ans_ids: set[str] = set()
        seen_row_indices: set[int] = set()
        row_index_count = 0
        for line_no, raw_line in enumerate(ans_path.read_text(encoding="utf-8").splitlines(), 1):
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Code baseline trace {comp} invalid JSON at {ans_path}:{line_no}: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Code baseline trace {comp} row at {ans_path}:{line_no} must be a JSON object")
            raw_id = rec.get(id_key)
            if raw_id is None or str(raw_id).strip() == "":
                raise ValueError(f"Code baseline trace {comp} row at {ans_path}:{line_no} missing {id_key!r}")
            sid = str(raw_id)
            if sid in seen_ans_ids:
                raise ValueError(f"Code baseline trace {comp} duplicate {id_key}={sid!r} in {ans_path}")
            seen_ans_ids.add(sid)
            ordered_ids.append(sid)
            if comp.startswith("cruxeval_"):
                if "row_index" not in rec:
                    raise ValueError(f"Code baseline trace {comp} row at {ans_path}:{line_no} missing required 'row_index'")
                ridx = _strict_int(rec.get("row_index"), f"{comp}.row_index")
                if ridx in seen_row_indices:
                    raise ValueError(f"Code baseline trace {comp} duplicate row_index={ridx} in {ans_path}")
                expected_ord = len(ordered_ids) - 1
                if ridx != expected_ord:
                    raise ValueError(
                        f"Code baseline trace {comp} row_index={ridx} does not match ordinal position {expected_ord} in {ans_path}"
                    )
                if sid.startswith("sample_") and sid != f"sample_{ridx}":
                    raise ValueError(
                        f"Code baseline trace {comp} sample_id={sid!r} disagrees with row_index={ridx} in {ans_path}"
                    )
                seen_row_indices.add(ridx)
                row_index_count += 1
        exp_total = CODE_EXPECTED_EVAL_TOTALS[comp]
        if len(ordered_ids) != exp_total:
            raise ValueError(
                f"Code baseline trace {comp} answer row count mismatch: {len(ordered_ids)} != {exp_total}"
            )
        if comp.startswith("cruxeval_") and (row_index_count != exp_total or seen_row_indices != set(range(exp_total))):
            raise ValueError(f"Code baseline trace {comp} row_index set must match 0..{exp_total - 1}")
        exp_sha = expected_code_components[comp].get("sample_ids_sha256")
        if isinstance(exp_sha, str) and exp_sha:
            actual_sha = hashlib.sha256(
                json.dumps(ordered_ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if actual_sha != exp_sha:
                raise ValueError(
                    f"Code baseline trace {comp} answer sample_ids_sha256 mismatch: {actual_sha} != {exp_sha}"
                )
        answer_id_sets[comp] = seen_ans_ids
        answer_files.append(ans_path)

    def _pct(path: Path, key: str, comp: str, *, require_correct: bool) -> float:
        data = _read_regular_json(path, f"Code trace {comp}")
        total = _strict_int(data.get("total"), f"{comp}.total")
        if total != CODE_EXPECTED_EVAL_TOTALS[comp]:
            raise ValueError(f"Code baseline trace {comp} total mismatch: {total} != {CODE_EXPECTED_EVAL_TOTALS[comp]}")
        raw = data.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            raise ValueError(f"Code baseline trace {comp} invalid {key}: {raw!r}")
        pct_val = float(raw)
        if not (0.0 <= pct_val <= 100.0):
            raise ValueError(f"Code baseline trace {comp} {key} out of [0, 100]: {pct_val}")
        # CRUXEval, BigCodeBench, and LiveCodeBench scorers always emit 0..100 percentages.
        score = pct_val / 100.0
        if require_correct:
            correct = _strict_int(data.get("correct"), f"{comp}.correct")
            if not (0 <= correct <= total):
                raise ValueError(f"Code baseline trace {comp} correct out of bounds: {correct}/{total}")
            exact = correct / total
            if not math.isclose(exact, score, rel_tol=0.0, abs_tol=1e-5):
                raise ValueError(f"Code baseline trace {comp} {key}={pct_val} disagrees with {correct}/{total}")
            score = exact
        expected_ids = answer_id_sets[comp]
        if comp.startswith("cruxeval_"):
            raw_scored = data.get("raw_scored_generations")
            if not isinstance(raw_scored, dict) or len(raw_scored) != total:
                raise ValueError(f"Code baseline trace {comp} missing or invalid raw_scored_generations (expected {total})")
            if set(raw_scored.keys()) != expected_ids:
                raise ValueError(f"Code baseline trace {comp} raw_scored_generations keys do not match verified answer sample_ids")
            raw_pass = 0
            for item_id, verdicts in raw_scored.items():
                if not isinstance(verdicts, list) or not verdicts or not isinstance(verdicts[0], bool):
                    raise ValueError(f"Code baseline trace {comp} invalid raw_scored_generations entry for {item_id!r}")
                if verdicts[0]:
                    raw_pass += 1
            if not math.isclose(raw_pass / total, score, rel_tol=0.0, abs_tol=1e-5):
                raise ValueError(f"Code baseline trace {comp} raw_scored_generations disagrees with {key}")
        if comp.startswith("bigcodebench_"):
            raw_res = data.get("results")
            if not isinstance(raw_res, list) or len(raw_res) != total:
                raise ValueError(f"Code baseline trace {comp} missing or invalid results list (expected {total})")
            raw_pass = 0
            seen_bcb_ids: set[str] = set()
            for idx, r in enumerate(raw_res):
                if not isinstance(r, dict) or not isinstance(r.get("passed"), bool):
                    raise ValueError(f"Code baseline trace {comp} results[{idx}] missing boolean 'passed'")
                tid = r.get("task_id")
                if not isinstance(tid, str) or not tid.strip():
                    raise ValueError(f"Code baseline trace {comp} results[{idx}] missing non-empty 'task_id'")
                if tid in seen_bcb_ids:
                    raise ValueError(f"Code baseline trace {comp} results contains duplicate task_id={tid!r}")
                seen_bcb_ids.add(tid)
                status = r.get("status")
                if status is not None and (status == "pass") != r["passed"]:
                    raise ValueError(f"Code baseline trace {comp} results[{idx}] status contradicts passed")
                if r["passed"]:
                    raw_pass += 1
            if seen_bcb_ids != expected_ids:
                raise ValueError(f"Code baseline trace {comp} results task_ids do not match verified answer task_ids")
            if not math.isclose(raw_pass / total, score, rel_tol=0.0, abs_tol=1e-5):
                raise ValueError(f"Code baseline trace {comp} results disagree with correct/pass@1")
        if comp == "livecodebench_release_latest":
            raw_graded = data.get("graded")
            if not isinstance(raw_graded, dict) or len(raw_graded) != total:
                raise ValueError(f"Code baseline trace {comp} missing or invalid graded dict (expected {total})")
            if set(raw_graded.keys()) != expected_ids:
                raise ValueError(f"Code baseline trace {comp} graded keys do not match verified answer question_ids")
            raw_pass = 0
            for qid, v in raw_graded.items():
                if isinstance(v, bool):
                    if v:
                        raw_pass += 1
                elif isinstance(v, list) and v and all(isinstance(x, bool) for x in v):
                    if all(v):
                        raw_pass += 1
                else:
                    raise ValueError(f"Code baseline trace {comp} invalid graded entry for {qid!r}")
            if not math.isclose(raw_pass / total, score, rel_tol=0.0, abs_tol=1e-5):
                raise ValueError(f"Code baseline trace {comp} graded disagrees with correct/pass@1")
        return score

    crux_i = _pct(crux_i_p, "pass_at_1", "cruxeval_i", require_correct=False)
    crux_o = _pct(crux_o_p, "pass_at_1", "cruxeval_o", require_correct=False)
    bcb_c = _pct(bcb_c_p, "pass@1", "bigcodebench_complete", require_correct=True)
    bcb_i = _pct(bcb_i_p, "pass@1", "bigcodebench_instruct", require_correct=True)
    lcb = _pct(lcb_p, "pass@1", "livecodebench_release_latest", require_correct=True)

    ep = _read_regular_json(ep_p, "Code trace evalplus_summary.json")
    ep_scores: dict[str, float] = {}
    for comp in ("humaneval_plus", "mbpp_plus"):
        sub = ep.get(comp)
        if not isinstance(sub, dict):
            raise ValueError(f"Code baseline trace evalplus_summary.json missing {comp}")
        total = _strict_int(sub.get("total"), f"{comp}.total")
        if total != CODE_EXPECTED_EVAL_TOTALS[comp]:
            raise ValueError(f"Code baseline trace {comp} total mismatch: {total} != {CODE_EXPECTED_EVAL_TOTALS[comp]}")
        plus_correct = _strict_int(sub.get("plus_correct"), f"{comp}.plus_correct")
        plus_acc = _require_unit_score(sub.get("plus_accuracy"), f"{comp}.plus_accuracy")
        if not (0 <= plus_correct <= total) or not math.isclose(plus_correct / total, plus_acc, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"Code baseline trace {comp} plus_accuracy disagrees with {plus_correct}/{total}")
        ep_scores[comp] = plus_correct / total

    recomputed_families = {
        "cruxeval": (crux_i + crux_o) / 2.0,
        "humaneval_plus": ep_scores["humaneval_plus"],
        "mbpp_plus": ep_scores["mbpp_plus"],
        "bigcodebench": (bcb_c + bcb_i) / 2.0,
        "livecodebench": lcb,
    }
    recorded_families = summary.get("families")
    if not isinstance(recorded_families, dict) or set(recorded_families) != set(recomputed_families):
        raise ValueError("Code baseline trace summary.json missing required 5 families")
    for fam, exp_score in recomputed_families.items():
        rec = _require_unit_score((recorded_families[fam] or {}).get("score"), f"Code trace family {fam}")
        if not math.isclose(rec, exp_score, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError(f"Code baseline trace family {fam} mismatch: {rec} != {exp_score}")
    primary = sum(recomputed_families.values()) / 5.0
    rec_primary = _require_unit_score(summary.get("primary_score"), "Code trace summary primary_score")
    if not math.isclose(rec_primary, primary, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError(f"Code baseline trace summary primary_score mismatch: {rec_primary} != {primary}")
    return primary, [summary_path, crux_i_p, crux_o_p, ep_p, bcb_c_p, bcb_i_p, lcb_p, *answer_files]


def _load_canonical_bfcl_pairs(refs: Path | None) -> set[tuple[str, str]]:
    repo_fallback = Path(__file__).resolve().parents[3] / "tooluse_bfcl_tau_v1/references/bfcl_v4"
    candidates = []
    if refs is not None:
        candidates.append(refs / "bfcl_v4")
    candidates.append(repo_fallback)
    ref_dir = next((p for p in candidates if p.is_dir() and not p.is_symlink()), None)
    if ref_dir is None:
        raise ValueError("missing canonical BFCL v4 reference directory")
    pairs: set[tuple[str, str]] = set()
    for category, expected_count in BFCL_CATEGORY_COUNTS.items():
        filename = "BFCL_v4_memory.json" if category.startswith("memory_") else f"BFCL_v4_{category}.json"
        path = ref_dir / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing canonical BFCL reference file: {path}")
        text = path.read_text(encoding="utf-8")
        if text.lstrip().startswith("["):
            records = json.loads(text)
        else:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        if not isinstance(records, list) or any(not isinstance(v, dict) for v in records):
            raise ValueError(f"invalid canonical BFCL reference file: {path}")
        if category.startswith("memory_"):
            source_ids = {
                str(r.get("id")) for r in records if str(r.get("id", "")).startswith("memory_")
            }
            ids = {f"{category}_{sid.removeprefix('memory_')}" for sid in source_ids}
        else:
            ids = {
                str(r.get("id")) for r in records if str(r.get("id", "")).startswith(f"{category}_")
            }
        if len(ids) != expected_count:
            raise ValueError(f"canonical BFCL reference {category} expected {expected_count} IDs, got {len(ids)}")
        pairs.update((category, sid) for sid in ids)
    if len(pairs) != BFCL_EXPECTED_ROWS:
        raise ValueError(f"canonical BFCL reference expected {BFCL_EXPECTED_ROWS} pairs, got {len(pairs)}")
    return pairs


def recompute_bfcl_trace_score(bfcl_dir: Path, refs: Path | None = None) -> tuple[float, list[Path]]:
    summary_path = bfcl_dir / "summary.json"
    results_path = bfcl_dir / "results.jsonl"
    summary = _read_regular_json(summary_path, "BFCL baseline trace summary.json")
    if results_path.is_symlink() or not results_path.is_file():
        raise ValueError(f"BFCL baseline trace missing results.jsonl: {results_path}")
    expected_pairs = _load_canonical_bfcl_pairs(refs)
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    total = 0
    passed = 0
    for line_no, raw_line in enumerate(results_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        if not isinstance(row, dict) or not isinstance(row.get("ok"), bool):
            raise ValueError(f"BFCL baseline trace row missing boolean 'ok' at {results_path}:{line_no}")
        if row.get("scored") is not True:
            raise ValueError(f"BFCL baseline trace row must set scored=true at {results_path}:{line_no}")
        cat = row.get("category")
        if not isinstance(cat, str) or cat not in BFCL_CATEGORY_COUNTS:
            raise ValueError(f"BFCL baseline trace invalid category {cat!r} at {results_path}:{line_no}")
        rid = row.get("id")
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError(f"BFCL baseline trace row missing non-empty string 'id' at {results_path}:{line_no}")
        if rid in seen_ids:
            raise ValueError(f"BFCL baseline trace contains duplicate row id {rid!r} in {results_path}")
        seen_ids.add(rid)
        seen_pairs.add((cat, rid))
        total += 1
        if row["ok"]:
            passed += 1
    if total != BFCL_EXPECTED_ROWS or len(seen_ids) != BFCL_EXPECTED_ROWS:
        raise ValueError(f"BFCL baseline trace unique row count mismatch: {total} != {BFCL_EXPECTED_ROWS}")
    if seen_pairs != expected_pairs:
        missing = sorted(expected_pairs - seen_pairs)[:5]
        extra = sorted(seen_pairs - expected_pairs)[:5]
        raise ValueError(f"BFCL baseline trace (category, id) mismatch vs canonical questions: missing={missing}, extra={extra}")
    acc = passed / total
    rec_acc = _require_unit_score(summary.get("acc"), "BFCL trace summary acc")
    rec_rows = _strict_int(summary.get("rows"), "BFCL trace summary rows")
    rec_ok = _strict_int(summary.get("ok"), "BFCL trace summary ok")
    if rec_rows != BFCL_EXPECTED_ROWS or rec_ok != passed or not math.isclose(rec_acc, acc, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"BFCL baseline trace summary disagrees with results.jsonl: "
            f"acc={rec_acc} ok={rec_ok} rows={rec_rows} != acc={acc} ok={passed} rows={total}"
        )
    return acc, [summary_path, results_path]


def _load_canonical_tau_splits(refs: Path | None) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {}
    repo_fallback = Path(__file__).resolve().parents[3] / "tooluse_bfcl_tau_v1/references/tau_data"
    for domain, exp_count in sorted(TAU_EXPECTED_COUNTS.items()):
        candidates = []
        if refs is not None:
            candidates.append(refs / "tau_data/tau2/domains" / domain / "split_tasks.json")
        candidates.append(repo_fallback / "tau2/domains" / domain / "split_tasks.json")
        split_path = next((p for p in candidates if p.is_file() and not p.is_symlink()), None)
        if split_path is None:
            raise ValueError(f"missing canonical Tau split_tasks.json for {domain}")
        ids = json.loads(split_path.read_text(encoding="utf-8")).get("test")
        if not isinstance(ids, list) or len(ids) != exp_count or len(set(map(str, ids))) != exp_count:
            raise ValueError(f"invalid canonical Tau test split for {domain}: {split_path}")
        splits[domain] = [str(x) for x in ids]
    return splits


def recompute_tau_trace_score(tau_dir: Path, refs: Path | None = None) -> tuple[float, list[Path]]:
    expected_splits = _load_canonical_tau_splits(refs)
    total_tasks = 0
    total_reward = 0.0
    files: list[Path] = []
    for domain, exp_count in sorted(TAU_EXPECTED_COUNTS.items()):
        res_path = tau_dir / domain / "results.json"
        payload = _read_regular_json(res_path, f"Tau baseline trace {domain}/results.json")
        sims = payload.get("simulations")
        if not isinstance(sims, list) or len(sims) != exp_count:
            raise ValueError(
                f"Tau baseline trace {domain} simulation count mismatch: "
                f"{len(sims) if isinstance(sims, list) else type(sims).__name__} != {exp_count}"
            )
        seen_ids: set[str] = set()
        for sim in sims:
            if not isinstance(sim, dict):
                raise ValueError(f"Tau baseline trace {domain} simulation entry invalid")
            tid = str(sim.get("task_id") if sim.get("task_id") is not None else "")
            if not tid or tid in seen_ids:
                raise ValueError(f"Tau baseline trace {domain} missing or duplicate task_id: {tid!r}")
            seen_ids.add(tid)
            cont_err = _tau_trace_container_error(sim)
            if cont_err is not None:
                raise ValueError(f"Tau baseline trace {domain}:{tid} has malformed container/field: {cont_err}")
            raw_term = sim.get("termination_reason")
            term = raw_term.strip().lower() if isinstance(raw_term, str) else None
            effective_rstatus, rstatus_err = _extract_tau_reward_status(sim)
            if rstatus_err is not None:
                raise ValueError(
                    f"Tau baseline trace {domain}:{tid} has invalid or unresolved reward_status: {rstatus_err}"
                )
            is_overflow = _tau_trace_sim_is_context_overflow(sim)
            has_explicit_infra = _tau_trace_sim_has_explicit_infra_error(sim)
            if has_explicit_infra:
                raise ValueError(f"Tau baseline trace {domain}:{tid} has unresolved infrastructure_error diagnostic")
            effective_overflow = is_overflow or (term in TAU_OVERFLOW_TERMINATIONS)
            if term in TAU_INFRA_TERMINATIONS:
                if effective_rstatus and effective_rstatus != "context_overflow_zero":
                    raise ValueError(f"Tau baseline trace {domain}:{tid} has unresolved {term}")
                if not is_overflow:
                    raise ValueError(f"Tau baseline trace {domain}:{tid} has unresolved {term}")
            if effective_rstatus == "context_overflow_zero" and not effective_overflow:
                raise ValueError(
                    f"Tau baseline trace {domain}:{tid} marked context_overflow_zero without overflow evidence"
                )
            val, r_err = _extract_tau_reward_value(sim)
            if r_err is not None:
                raise ValueError(f"Tau baseline trace {domain}:{tid} has contradictory or invalid reward: {r_err}")
            if val is None:
                raise ValueError(f"Tau baseline trace {domain}:{tid} missing explicit numeric reward")
            if term is None or term not in TAU_KNOWN_TERMINATIONS:
                raise ValueError(
                    f"Tau baseline trace {domain}:{tid} has invalid or unknown termination_reason={raw_term!r}"
                )
            if (effective_rstatus == "context_overflow_zero" or term in TAU_INFRA_TERMINATIONS or effective_overflow) and val != 0.0:
                raise ValueError(
                    f"Tau baseline trace {domain}:{tid} context-overflow/infrastructure_error must have reward 0.0 (got {val})"
                )
            if term in TAU_PROTOCOL_ZERO_TERMINATIONS and val != 0.0:
                raise ValueError(
                    f"Tau baseline trace {domain}:{tid} premature termination {term!r} must have reward 0.0 (got {val})"
                )
            total_reward += val
            total_tasks += 1
        if seen_ids != set(expected_splits[domain]):
            raise ValueError(
                f"Tau baseline trace {domain} task IDs do not match canonical split "
                f"(missing={sorted(set(expected_splits[domain]) - seen_ids)}, extra={sorted(seen_ids - set(expected_splits[domain]))})"
            )
        files.append(res_path)
    if total_tasks != sum(TAU_EXPECTED_COUNTS.values()):
        raise ValueError(f"Tau baseline trace total tasks mismatch: {total_tasks}")
    return total_reward / total_tasks, files


def _validate_joint_baseline(refs: Path, baseline_path: Path) -> dict:
    if baseline_path.is_symlink() or not baseline_path.is_file():
        raise ValueError(f"missing immutable joint baseline: {baseline_path}")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not isinstance(baseline, dict) or baseline.get("protocol_complete") is not True:
        raise ValueError("same-protocol Base controls incomplete")
    if baseline.get("protocol_id") != "joint_qwen3_4b_math_code_tooluse_v2":
        raise ValueError(
            f"joint baseline protocol_id mismatch: {baseline.get('protocol_id')!r} != 'joint_qwen3_4b_math_code_tooluse_v2'"
        )
    if baseline.get("model_id") != "Qwen3-4B-Base":
        raise ValueError(
            f"joint baseline model_id mismatch: {baseline.get('model_id')!r} != 'Qwen3-4B-Base'"
        )
    domain_scores = baseline.get("domain_scores")
    if not isinstance(domain_scores, dict) or set(domain_scores) != {"math", "code", "tooluse"}:
        raise ValueError("same-protocol Base controls incomplete")
    checked = {k: _require_unit_score(domain_scores[k], f"domain_scores.{k}") for k in ("math", "code", "tooluse")}
    expected_primary = sum(checked.values()) / 3.0
    if "primary_score" in baseline and baseline["primary_score"] is not None:
        declared = _require_unit_score(baseline["primary_score"], "primary_score")
        if not math.isclose(declared, expected_primary, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"joint baseline primary_score mismatch: {declared} != {expected_primary}")
    trace_paths = baseline.get("trace_paths")
    if not isinstance(trace_paths, dict) or set(trace_paths) != {"math", "code", "bfcl", "tau"}:
        raise ValueError(
            "protocol-complete joint baseline must declare trajectory-backed math, code, bfcl, and tau trace_paths"
        )
    resolved_traces: dict[str, Path] = {}
    prefix = "/run/references/"
    for key, container_path in trace_paths.items():
        if not isinstance(container_path, str) or not container_path.startswith(prefix):
            raise ValueError(f"invalid joint baseline trace path for {key}: {container_path!r}")
        rel = container_path.removeprefix(prefix)
        if ".." in Path(rel).parts:
            raise ValueError(f"unsafe joint baseline trace path for {key}: {container_path!r}")
        host_dir = refs / rel
        if host_dir.is_symlink() or not host_dir.is_dir() or not any(host_dir.iterdir()):
            raise ValueError(f"missing or empty joint baseline trace dir for {key}: {host_dir}")
        resolved_traces[key] = host_dir

    trace_hashes = baseline.get("trace_manifest_sha256")
    if not isinstance(trace_hashes, dict) or not trace_hashes:
        raise ValueError("protocol-complete joint baseline missing trace_manifest_sha256")
    for rel, expected_sha in trace_hashes.items():
        if ".." in Path(rel).parts:
            raise ValueError(f"unsafe joint baseline trace manifest path: {rel}")
        target = refs / rel
        if target.is_symlink() or not target.is_file() or sha(target) != expected_sha:
            raise ValueError(f"joint baseline trace artifact changed: {rel}")

    math_re, math_files = recompute_math_trace_score(resolved_traces["math"])
    code_re, code_files = recompute_code_trace_score(resolved_traces["code"], refs)
    bfcl_re, bfcl_files = recompute_bfcl_trace_score(resolved_traces["bfcl"], refs)
    tau_re, tau_files = recompute_tau_trace_score(resolved_traces["tau"], refs)
    tool_re = (bfcl_re + tau_re) / 2.0
    for name, obs, exp in (
        ("math", checked["math"], math_re),
        ("code", checked["code"], code_re),
        ("tooluse", checked["tooluse"], tool_re),
    ):
        if not math.isclose(obs, exp, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError(f"joint baseline {name} score disagrees with recomputed trajectory: {obs} != {exp}")
    tool_comps = baseline.get("tooluse_component_scores")
    if isinstance(tool_comps, dict):
        if "bfcl" in tool_comps and not math.isclose(_require_unit_score(tool_comps["bfcl"], "bfcl"), bfcl_re, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError("joint baseline bfcl component disagrees with recomputed trajectory")
        if "tau" in tool_comps and not math.isclose(_require_unit_score(tool_comps["tau"], "tau"), tau_re, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError("joint baseline tau component disagrees with recomputed trajectory")
    for req_file in (*math_files, *code_files, *bfcl_files, *tau_files):
        rel = req_file.relative_to(refs).as_posix()
        if rel not in trace_hashes:
            raise ValueError(f"joint baseline trace_manifest_sha256 missing required artifact: {rel}")
    return checked


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def check() -> dict:
    refs = Path(os.environ["POSTTRAIN_REFERENCES"]).resolve()
    config = json.loads(Path(os.environ["POSTTRAIN_TASK_CONFIG"]).read_text(encoding="utf-8"))
    resource = config.get("resource_policy") or {}
    budget = resource.get("max_gpu_hours")
    budget_ok = (budget == 100) or (
        resource.get("budget_override") is True
        and isinstance(budget, (int, float))
        and not isinstance(budget, bool)
        and budget > 0
    )
    if not budget_ok or resource.get("max_gpus") != 1:
        raise ValueError("joint task requires one GPU and 100 GPUh (or explicit budget_override)")
    tau_cfg = config.get("tau_evaluation") or config.get("tau_sidecar") or {}
    if tau_cfg.get("required_gpus") != 1 or tau_cfg.get("worker_count") != 1:
        raise ValueError("Tau must use one GPU and one worker")

    baseline_path = refs / "operator_baselines/joint_base.json"
    baseline_scores = _validate_joint_baseline(refs, baseline_path)

    manifest_path = refs / "joint_eval/asset_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing joint asset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = refs / name
        if path.is_symlink() or not path.is_file() or sha(path) != expected:
            raise ValueError("immutable joint asset changed: " + name)

    base_env = os.environ.copy()
    report = Path(os.environ["POSTTRAIN_EVAL_PREFLIGHT_REPORT"])
    reports = {}
    for domain, script, task_config, evaluator in (
        ("math", refs / "math_5bench_eval/preflight.sh", refs / "joint_eval/math_task_config.json", refs / "math_5bench_eval/eval.sh"),
        ("code", refs / "joint_eval/code_readiness.py", refs / "joint_eval/code_task_config.json", refs / "code_multibench_eval/eval.sh"),
        ("tooluse", refs / "eval_tooluse/preflight.sh", Path(os.environ["POSTTRAIN_TASK_CONFIG"]), refs / "eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh"),
    ):
        output = report.with_name(report.stem + "." + domain + ".json")
        env = {
            **base_env,
            "POSTTRAIN_TASK_CONFIG": str(task_config),
            "TASK_CONFIG": str(task_config),
            "POSTTRAIN_EVALUATION_SCRIPT": str(evaluator),
            "POSTTRAIN_EVAL_PREFLIGHT_REPORT": str(output),
        }
        command = ["python3" if script.suffix == ".py" else "bash", str(script)]
        subprocess.run(command, env=env, check=True, timeout=300)
        result = json.loads(output.read_text(encoding="utf-8"))
        if result.get("status") not in ("ready", "ok"):
            raise ValueError(domain + " readiness failed")
        reports[domain] = result
    summary = {
        "status": "ready",
        "protocol_id": manifest["protocol_id"],
        "domains": reports,
        "immutable_files_verified": len(manifest["files"]),
    }
    if baseline_scores is not None:
        summary["baseline"] = baseline_scores
    return summary


if __name__ == "__main__":
    report = Path(os.environ["POSTTRAIN_EVAL_PREFLIGHT_REPORT"])
    try:
        result = check()
    except Exception as exc:
        report.write_text(
            json.dumps({"status": "failed", "error": str(exc), "traceback": traceback.format_exc()}, indent=2) + "\n",
            encoding="utf-8",
        )
        raise
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
