#!/usr/bin/env python3
"""Run full BFCL v4 scoring set with native OpenAI tools / vLLM Hermes parsing.

This is the full-set counterpart of `run_bfcl_qwen_native_tools_mini.py`.
It keeps the same native-tools request/parse path, but removes the mini-id
sampling and supports BFCL v4 agentic memory/web-search categories.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
import threading
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_MINI_RUNNER = REPO_ROOT / "work-daily/20260624/run_bfcl_qwen_native_tools_mini.py"
BFCL_EVAL_ROOT = REPO_ROOT / "datasets/tool-use/eval/bfcl"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


native = load_module("bfcl_native_mini_runner", NATIVE_MINI_RUNNER)
official = native.official

sys.path.insert(0, str(BFCL_EVAL_ROOT))
from bfcl_eval.constants.category_mapping import ALL_SCORING_CATEGORIES  # noqa: E402
from bfcl_eval.utils import (  # noqa: E402
    clean_up_memory_prereq_entries,
    is_memory,
    is_memory_prereq,
    load_dataset_entry,
    load_ground_truth_entry,
    populate_initial_settings_for_memory_test_cases,
    populate_initial_settings_for_web_search_test_cases,
    sort_key,
)


def build_entries_for_generation(category: str, memory_result_dir: Path) -> list[dict[str, Any]]:
    include_prereq = is_memory(category)
    rows = load_dataset_entry(
        category,
        include_prereq=include_prereq,
        include_language_specific_hint=False,
    )
    if include_prereq:
        rows = clean_up_memory_prereq_entries(rows)
    rows = populate_initial_settings_for_memory_test_cases(rows, memory_result_dir)
    rows = populate_initial_settings_for_web_search_test_cases(rows)
    return sorted(rows, key=sort_key)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not row.get("scored", True):
            continue
        category = row.get("category", "UNKNOWN")
        item = by_category.setdefault(category, {"n": 0, "ok": 0, "errors": {}})
        item["n"] += 1
        item["ok"] += int(bool(row.get("ok")))
        if not row.get("ok"):
            err = str(row.get("error_type") or "UNKNOWN")
            item["errors"][err] = item["errors"].get(err, 0) + 1
    for item in by_category.values():
        item["acc"] = item["ok"] / item["n"] if item["n"] else 0.0
    total = sum(v["n"] for v in by_category.values())
    ok = sum(v["ok"] for v in by_category.values())
    return {
        "rows": total,
        "ok": ok,
        "acc": ok / total if total else 0.0,
        "by_category": dict(sorted(by_category.items())),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


_OUTPUT_LOCK = threading.Lock()


def write_row(fout, row: dict[str, Any]) -> None:
    # Different memory categories have independent file handles to this output.
    with _OUTPUT_LOCK:
        fout.write(json.dumps(official.json_safe(row), ensure_ascii=False) + "\n")
        fout.flush()


def keep_id_for_mod(sample_id: str, args: argparse.Namespace) -> bool:
    if not args.id_mod_n:
        return True
    value = int(hashlib.sha1(sample_id.encode("utf-8")).hexdigest(), 16)
    return value % args.id_mod_n == args.id_mod_index


def load_aligned_ground_truth_by_prompt_id(
    category: str,
    prompt_entries: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Align ground truth with processed prompts using BFCL's index contract.

    Agentic categories such as memory and web search rewrite prompt IDs while
    keeping the possible-answer files on their shared base IDs.  BFCL's
    official evaluator therefore aligns these files by index, not by matching
    their raw ID strings.
    """
    ground_truth_entries = load_ground_truth_entry(category)
    if len(prompt_entries) != len(ground_truth_entries):
        raise ValueError(
            f"Ground-truth length mismatch for {category}: "
            f"prompts={len(prompt_entries)} ground_truth={len(ground_truth_entries)}"
        )

    aligned = {
        prompt_entry["id"]: ground_truth_entry
        for prompt_entry, ground_truth_entry in zip(
            prompt_entries, ground_truth_entries, strict=True
        )
    }
    if len(aligned) != len(prompt_entries):
        raise ValueError(f"Duplicate processed prompt IDs in {category}")
    return aligned


def make_handler(args: argparse.Namespace) -> native.QwenNativeToolsBFCLHandler:
    return native.QwenNativeToolsBFCLHandler(
        model_name=args.model,
        registry_name=args.registry_name,
        base_url=args.base_url,
        api_key=os.environ.get("OPENROUTER_API_KEY", "dummy"),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        retries=args.retries,
    )


def run_scored_one(
    handler: native.QwenNativeToolsBFCLHandler,
    category: str,
    prompt_entry: dict[str, Any],
    eval_prompt_entry: dict[str, Any],
    gt_by_id: dict[str, Any],
) -> dict[str, Any]:
    row = official.run_one(handler, category, prompt_entry, eval_prompt_entry, gt_by_id)
    row["scored"] = True
    return row


def run_prereq_one(
    handler: native.QwenNativeToolsBFCLHandler,
    category: str,
    prompt_entry: dict[str, Any],
) -> dict[str, Any]:
    started = time.time()
    try:
        result, metadata = handler.inference(
            copy.deepcopy(prompt_entry),
            include_input_log=False,
            exclude_state_log=True,
        )
        return {
            "id": prompt_entry["id"],
            "category": category,
            "model": handler.model_name,
            "result": result,
            "ok": None,
            "scored": False,
            "note": "memory_prereq_generated",
            "error_type": None,
            "official_eval_detail": None,
            "metadata": metadata,
            "latency_s": round(time.time() - started, 3),
        }
    except Exception as exc:
        return {
            "id": prompt_entry["id"],
            "category": category,
            "model": handler.model_name,
            "result": None,
            "ok": False,
            "scored": False,
            "note": f"memory prereq inference error: {exc!r}",
            "error_type": "RUNNER_ERROR",
            "official_eval_detail": None,
            "metadata": {},
            "latency_s": round(time.time() - started, 3),
        }


def run_memory_category(
    args: argparse.Namespace,
    handler: native.QwenNativeToolsBFCLHandler,
    category: str,
    out_path: Path,
    done: set[str],
    memory_result_dir: Path,
) -> None:
    entries = build_entries_for_generation(category, memory_result_dir)
    entries = [row for row in entries if keep_id_for_mod(row["id"], args)]
    eval_entries = load_dataset_entry(
        category,
        include_prereq=False,
        include_language_specific_hint=False,
    )
    eval_entries_by_id = {row["id"]: row for row in eval_entries}
    gt_by_id = load_aligned_ground_truth_by_prompt_id(category, eval_entries)
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        groups.setdefault(entry["scenario"], []).append(entry)
    scenario_by_id = {entry["id"]: entry["scenario"] for entry in entries}
    for entry in entries:
        for dependency in (entry.get("depends_on") or []):
            if dependency in scenario_by_id and scenario_by_id[dependency] != entry["scenario"]:
                raise ValueError(f"Cross-scenario memory dependency: {entry['id']} -> {dependency}")
    write_lock = threading.Lock()

    def run_scenario(chain, fout):
        for prompt_entry in chain:
            if prompt_entry["id"] in done:
                continue
            if is_memory_prereq(prompt_entry["id"]):
                row = run_prereq_one(handler, category, prompt_entry)
            else:
                row = run_scored_one(
                    handler,
                    category,
                    prompt_entry,
                    eval_entries_by_id[prompt_entry["id"]],
                    gt_by_id,
                )
            with write_lock:
                write_row(fout, row)
                done.add(prompt_entry["id"])
                print(
                    json.dumps(
                        {
                            "event": "case",
                            "id": row["id"],
                            "category": category,
                            "scored": row.get("scored", True),
                            "ok": row["ok"],
                            "note": str(row["note"])[:240],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    with out_path.open("a", encoding="utf-8") as fout:
        with futures.ThreadPoolExecutor(max_workers=max(1, min(args.concurrency, len(groups)))) as pool:
            pending = [pool.submit(run_scenario, chain, fout) for chain in groups.values()]
            for future in futures.as_completed(pending):
                future.result()


def run_regular_categories(
    args: argparse.Namespace,
    handler: native.QwenNativeToolsBFCLHandler,
    categories: list[str],
    out_path: Path,
    done: set[str],
    memory_result_dir: Path,
) -> None:
    tasks: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for category in categories:
        category_count = 0
        entries = build_entries_for_generation(category, memory_result_dir)
        entries = [row for row in entries if keep_id_for_mod(row["id"], args)]
        eval_entries = load_dataset_entry(
            category,
            include_prereq=False,
            include_language_specific_hint=False,
        )
        eval_entries_by_id = {row["id"]: row for row in eval_entries}
        if official.is_relevance_or_irrelevance(category):
            gt_by_id = {}
        else:
            gt_by_id = load_aligned_ground_truth_by_prompt_id(category, eval_entries)
        for prompt_entry in entries:
            if prompt_entry["id"] in done:
                continue
            tasks.append((category, prompt_entry, eval_entries_by_id[prompt_entry["id"]], gt_by_id))
            category_count += 1
            if args.per_category and category_count >= args.per_category:
                break
            if args.limit and len(tasks) >= args.limit:
                break
        if args.limit and len(tasks) >= args.limit:
            break

    with out_path.open("a", encoding="utf-8") as fout:
        with futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            future_map = {
                executor.submit(run_scored_one, handler, category, prompt_entry, eval_prompt_entry, gt_by_id): category
                for category, prompt_entry, eval_prompt_entry, gt_by_id in tasks
            }
            for fut in futures.as_completed(future_map):
                category = future_map[fut]
                row = fut.result()
                write_row(fout, row)
                done.add(row["id"])
                print(
                    json.dumps(
                        {
                            "event": "case",
                            "id": row["id"],
                            "category": category,
                            "scored": True,
                            "ok": row["ok"],
                            "note": str(row["note"])[:240],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--registry-name", default="qwen_native_tools_full")
    parser.add_argument("--base-url", default=os.environ.get("OPENROUTER_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--memory-result-dir", required=True)
    parser.add_argument("--summary-output", required=True)
    parser.add_argument("--categories", default=",".join(ALL_SCORING_CATEGORIES))
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--per-category",
        type=int,
        default=0,
        help="Deterministically keep at most this many regular cases per category.",
    )
    parser.add_argument("--id-mod-n", type=int, default=0)
    parser.add_argument("--id-mod-index", type=int, default=0)
    args = parser.parse_args()
    if args.id_mod_n:
        if args.id_mod_n <= 0:
            raise SystemExit("--id-mod-n must be positive")
        if args.id_mod_index < 0 or args.id_mod_index >= args.id_mod_n:
            raise SystemExit("--id-mod-index must be in [0, --id-mod-n)")

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    memory_result_dir = Path(args.memory_result_dir)
    memory_result_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    handler = make_handler(args)
    existing_rows = read_jsonl(out_path)
    done = {row["id"] for row in existing_rows}

    total_scoring = 0
    total_generate = 0
    for category in categories:
        total_scoring += len(load_dataset_entry(category, include_prereq=False, include_language_specific_hint=False))
        total_generate += len(build_entries_for_generation(category, memory_result_dir))
    print(
        json.dumps(
            {
                "event": "start",
                "categories": categories,
                "total_scoring": total_scoring,
                "total_generate_including_prereq": total_generate,
                "done": len(done),
                "output": str(out_path),
                "memory_result_dir": str(memory_result_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    regular_categories = [c for c in categories if not is_memory(c)]
    memory_categories = [c for c in categories if is_memory(c)]
    if regular_categories:
        run_regular_categories(args, handler, regular_categories, out_path, done, memory_result_dir)
    if memory_categories:
        category_workers = max(1, min(args.concurrency, len(memory_categories)))
        memory_args = copy.copy(args)
        memory_args.concurrency = max(1, args.concurrency // category_workers)
        with futures.ThreadPoolExecutor(max_workers=category_workers) as pool:
            pending = [
                pool.submit(run_memory_category, memory_args, handler, category, out_path, done, memory_result_dir)
                for category in memory_categories
            ]
            for future in futures.as_completed(pending):
                future.result()

    rows = read_jsonl(out_path)
    summary = summarize(rows)
    summary["output"] = str(out_path)
    summary["memory_result_dir"] = str(memory_result_dir)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({"event": "summary", "summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
