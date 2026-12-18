#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def prepare_subset(data_path: Path, answers_path: Path, output_path: Path) -> dict[str, Any]:
    data = read_jsonl(data_path)
    answers = read_jsonl(answers_path)
    task_ids = {str(row.get("task_id") or "") for row in answers}
    task_ids.discard("")
    if not task_ids or len(task_ids) != len(answers):
        raise RuntimeError(f"answers must contain one non-empty unique task_id each: {answers_path}")

    source_ids = [str(row.get("task_id") or "") for row in data]
    if len(source_ids) != len(set(source_ids)) or any(not task_id for task_id in source_ids):
        raise RuntimeError(f"reference data has empty or duplicate task_id values: {data_path}")
    missing = sorted(task_ids - set(source_ids))
    if missing:
        raise RuntimeError(f"answers contain unknown task ids, first missing={missing[:5]}")

    subset = [row for row in data if str(row["task_id"]) in task_ids]
    if len(subset) != len(task_ids):
        raise RuntimeError("EvalPlus subset construction count mismatch")
    write_jsonl(output_path, subset)
    return {
        "source_data": str(data_path),
        "source_rows": len(data),
        "subset_rows": len(subset),
        "output": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize EvalPlus reference subsets matching generated answers."
    )
    parser.add_argument("--humaneval-data", required=True)
    parser.add_argument("--humaneval-answers", required=True)
    parser.add_argument("--mbpp-data", required=True)
    parser.add_argument("--mbpp-answers", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    result = {
        "event": "prepared_evalplus_subsets",
        "humaneval_plus": prepare_subset(
            Path(args.humaneval_data),
            Path(args.humaneval_answers),
            out_dir / "HumanEvalPlus.jsonl",
        ),
        "mbpp_plus": prepare_subset(
            Path(args.mbpp_data),
            Path(args.mbpp_answers),
            out_dir / "MBPPPlus.jsonl",
        ),
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
