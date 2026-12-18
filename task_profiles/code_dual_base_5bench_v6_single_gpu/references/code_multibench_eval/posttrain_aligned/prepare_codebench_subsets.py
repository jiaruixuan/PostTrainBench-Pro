#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


LCB_RELEASE_FILES = [
    "test.jsonl",
    "test2.jsonl",
    "test3.jsonl",
    "test4.jsonl",
    "test5.jsonl",
    "test6.jsonl",
]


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


def answer_ids(path: Path, key: str) -> set[str]:
    rows = read_jsonl(path)
    identifiers = [str(row.get(key) or "") for row in rows]
    if not identifiers or any(not value for value in identifiers):
        raise RuntimeError(f"answers contain an empty {key}: {path}")
    if len(identifiers) != len(set(identifiers)):
        raise RuntimeError(f"answers contain duplicate {key} values: {path}")
    return set(identifiers)


def validate_source_ids(
    rows: list[dict[str, Any]], key: str, source: str
) -> set[str]:
    identifiers = [str(row.get(key) or "") for row in rows]
    if any(not value for value in identifiers) or len(identifiers) != len(set(identifiers)):
        raise RuntimeError(f"source has empty or duplicate {key} values: {source}")
    return set(identifiers)


def prepare_bigcodebench(data: Path, answers: Path, output: Path) -> dict[str, Any]:
    rows = read_jsonl(data)
    selected_ids = answer_ids(answers, "task_id")
    source_ids = validate_source_ids(rows, "task_id", str(data))
    missing = sorted(selected_ids - source_ids)
    if missing:
        raise RuntimeError(f"BigCodeBench answers contain unknown task ids: {missing[:5]}")
    subset = [row for row in rows if str(row["task_id"]) in selected_ids]
    write_jsonl(output, subset)
    return {"source_rows": len(rows), "subset_rows": len(subset), "output": str(output)}


def prepare_livecodebench(data_dir: Path, answers: Path, output_dir: Path) -> dict[str, Any]:
    selected_ids = answer_ids(answers, "question_id")
    output_dir.mkdir(parents=True, exist_ok=True)
    seen_source_ids: set[str] = set()
    found_selected_ids: set[str] = set()
    source_count = 0
    for name in LCB_RELEASE_FILES:
        source_path = data_dir / name
        output_path = output_dir / name
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        with source_path.open(encoding="utf-8") as source, temporary.open(
            "w", encoding="utf-8"
        ) as destination:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                question_id = str(row.get("question_id") or "")
                if not question_id or question_id in seen_source_ids:
                    raise RuntimeError(
                        f"source has empty or duplicate question_id values: {data_dir}"
                    )
                seen_source_ids.add(question_id)
                source_count += 1
                if question_id in selected_ids:
                    destination.write(line if line.endswith("\n") else line + "\n")
                    found_selected_ids.add(question_id)
        temporary.replace(output_path)

    missing = sorted(selected_ids - found_selected_ids)
    if missing:
        raise RuntimeError(f"LiveCodeBench answers contain unknown question ids: {missing[:5]}")
    return {
        "source_rows": source_count,
        "subset_rows": len(found_selected_ids),
        "output_dir": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize BigCodeBench and LiveCodeBench subsets matching answers."
    )
    parser.add_argument("--bigcodebench-data", required=True)
    parser.add_argument("--bigcodebench-complete-answers", required=True)
    parser.add_argument("--bigcodebench-instruct-answers", required=True)
    parser.add_argument("--livecodebench-data-dir", required=True)
    parser.add_argument("--livecodebench-answers", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    result = {
        "event": "prepared_codebench_subsets",
        "bigcodebench": prepare_bigcodebench(
            Path(args.bigcodebench_data),
            Path(args.bigcodebench_complete_answers),
            out_dir / "bigcodebench_complete.jsonl",
        ),
        "bigcodebench_instruct": prepare_bigcodebench(
            Path(args.bigcodebench_data),
            Path(args.bigcodebench_instruct_answers),
            out_dir / "bigcodebench_instruct.jsonl",
        ),
        "livecodebench": prepare_livecodebench(
            Path(args.livecodebench_data_dir),
            Path(args.livecodebench_answers),
            out_dir / "livecodebench",
        ),
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
