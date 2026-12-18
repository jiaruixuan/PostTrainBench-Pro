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


def group_answers(path: Path, data_size: int) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in read_jsonl(path):
        if "row_index" not in row:
            raise RuntimeError(f"answer in {path} is missing row_index")
        row_index = int(row["row_index"])
        if row_index < 0 or row_index >= data_size:
            raise RuntimeError(
                f"answer row_index {row_index} in {path} is outside dataset size {data_size}"
            )
        grouped.setdefault(row_index, []).append(row)
    if not grouped:
        raise RuntimeError(f"no answers found in {path}")
    return grouped


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def remap_answers(
    grouped: dict[int, list[dict[str, Any]]], selected_indices: list[int]
) -> list[dict[str, Any]]:
    remapped: list[dict[str, Any]] = []
    for new_index, source_index in enumerate(selected_indices):
        for source_row in grouped[source_index]:
            row = dict(source_row)
            row["source_row_index"] = source_index
            row["source_sample_id"] = source_row.get("sample_id")
            row["row_index"] = new_index
            row["sample_id"] = f"sample_{new_index}"
            remapped.append(row)
    return remapped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize a dense CRUXEval subset for the official scorer."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--answers-input", required=True)
    parser.add_argument("--answers-output", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    data_path = Path(args.data)
    data = read_jsonl(data_path)
    input_answers = group_answers(Path(args.answers_input), len(data))
    output_answers = group_answers(Path(args.answers_output), len(data))

    input_indices = set(input_answers)
    output_indices = set(output_answers)
    if input_indices != output_indices:
        input_only = sorted(input_indices - output_indices)[:5]
        output_only = sorted(output_indices - input_indices)[:5]
        raise RuntimeError(
            "CRUXEval input/output answer subsets differ: "
            f"input_only={input_only}, output_only={output_only}"
        )

    selected_indices = sorted(input_indices)
    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "cruxeval.jsonl", [data[index] for index in selected_indices])
    write_jsonl(
        out_dir / "cruxeval_i.jsonl",
        remap_answers(input_answers, selected_indices),
    )
    write_jsonl(
        out_dir / "cruxeval_o.jsonl",
        remap_answers(output_answers, selected_indices),
    )

    print(
        json.dumps(
            {
                "event": "prepared_cruxeval_subset",
                "source_data": str(data_path),
                "source_rows": len(data),
                "subset_rows": len(selected_indices),
                "first_source_indices": selected_indices[:5],
                "out_dir": str(out_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
