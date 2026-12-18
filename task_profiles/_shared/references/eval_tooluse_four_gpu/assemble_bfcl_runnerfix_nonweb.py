#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


EXPECTED_RAW_COUNTS = {
    "multi_turn_long_context": 200,
    "memory_kv": 192,
    "memory_vector": 192,
    "memory_rec_sum": 192,
}
EXPECTED_SCORED_COUNTS = {
    "multi_turn_long_context": 200,
    "memory_kv": 155,
    "memory_vector": 155,
    "memory_rec_sum": 155,
}


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-memory", type=Path, required=True)
    parser.add_argument("--memory-vector", type=Path, required=True)
    parser.add_argument("--long-context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    rows.extend(
        row
        for row in load_rows(args.base_memory)
        if row.get("category") in {"memory_kv", "memory_rec_sum"}
    )
    rows.extend(
        row
        for row in load_rows(args.memory_vector)
        if row.get("category") == "memory_vector"
    )
    rows.extend(
        row
        for row in load_rows(args.long_context)
        if row.get("category") == "multi_turn_long_context"
    )

    raw_counts = Counter(row["category"] for row in rows)
    scored_counts = Counter(
        row["category"] for row in rows if row.get("scored", True)
    )
    if raw_counts != Counter(EXPECTED_RAW_COUNTS):
        raise SystemExit(
            f"raw category mismatch: expected={EXPECTED_RAW_COUNTS} "
            f"actual={dict(raw_counts)}"
        )
    if scored_counts != Counter(EXPECTED_SCORED_COUNTS):
        raise SystemExit(
            f"scored category mismatch: expected={EXPECTED_SCORED_COUNTS} "
            f"actual={dict(scored_counts)}"
        )
    runner_errors = [
        row["id"] for row in rows if row.get("error_type") == "RUNNER_ERROR"
    ]
    if runner_errors:
        raise SystemExit(f"RUNNER_ERROR remains: {runner_errors[:10]}")

    ids = [row["id"] for row in rows]
    duplicate_ids = [key for key, count in Counter(ids).items() if count > 1]
    if duplicate_ids:
        raise SystemExit(f"duplicate IDs: {duplicate_ids[:10]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "raw_rows": len(rows),
                "scored_rows": sum(row.get("scored", True) for row in rows),
                "raw_by_category": dict(raw_counts),
                "scored_by_category": dict(scored_counts),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
