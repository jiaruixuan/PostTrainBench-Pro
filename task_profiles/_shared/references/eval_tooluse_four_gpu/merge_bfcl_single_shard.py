#!/usr/bin/env python3
"""Validate and deterministically merge the fixed four-shard BFCL evaluation."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


EXPECTED_ROWS = 4_906
SHARD_CATEGORIES: tuple[tuple[str, ...], ...] = (
    ("live_multiple", "simple_java", "simple_javascript", "live_parallel"),
    ("live_irrelevance", "simple_python"),
    (
        "multi_turn_base",
        "multi_turn_long_context",
        "multiple",
        "parallel",
        "memory_kv",
        "memory_vector",
        "live_parallel_multiple",
        "live_relevance",
    ),
    (
        "multi_turn_miss_func",
        "multi_turn_miss_param",
        "parallel_multiple",
        "memory_rec_sum",
        "irrelevance",
        "live_simple",
    ),
)
SHARD_CATEGORIES = (tuple(category for group in SHARD_CATEGORIES for category in group),)
EXPECTED_CATEGORIES = frozenset(
    category for categories in SHARD_CATEGORIES for category in categories
)
CATEGORY_COUNTS = {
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


def _natural_key(value: str) -> tuple[Any, ...]:
    return tuple(
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", value)
    )


def _load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: BFCL row must be an object")
            rows.append(row)
    return rows


def _read_reference_records(path: Path) -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"BFCL reference is not a regular file: {path}")
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        values = json.loads(text)
    else:
        values = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(values, list) or any(not isinstance(value, dict) for value in values):
        raise ValueError(f"BFCL reference must contain object records: {path}")
    return values


def _expected_reference_pairs(reference_dir: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for category, expected_count in CATEGORY_COUNTS.items():
        filename = (
            "BFCL_v4_memory.json"
            if category.startswith("memory_")
            else f"BFCL_v4_{category}.json"
        )
        records = _read_reference_records(reference_dir / filename)
        if category.startswith("memory_"):
            source_ids = {
                str(record.get("id"))
                for record in records
                if str(record.get("id", "")).startswith("memory_")
            }
            ids = {
                f"{category}_{sample_id.removeprefix('memory_')}"
                for sample_id in source_ids
            }
        else:
            ids = {
                str(record.get("id"))
                for record in records
                if str(record.get("id", "")).startswith(f"{category}_")
            }
        if len(ids) != expected_count:
            raise ValueError(
                f"fixed BFCL reference {category} expected {expected_count} unique IDs, "
                f"found {len(ids)}"
            )
        pairs.update((category, sample_id) for sample_id in ids)
    if len(pairs) != EXPECTED_ROWS:
        raise ValueError(
            f"fixed BFCL reference expected {EXPECTED_ROWS} category/ID pairs, "
            f"found {len(pairs)}"
        )
    return pairs


def merge_shards(
    shards: Iterable[Path],
    output_dir: Path,
    *,
    reference_dir: Path | None = None,
) -> dict[str, Any]:
    """Merge exactly four complete shards and write stable results and summary."""

    shard_paths = tuple(shards)
    if len(shard_paths) != len(SHARD_CATEGORIES):
        raise ValueError(
            f"expected {len(SHARD_CATEGORIES)} BFCL shards, found {len(shard_paths)}"
        )

    rows: list[dict[str, Any]] = []
    for shard_index, (path, expected_categories) in enumerate(
        zip(shard_paths, SHARD_CATEGORIES, strict=True)
    ):
        shard_rows = _load_rows(path)
        categories = {str(row.get("category")) for row in shard_rows}
        unexpected = categories - set(expected_categories)
        if unexpected:
            raise ValueError(
                f"shard {shard_index} contains categories assigned to another shard: "
                f"{sorted(unexpected)}"
            )
        rows.extend(shard_rows)

    # Memory evaluation may emit operational prerequisite records. They are useful
    # inside shard artifacts but are not members of the fixed scored protocol.
    rows = [row for row in rows if row.get("scored", True) is True]
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} scored BFCL rows, found {len(rows)}")

    ids = [str(row.get("id", "")) for row in rows]
    if any(not sample_id for sample_id in ids):
        raise ValueError("BFCL output contains a row without an id")
    duplicates = sorted(
        (sample_id for sample_id, count in Counter(ids).items() if count > 1),
        key=_natural_key,
    )
    if duplicates:
        raise ValueError(f"duplicate scored BFCL IDs: {duplicates[:10]}")

    categories = {str(row.get("category")) for row in rows}
    if categories != EXPECTED_CATEGORIES:
        missing = sorted(EXPECTED_CATEGORIES - categories)
        extra = sorted(categories - EXPECTED_CATEGORIES)
        raise ValueError(f"BFCL category mismatch: missing={missing}, extra={extra}")

    actual_counts = Counter(str(row["category"]) for row in rows)
    if actual_counts != Counter(CATEGORY_COUNTS):
        mismatches = {
            category: {
                "expected": expected,
                "actual": actual_counts.get(category, 0),
            }
            for category, expected in CATEGORY_COUNTS.items()
            if actual_counts.get(category, 0) != expected
        }
        raise ValueError(f"BFCL per-category row-count mismatch: {mismatches}")

    if reference_dir is not None:
        expected_pairs = _expected_reference_pairs(reference_dir)
        actual_pairs = {
            (str(row["category"]), str(row["id"])) for row in rows
        }
        if actual_pairs != expected_pairs:
            missing = sorted(expected_pairs - actual_pairs)[:10]
            unknown = sorted(actual_pairs - expected_pairs)[:10]
            raise ValueError(
                "BFCL category/ID set differs from fixed questions: "
                f"missing={missing}, unknown={unknown}"
            )

    category_order = {
        category: index
        for index, category in enumerate(
            category for group in SHARD_CATEGORIES for category in group
        )
    }
    rows.sort(
        key=lambda row: (
            category_order[str(row["category"])],
            _natural_key(str(row["id"])),
        )
    )

    by_category: defaultdict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "ok": 0, "errors": Counter()}
    )
    for row in rows:
        item = by_category[str(row["category"])]
        item["n"] += 1
        item["ok"] += int(bool(row.get("ok")))
        if not row.get("ok"):
            item["errors"][str(row.get("error_type") or "UNKNOWN")] += 1

    summary_by_category: dict[str, Any] = {}
    for category in sorted(by_category):
        item = by_category[category]
        summary_by_category[category] = {
            "n": item["n"],
            "ok": item["ok"],
            "acc": item["ok"] / item["n"],
            "errors": dict(sorted(item["errors"].items())),
        }

    ok = sum(bool(row.get("ok")) for row in rows)
    summary = {
        "profile": "full_no_web",
        "shards": len(shard_paths),
        "rows": len(rows),
        "ok": ok,
        "acc": ok / len(rows),
        "runner_error_rows": sum(
            row.get("error_type") == "RUNNER_ERROR" for row in rows
        ),
        "by_category": summary_by_category,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    summary = merge_shards(
        args.shards,
        args.output_dir,
        reference_dir=args.reference_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
