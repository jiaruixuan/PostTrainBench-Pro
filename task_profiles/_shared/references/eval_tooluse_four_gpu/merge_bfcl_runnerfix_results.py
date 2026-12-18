#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


AFFECTED_COUNTS = {
    "multi_turn_long_context": 200,
    "memory_kv": 155,
    "memory_vector": 155,
    "memory_rec_sum": 155,
    "web_search_base": 100,
    "web_search_no_snippet": 100,
}
AFFECTED = set(AFFECTED_COUNTS)


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def scored_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row.get("scored", True)]


def validate_rerun(rows: list[dict]) -> None:
    scored = scored_rows(rows)
    counts = Counter(row["category"] for row in scored)
    if counts != Counter(AFFECTED_COUNTS):
        raise SystemExit(
            f"affected scored category mismatch: expected={AFFECTED_COUNTS} "
            f"actual={dict(counts)}"
        )
    ids = [row["id"] for row in scored]
    duplicates = [key for key, count in Counter(ids).items() if count > 1]
    if duplicates:
        raise SystemExit(f"duplicate rerun scored IDs: {duplicates[:10]}")
    runner_errors = [
        row["id"] for row in rows if row.get("error_type") == "RUNNER_ERROR"
    ]
    if runner_errors:
        raise SystemExit(f"rerun still contains RUNNER_ERROR: {runner_errors[:10]}")


def summarize(rows: list[dict]) -> dict:
    scored = scored_rows(rows)
    by_category = defaultdict(lambda: {"n": 0, "ok": 0, "errors": Counter()})
    for row in scored:
        item = by_category[row["category"]]
        item["n"] += 1
        item["ok"] += int(bool(row.get("ok")))
        if not row.get("ok"):
            item["errors"][str(row.get("error_type") or "UNKNOWN")] += 1

    category_summary = {}
    for category, item in sorted(by_category.items()):
        category_summary[category] = {
            "n": item["n"],
            "ok": item["ok"],
            "acc": item["ok"] / item["n"] if item["n"] else 0.0,
            "errors": dict(item["errors"]),
        }

    ok = sum(bool(row.get("ok")) for row in scored)
    return {
        "raw_rows": len(rows),
        "scored_rows": len(scored),
        "ok": ok,
        "acc": ok / len(scored) if scored else 0.0,
        "runner_error_rows": sum(
            row.get("error_type") == "RUNNER_ERROR" for row in rows
        ),
        "by_category": category_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-full", type=Path, required=True)
    parser.add_argument("--non-web", type=Path, required=True)
    parser.add_argument("--web", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    old_rows = load_rows(args.old_full)
    rerun_rows = load_rows(args.non_web) + load_rows(args.web)
    validate_rerun(rerun_rows)

    kept_old = [row for row in old_rows if row.get("category") not in AFFECTED]
    merged = kept_old + rerun_rows
    scored = scored_rows(merged)
    scored_ids = [row["id"] for row in scored]
    duplicates = [
        key for key, count in Counter(scored_ids).items() if count > 1
    ]
    if duplicates:
        raise SystemExit(f"duplicate merged scored IDs: {duplicates[:10]}")
    if len(scored) != 5106:
        raise SystemExit(f"expected 5106 merged scored rows, got {len(scored)}")

    summary = summarize(merged)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
