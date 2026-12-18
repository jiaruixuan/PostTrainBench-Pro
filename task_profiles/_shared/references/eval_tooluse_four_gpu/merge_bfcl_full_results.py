#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--non-web", type=Path, required=True)
    parser.add_argument("--web", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = load_rows(args.non_web) + load_rows(args.web)
    scored = [row for row in rows if row.get("scored", True)]
    ids = [row["id"] for row in scored]
    duplicates = [
        sample_id for sample_id, count in Counter(ids).items() if count > 1
    ]
    if duplicates:
        raise SystemExit(f"duplicate scored IDs: {duplicates[:10]}")
    if len(scored) != 5106:
        raise SystemExit(f"expected 5106 scored rows, found {len(scored)}")

    by_category = defaultdict(lambda: {"n": 0, "ok": 0, "errors": Counter()})
    for row in scored:
        item = by_category[row["category"]]
        item["n"] += 1
        item["ok"] += int(bool(row.get("ok")))
        if not row.get("ok"):
            item["errors"][str(row.get("error_type") or "UNKNOWN")] += 1

    summary_by_category = {}
    for category, item in sorted(by_category.items()):
        summary_by_category[category] = {
            "n": item["n"],
            "ok": item["ok"],
            "acc": item["ok"] / item["n"] if item["n"] else 0.0,
            "errors": dict(item["errors"]),
        }

    ok = sum(bool(row.get("ok")) for row in scored)
    runner_errors = sum(
        row.get("error_type") == "RUNNER_ERROR" for row in scored
    )
    summary = {
        "rows": len(scored),
        "ok": ok,
        "acc": ok / len(scored),
        "runner_error_rows": runner_errors,
        "by_category": summary_by_category,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
