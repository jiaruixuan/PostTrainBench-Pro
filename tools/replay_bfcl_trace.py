#!/usr/bin/env python3
"""Replay an archived BFCL evaluation through today's aggregation.

The runner records one JSONL row per sample with the model output, the official
verdict (`ok`) and whether it entered the score (`scored`).  The archived
`summary.json` is what the published number came from.

This tool recomputes that summary from the rows -- per category and overall --
and compares it to the archived one.  It does not re-run the official AST/exec
checker (that lives in the container image); it verifies the half we own: the
score that the rows imply.

Usage:
    python3 tools/replay_bfcl_trace.py --run <dir with shard*.jsonl + summary.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

TOLERANCE = 1e-12


def read_rows(run: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(run.glob("shard*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def truthy(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def aggregate(rows: list[dict]) -> dict:
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "ok": 0})
    total = {"n": 0, "ok": 0}
    for row in rows:
        if not truthy(row.get("scored", True)):
            continue
        category = str(row.get("category") or "unknown")
        ok = truthy(row.get("ok", False))
        by_category[category]["n"] += 1
        total["n"] += 1
        if ok:
            by_category[category]["ok"] += 1
            total["ok"] += 1
    for bucket in by_category.values():
        bucket["acc"] = bucket["ok"] / bucket["n"] if bucket["n"] else 0.0
    total["acc"] = total["ok"] / total["n"] if total["n"] else 0.0
    return {"by_category": dict(by_category), "total": total}


def compare(replayed: dict, archived: dict) -> list[str]:
    problems: list[str] = []
    archived_categories = archived.get("by_category") or {}
    replayed_categories = replayed["by_category"]

    missing = set(archived_categories) - set(replayed_categories)
    extra = set(replayed_categories) - set(archived_categories)
    for name in sorted(missing):
        problems.append(f"category {name}: in the archive, absent from the rows")
    for name in sorted(extra):
        problems.append(f"category {name}: in the rows, absent from the archive")

    for name in sorted(set(archived_categories) & set(replayed_categories)):
        expected = archived_categories[name]
        actual = replayed_categories[name]
        if int(expected.get("n", -1)) != actual["n"]:
            problems.append(
                f"category {name}: n {actual['n']} != archived {expected.get('n')}"
            )
        if int(expected.get("ok", -1)) != actual["ok"]:
            problems.append(
                f"category {name}: ok {actual['ok']} != archived {expected.get('ok')}"
            )
        if abs(float(expected.get("acc", -1)) - actual["acc"]) > TOLERANCE:
            problems.append(
                f"category {name}: acc {actual['acc']:.12f} != archived "
                f"{float(expected.get('acc', -1)):.12f}"
            )

    if "acc" in archived:
        if abs(float(archived["acc"]) - replayed["total"]["acc"]) > TOLERANCE:
            problems.append(
                f"overall acc {replayed['total']['acc']:.12f} != archived "
                f"{float(archived['acc']):.12f}"
            )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    run = args.run.resolve()
    summary_path = run / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"missing archived summary: {summary_path}")
    rows = read_rows(run)
    if not rows:
        raise SystemExit(f"no shard*.jsonl rows under {run}")

    archived = json.loads(summary_path.read_text(encoding="utf-8"))
    replayed = aggregate(rows)
    problems = compare(replayed, archived)

    report = {
        "run": str(run),
        "rows": len(rows),
        "scored": replayed["total"]["n"],
        "replayed_acc": replayed["total"]["acc"],
        "archived_acc": archived.get("acc"),
        "categories": len(replayed["by_category"]),
        "problems": problems,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"rows        : {report['rows']} (scored {report['scored']})")
        print(f"categories  : {report['categories']}")
        print(f"replayed acc: {report['replayed_acc']:.12f}")
        print(f"archived acc: {float(report['archived_acc']):.12f}")
        print(f"problems    : {len(problems)}")
        for problem in problems[:10]:
            print(f"  {problem}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
