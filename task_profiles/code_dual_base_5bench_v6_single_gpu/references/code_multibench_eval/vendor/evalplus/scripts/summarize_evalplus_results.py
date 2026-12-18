#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def status_name(value: Any) -> str:
    if isinstance(value, list) and value:
        return str(value[0])
    return str(value)


def summarize_one(path: Path) -> dict[str, Any]:
    data = load_json(path)
    eval_data = data["eval"]
    total = len(eval_data)
    base_correct = 0
    plus_correct = 0
    for task_results in eval_data.values():
        result = task_results[0]
        base_pass = status_name(result.get("base_status", result.get("base"))) == "pass"
        plus_pass = status_name(result.get("plus_status", result.get("plus"))) == "pass"
        base_correct += int(base_pass)
        plus_correct += int(base_pass and plus_pass)
    return {
        "path": str(path),
        "total": total,
        "base_correct": base_correct,
        "base_accuracy": base_correct / total if total else 0.0,
        "plus_correct": plus_correct,
        "plus_accuracy": plus_correct / total if total else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--output")
    args = parser.parse_args()

    rows = {Path(path).stem.replace("_eval_results", ""): summarize_one(Path(path)) for path in args.paths}
    text = json.dumps(rows, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
