#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_answers(path: Path) -> dict[str, str]:
    answers: dict[str, str] = {}
    for row in read_jsonl(path):
        answers[row["task_id"]] = row["solution"]
    return answers


def evaluate_one(args: tuple[dict[str, Any], str, str, float]) -> dict[str, Any]:
    problem, solution, repo, timeout = args
    sys.path.insert(0, repo)
    from bigcodebench import eval as bcb_eval  # type: ignore

    bcb_eval.TIMEOUT_LIMIT = timeout
    status, details = bcb_eval.untrusted_check(
        solution,
        problem["test"],
        problem["entry_point"],
        max_as_limit=30 * 1024,
        max_data_limit=30 * 1024,
        max_stack_limit=10,
        min_time_limit=1,
        gt_time_limit=timeout,
    )
    return {
        "task_id": problem["task_id"],
        "passed": status == bcb_eval.PASS,
        "status": status,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--official-repo", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    problems = read_jsonl(Path(args.data))
    answers = load_answers(Path(args.answers))
    missing = [row["task_id"] for row in problems if row["task_id"] not in answers]
    if missing:
        raise RuntimeError(f"missing {len(missing)} answers, first={missing[:5]}")

    repo = str(Path(args.official_repo).resolve())
    tasks = [(row, answers[row["task_id"]], repo, args.timeout) for row in problems]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_to_id = {executor.submit(evaluate_one, task): task[0]["task_id"] for task in tasks}
        for idx, future in enumerate(as_completed(future_to_id), 1):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(
                    {
                        "task_id": future_to_id[future],
                        "passed": False,
                        "status": "exception",
                        "details": repr(exc),
                    }
                )
            if idx % 50 == 0 or idx == len(tasks):
                print(json.dumps({"event": "progress", "done": idx, "total": len(tasks)}), flush=True)

    results.sort(key=lambda row: int(row["task_id"].split("/")[-1]))
    correct = sum(1 for row in results if row["passed"])
    report = {
        "answers": args.answers,
        "data": args.data,
        "total": len(results),
        "correct": correct,
        "pass@1": correct / max(len(results), 1) * 100,
        "results": results,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "evaluated",
                "total": len(results),
                "correct": correct,
                "pass@1": round(report["pass@1"], 4),
                "output": str(out_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
    os._exit(0)
