#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import pickle
import sys
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_release(data_dir: Path, release_version: str) -> list[dict[str, Any]]:
    files_by_release = {
        "release_v1": ["test.jsonl"],
        "release_v2": ["test.jsonl", "test2.jsonl"],
        "release_v3": ["test.jsonl", "test2.jsonl", "test3.jsonl"],
        "release_v4": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl"],
        "release_v5": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl"],
        "release_v6": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"],
        "release_latest": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"],
    }
    rows: list[dict[str, Any]] = []
    for name in files_by_release[release_version]:
        rows.extend(read_jsonl(data_dir / name))
    rows.sort(key=lambda row: str(row["question_id"]))
    return rows


def load_answers(path: Path) -> dict[str, str]:
    answers = {}
    for row in read_jsonl(path):
        answers[str(row["question_id"])] = str(row.get("code", ""))
    return answers


def decode_tests(value: str) -> list[dict[str, Any]]:
    try:
        return json.loads(value)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(value.encode("utf-8")))))


def evaluation_sample(row: dict[str, Any]) -> dict[str, str]:
    public_tests = json.loads(row["public_test_cases"])
    private_tests = decode_tests(row["private_test_cases"])
    metadata = json.loads(row["metadata"])
    tests = public_tests + private_tests
    return {
        "input_output": json.dumps(
            {
                "inputs": [test["input"] for test in tests],
                "outputs": [test["output"] for test in tests],
                "fn_name": metadata.get("func_name", None),
            }
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--official-repo", required=True)
    parser.add_argument("--release-version", default="release_latest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=6)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.official_repo).resolve()))
    from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics  # type: ignore

    rows = load_release(Path(args.data_dir), args.release_version)
    answers = load_answers(Path(args.answers))
    missing = [str(row["question_id"]) for row in rows if str(row["question_id"]) not in answers]
    if missing:
        raise RuntimeError(f"missing {len(missing)} answers, first={missing[:5]}")

    samples = [evaluation_sample(row) for row in rows]
    generations = [[answers[str(row["question_id"])]] for row in rows]
    metrics, results, metadata = codegen_metrics(
        samples,
        generations,
        k_list=[1],
        num_process_evaluate=args.workers,
        timeout=args.timeout,
        debug=False,
    )
    graded = []
    for idx in sorted(results):
        graded.append(all(value > 0 for value in results[idx][0]))

    report = {
        "answers": args.answers,
        "release_version": args.release_version,
        "total": len(rows),
        "correct": sum(graded),
        "pass@1": float(metrics["pass@1"]) * 100,
        "metrics": metrics,
        "graded": dict(zip([str(row["question_id"]) for row in rows], graded)),
        "metadata": metadata,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "evaluated",
                "release_version": args.release_version,
                "total": len(rows),
                "correct": report["correct"],
                "pass@1": round(report["pass@1"], 4),
                "output": str(out_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
