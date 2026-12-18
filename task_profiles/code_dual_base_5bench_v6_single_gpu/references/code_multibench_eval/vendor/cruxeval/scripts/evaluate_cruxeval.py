#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    product = 1.0
    for value in range(n - c + 1, n + 1):
        product *= 1.0 - k / value
    return 1.0 - product


def load_generations(path: Path, n_samples: int) -> dict[str, list[str]]:
    generations: dict[str, list[str]] = {f"sample_{idx}": [] for idx in range(n_samples)}
    for row in read_jsonl(path):
        idx = int(row["row_index"])
        generations[f"sample_{idx}"].append(str(row.get("generation", "")))
    missing = [sample_id for sample_id, gens in generations.items() if not gens]
    if missing:
        raise RuntimeError(f"missing generations for {len(missing)} samples, first missing={missing[:5]}")
    return generations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["input", "output"], required=True)
    parser.add_argument("--official-repo", required=True)
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()

    official_eval = Path(args.official_repo).resolve() / "evaluation"
    sys.path.insert(0, str(official_eval))
    from utils_general import evaluate_score  # type: ignore

    dataset = read_jsonl(Path(args.data))
    references = [(doc["code"], doc["input"], doc["output"]) for doc in dataset]
    generations = load_generations(Path(args.answers), len(dataset))
    generations_list = [generations[f"sample_{idx}"] for idx in range(len(dataset))]

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        scored = list(executor.map(evaluate_score, zip(generations_list, references, [args.mode] * len(dataset))))

    pass_at_1s = []
    pass_at_5s = []
    for result in scored:
        correct = result.count(True)
        total = len(result)
        pass_at_1s.append(pass_at_k(total, correct, 1))
        pass_at_5s.append(pass_at_k(total, correct, 5))

    report = {
        "raw_generations": generations,
        "raw_scored_generations": {f"sample_{idx}": scored[idx] for idx in range(len(dataset))},
        "pass_at_1": sum(pass_at_1s) / len(pass_at_1s) * 100,
        "pass_at_5": sum(pass_at_5s) / len(pass_at_5s) * 100,
        "total": len(dataset),
        "mode": args.mode,
        "answers": args.answers,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "evaluated",
                "mode": args.mode,
                "total": len(dataset),
                "pass_at_1": round(report["pass_at_1"], 4),
                "pass_at_5": round(report["pass_at_5"], 4),
                "output": str(out_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
