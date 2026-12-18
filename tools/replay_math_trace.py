#!/usr/bin/env python3
"""Replay an archived Math trace through the current evaluator.

Response replay is the second half of the parity gate: take the model output
that was actually recorded, run it through today's extraction and answer
normalisation, and check that every recorded ``pred`` and ``correct`` value
comes back unchanged.  No model, no GPU, no network.

The archived trace stores one JSONL row per enforced sample:

    {bench, id, repeat, question, gold, response, pred, correct, ...}

Usage:
    python3 tools/replay_math_trace.py --trace <dir> [--json]

Exit code 0 means every row agreed; 1 means at least one mismatch (the first
few are printed with the offending fields); 2 means the trace was unusable.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_EVALUATOR = REPO / "task_profiles/_shared/references/math_5bench_eval/eval_math.py"


def load_evaluator(path: Path):
    # The evaluator imports its sibling render_model_prompt, exactly as it does
    # when the launcher runs it from inside the bundle.
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("replay_eval_math", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import evaluator: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def part_files(trace: Path) -> list[Path]:
    return sorted(trace.glob("*.part*.jsonl"))


def replay(trace: Path, evaluator_path: Path) -> dict:
    evaluator = load_evaluator(evaluator_path)
    files = part_files(trace)
    if not files:
        raise SystemExit(f"no *.part*.jsonl under {trace}")

    rows = 0
    mismatches = []
    benches: dict[str, int] = {}
    per_bench: dict[str, dict[str, list[bool]]] = {}
    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                rows += 1
                benches[row["bench"]] = benches.get(row["bench"], 0) + 1
                pred = evaluator.extract_answer(str(row.get("response") or ""))
                correct = evaluator.normalize_answer(pred) == evaluator.normalize_answer(
                    row.get("gold")
                )
                per_bench.setdefault(row["bench"], {}).setdefault(
                    str(row["id"]), []
                ).append(correct)
                if pred == str(row.get("pred")) and correct == bool(row.get("correct")):
                    continue
                if len(mismatches) < 5:
                    mismatches.append(
                        {
                            "file": path.name,
                            "bench": row["bench"],
                            "id": row["id"],
                            "repeat": row["repeat"],
                            "stored_pred": row.get("pred"),
                            "replayed_pred": pred,
                            "stored_correct": bool(row.get("correct")),
                            "replayed_correct": correct,
                        }
                    )
                else:
                    mismatches.append({"bench": row["bench"], "id": row["id"]})

    return {
        "trace": str(trace),
        "files": [path.name for path in files],
        "rows": rows,
        "mismatches": len(mismatches),
        "first_mismatches": mismatches[:5],
        "benches": dict(sorted(benches.items())),
        "per_bench": per_bench,
    }


def score(report_benches: dict[str, dict[str, list[bool]]], summary: dict) -> dict:
    """Missing samples count as incorrect; that is what the legacy reference did."""
    families: dict[str, float] = {}
    for bench, expected in summary["suites"].items():
        repeats = int(expected["expected_repeats_per_problem"])
        problems = int(expected["expected_problems"])
        observed = report_benches.get(bench, {})
        # Problem ids are opaque strings; a problem with no rows at all simply
        # contributes nothing, which is exactly "missing counts as incorrect".
        total = sum(
            sum(1 for ok in samples if ok) / repeats for samples in observed.values()
        )
        families[bench] = total / problems
    primary = sum(families.values()) / len(families)
    return {"families": families, "primary_score": primary}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--evaluator", type=Path, default=DEFAULT_EVALUATOR)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--summary", type=Path, help="archived summary for expected counts")
    parser.add_argument("--expect-primary", type=float)
    args = parser.parse_args()

    report = replay(args.trace.resolve(), args.evaluator.resolve())
    if args.summary is not None:
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        report["score"] = score(report.pop("per_bench"), summary)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"trace    : {report['trace']}")
        print(f"files    : {', '.join(report['files'])}")
        print(f"rows     : {report['rows']}")
        print(f"benches  : {report['benches']}")
        print(f"mismatch : {report['mismatches']}")
        if "score" in report:
            for bench, value in report["score"]["families"].items():
                print(f"  {bench:8s} {value:.12f}")
            print(f"primary  : {report['score']['primary_score']:.12f}")
        for item in report["first_mismatches"]:
            print(f"  {item}")
    if report["mismatches"]:
        return 1
    if args.expect_primary is not None:
        delta = abs(report["score"]["primary_score"] - args.expect_primary)
        print(f"expected : {args.expect_primary:.12f}   |delta| = {delta:.3e}")
        return 0 if delta < 1e-9 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
