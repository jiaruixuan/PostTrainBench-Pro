#!/usr/bin/env python3
"""Replay an archived Code evaluation through today's aggregation.

Three things can be checked from an archive without a GPU or a sandbox:

  * per-component pass counts, from the per-sample verdicts the evaluator saved
    (shape differs per benchmark family);
  * family scores, as the mean of their components;
  * the primary score, as the equal-weight mean over families.

What this does *not* do is re-execute the model's code -- that needs the
container runtime and is the reason Code replay is harder than Math or BFCL.
The per-sample verdicts are the evaluator's own record, so reproducing the
scores from them proves the published number does not depend on anything this
refactor touched.

Usage:
    python3 tools/replay_code_trace.py --run <dir with summary.json + evals/>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOLERANCE = 1e-9


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def per_sample_verdicts(payload: dict) -> list[bool] | None:
    """Return one boolean per sample, or None when the shape is not per-sample."""
    if "raw_scored_generations" in payload:
        # cruxeval: {sample_id: [bool, ...]} -- one entry list per sample.
        return [any(flags) for flags in payload["raw_scored_generations"].values()]
    if "results" in payload and isinstance(payload["results"], list):
        # bigcodebench: [{"task_id": ..., "passed": bool, ...}, ...]
        return [bool(item.get("passed")) for item in payload["results"]]
    if "graded" in payload and isinstance(payload["graded"], dict):
        # livecodebench: {task_id: bool}
        return [bool(value) for value in payload["graded"].values()]
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    run = args.run.resolve()
    summary_path = run / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"missing archived summary: {summary_path}")
    summary = load_json(summary_path)
    per_benchmark = summary.get("per_benchmark") or {}
    families = summary.get("families") or {}
    if not per_benchmark or not families:
        raise SystemExit("archived summary has no per_benchmark/families")

    problems: list[str] = []
    row_verified: list[str] = []
    component_scores: dict[str, float] = {}

    for name, recorded in sorted(per_benchmark.items()):
        eval_path = run / "evals" / f"{name}.eval.json"
        score = float(recorded.get("score", 0.0))
        component_scores[name] = score
        if not eval_path.is_file():
            continue
        verdicts = per_sample_verdicts(load_json(eval_path))
        if verdicts is None:
            continue
        row_verified.append(name)
        passed, total = sum(1 for ok in verdicts if ok), len(verdicts)
        if int(recorded.get("total", -1)) != total:
            problems.append(f"{name}: total {total} != archived {recorded.get('total')}")
        if int(recorded.get("passed", -1)) != passed:
            problems.append(f"{name}: passed {passed} != archived {recorded.get('passed')}")
        recomputed = passed / total if total else 0.0
        if abs(recomputed - score) > TOLERANCE:
            problems.append(
                f"{name}: score {recomputed:.12f} != archived {score:.12f}"
            )

    family_scores: dict[str, float] = {}
    for family, detail in sorted(families.items()):
        components = detail.get("components") or []
        values = [component_scores[c] for c in components if c in component_scores]
        if not values:
            problems.append(f"family {family}: no known components")
            continue
        computed = sum(values) / len(values)
        family_scores[family] = computed
        recorded = float(detail.get("score", -1.0))
        if abs(computed - recorded) > TOLERANCE:
            problems.append(
                f"family {family}: {computed:.12f} != archived {recorded:.12f}"
            )

    primary = (
        sum(family_scores.values()) / len(family_scores) if family_scores else 0.0
    )
    recorded_primary = float(summary.get("primary_score", -1.0))
    if abs(primary - recorded_primary) > TOLERANCE:
        problems.append(
            f"primary: {primary:.12f} != archived {recorded_primary:.12f}"
        )

    report = {
        "run": str(run),
        "protocol": (summary.get("evaluation_protocol") or {}).get("protocol_id"),
        "components": len(per_benchmark),
        "row_verified": row_verified,
        "families": len(family_scores),
        "replayed_primary": primary,
        "archived_primary": recorded_primary,
        "problems": problems,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"components  : {report['components']} (row-verified {len(row_verified)})")
        print(f"families    : {report['families']}")
        print(f"replayed    : {primary:.12f}")
        print(f"archived    : {recorded_primary:.12f}")
        print(f"problems    : {len(problems)}")
        for problem in problems[:8]:
            print(f"  {problem}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
