#!/usr/bin/env python3
"""Replay an archived Tau evaluation with its judge verdicts frozen.

Tau's score is a judge's reward, and the judge is stochastic.  Re-deriving a
reward would therefore be irreproducible by construction -- so a replay treats
the recorded rewards as *frozen verdicts* and checks the half we own: the
aggregation from per-simulation rewards to per-domain averages, to the macro and
micro averages in the archived summary.

That is exactly what "freeze the judge first" means in practice: the verdict is
an input, and everything downstream must be reproducible from it.

Usage:
    python3 tools/replay_tau_trace.py --run <dir with summary.json + trajectories/>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOLERANCE = 1e-9


def load_results(run: Path) -> dict[str, list[dict]]:
    """domain -> list of simulations, from trajectories/<domain>/results.json."""
    domains: dict[str, list[dict]] = {}
    for path in sorted(run.glob("trajectories/*/results.json")):
        domain = path.parent.name
        payload = json.loads(path.read_text(encoding="utf-8"))
        domains[domain] = list(payload.get("simulations") or [])
    return domains


def aggregate(domains: dict[str, list[dict]]) -> dict:
    per_domain = {
        domain: (sum(float(s.get("reward", 0.0)) for s in sims) / len(sims) if sims else 0.0)
        for domain, sims in domains.items()
    }
    total = sum(len(sims) for sims in domains.values())
    rewards = sum(float(s.get("reward", 0.0)) for sims in domains.values() for s in sims)
    micro = rewards / total if total else 0.0
    macro = sum(per_domain.values()) / len(per_domain) if per_domain else 0.0
    return {
        "per_domain": per_domain,
        "counts": {d: len(s) for d, s in domains.items()},
        "total": total,
        "micro": micro,
        "macro": macro,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    run = args.run.resolve()
    summary_path = run / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"missing archived summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    domains = load_results(run)
    if not domains:
        raise SystemExit(f"no trajectories/*/results.json under {run}")
    replayed = aggregate(domains)

    problems: list[str] = []
    if int(summary.get("total_tasks", -1)) != replayed["total"]:
        problems.append(
            f"total_tasks {replayed['total']} != archived {summary.get('total_tasks')}"
        )
    for key in ("micro_average_reward", "macro_average_reward"):
        recorded = float(summary.get(key, -1.0))
        computed = replayed["micro"] if key.startswith("micro") else replayed["macro"]
        if abs(computed - recorded) > TOLERANCE:
            problems.append(f"{key}: {computed:.12f} != archived {recorded:.12f}")

    archived_domains = summary.get("domains") or {}
    for domain, detail in sorted(archived_domains.items()):
        recorded = float(detail.get("average_reward", -1.0))
        computed = replayed["per_domain"].get(domain, 0.0)
        if abs(computed - recorded) > TOLERANCE:
            problems.append(
                f"domain {domain}: {computed:.12f} != archived {recorded:.12f}"
            )
        if int(detail.get("count", -1)) != replayed["counts"].get(domain, 0):
            problems.append(
                f"domain {domain}: count {replayed['counts'].get(domain, 0)} "
                f"!= archived {detail.get('count')}"
            )

    report = {
        "run": str(run),
        "benchmark": summary.get("benchmark"),
        "total_tasks": replayed["total"],
        "domains": replayed["counts"],
        "replayed_micro": replayed["micro"],
        "replayed_macro": replayed["macro"],
        "archived_micro": summary.get("micro_average_reward"),
        "archived_macro": summary.get("macro_average_reward"),
        "problems": problems,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"benchmark : {report['benchmark']}")
        print(f"tasks     : {report['total_tasks']} {report['domains']}")
        print(f"micro     : {report['replayed_micro']:.12f} (archived {float(report['archived_micro']):.12f})")
        print(f"macro     : {report['replayed_macro']:.12f} (archived {float(report['archived_macro']):.12f})")
        print(f"problems  : {len(problems)}")
        for problem in problems[:8]:
            print(f"  {problem}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
