"""Response replay for Tau, with the judge verdicts frozen.

Tau's reward comes from a judge, and the judge is stochastic: re-deriving a
reward would not be reproducible.  Freezing the verdict means treating the
recorded per-simulation reward as an input, and then requiring everything
downstream -- per-domain means, micro average, macro average -- to be
reproducible from it.

That is what these tests check, on every archived run that kept its
trajectories.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools/replay_tau_trace.py"
RUNS = REPO.parent / "posttrain-environment/system/runs"


def archived_traces(limit: int = 3) -> list[Path]:
    if not RUNS.is_dir():
        return []
    found: list[Path] = []
    for results in sorted(RUNS.glob("*/outputs/tau_sidecar/runs/*/trajectories/*/results.json")):
        run = results.parents[2]
        if not (run / "summary.json").is_file():
            continue
        if run in found:
            continue
        found.append(run)
        if len(found) >= limit:
            break
    return found


class TauResponseReplayTest(unittest.TestCase):
    def test_archived_evaluations_replay_with_frozen_verdicts(self) -> None:
        traces = archived_traces()
        if not traces:
            self.skipTest("no archived Tau evaluation with trajectories is mounted")
        for run in traces:
            with self.subTest(run=str(run.relative_to(RUNS))):
                result = subprocess.run(
                    [sys.executable, str(TOOL), "--run", str(run), "--json"],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report["problems"], [])
                self.assertEqual(report["total_tasks"], 60)
                self.assertEqual(set(report["domains"]), {"airline", "retail"})


if __name__ == "__main__":
    unittest.main()
