"""Response replay for Code: archived per-sample verdicts must give the same score.

Code is scored by executing the model's code, so a full replay needs a sandbox.
What can be checked from the archive is the part we own: per-sample verdicts to
component scores, component scores to family scores, and families to the primary
score.  Where a benchmark family does not save per-sample verdicts, the check
falls back to the aggregation chain and says so in the report.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools/replay_code_trace.py"
RUNS = REPO.parent / "posttrain-environment/system/runs"


def archived_traces(limit: int = 3) -> list[Path]:
    if not RUNS.is_dir():
        return []
    found: list[Path] = []
    for summary in sorted(RUNS.glob("*/outputs/debug/*/summary.json")):
        run = summary.parent
        if not (run / "evals").is_dir():
            continue
        found.append(run)
        if len(found) >= limit:
            break
    return found


class CodeResponseReplayTest(unittest.TestCase):
    def test_archived_evaluations_replay_to_their_summary(self) -> None:
        traces = archived_traces()
        if not traces:
            self.skipTest("no archived Code evaluation is mounted on this host")
        for run in traces:
            with self.subTest(run=str(run.relative_to(RUNS))):
                result = subprocess.run(
                    [sys.executable, str(TOOL), "--run", str(run), "--json"],
                    capture_output=True,
                    text=True,
                    timeout=900,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report["problems"], [])
                self.assertGreaterEqual(report["components"], 5)
                self.assertGreaterEqual(len(report["row_verified"]), 3)


if __name__ == "__main__":
    unittest.main()
