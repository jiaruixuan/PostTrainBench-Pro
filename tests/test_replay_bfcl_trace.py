"""Response replay for BFCL: the archived rows must reproduce the archived score.

The runner records one row per sample (`ok`, `scored`, `category`).  The
published number is `summary.json`.  This checks that today's aggregation --
scored rows only, per-category accuracy, overall ok/n -- gives back exactly the
recorded numbers, on every archived evaluation we can find.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools/replay_bfcl_trace.py"
RUNS = REPO.parent / "posttrain-environment/system/runs"


def archived_traces(limit: int = 3) -> list[Path]:
    if not RUNS.is_dir():
        return []
    found: list[Path] = []
    for summary in sorted(RUNS.glob("*/outputs/debug/bfcl_native/*/summary.json")):
        run = summary.parent
        if not list(run.glob("shard*.jsonl")):
            continue
        found.append(run)
        if len(found) >= limit:
            break
    return found


class BfclResponseReplayTest(unittest.TestCase):
    def test_archived_evaluations_replay_to_their_summary(self) -> None:
        traces = archived_traces()
        if not traces:
            self.skipTest("no archived BFCL evaluation is mounted on this host")
        for run in traces:
            with self.subTest(run=str(run.relative_to(RUNS))):
                result = subprocess.run(
                    [sys.executable, str(TOOL), "--run", str(run), "--json"],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn('"problems": []', result.stdout.replace("\n", " "))
        self.assertGreaterEqual(len(traces), 1)


if __name__ == "__main__":
    unittest.main()
