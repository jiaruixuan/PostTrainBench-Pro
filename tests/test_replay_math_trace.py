"""Response-replay parity for the Math evaluator.

A-layer parity has two halves.  The request half is pinned by
``test_parity_baseline``; this is the response half: take the model output an
archived operator run actually recorded, push it through today's extraction and
answer normalisation, and require every recorded ``pred``/``correct`` -- and
the resulting primary score -- to come back unchanged.

The trace is the one the legacy Base reference was derived from, so the
expected score is read from that record instead of being written here twice.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TRACE = (
    REPO
    / "task_profiles/math_qwen3_4b_5bench_v2/references/operator_baselines"
    / "math_base_v1_trace"
)
SUMMARY = TRACE / "base_target_v1.incomplete_pass1.summary.json"
RECORD = TRACE.parent / "qwen3_4b_base_posttrain_math.json"
TOOL = REPO / "tools/replay_math_trace.py"


class MathResponseReplayTest(unittest.TestCase):
    def test_archived_trace_replays_to_the_recorded_score(self) -> None:
        if not TRACE.is_dir() or not SUMMARY.is_file():
            self.skipTest("archived Math trace is not present")
        expected = json.loads(RECORD.read_text(encoding="utf-8"))["scores"][
            "primary_score"
        ]
        result = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--trace",
                str(TRACE),
                "--summary",
                str(SUMMARY),
                "--expect-primary",
                repr(float(expected)),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        self.assertIn("mismatch : 0", output)
        self.assertIn(f"expected : {float(expected):.12f}", output)

    def test_every_row_is_compared(self) -> None:
        if not TRACE.is_dir():
            self.skipTest("archived Math trace is not present")
        result = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--trace",
                str(TRACE),
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["mismatches"], 0)
        self.assertEqual(report["rows"], sum(report["benches"].values()))
        self.assertEqual(
            set(report["benches"]),
            {"amc23", "aime24", "aime25", "math500", "gsm8k"},
        )
        self.assertGreater(report["rows"], 5000)


if __name__ == "__main__":
    unittest.main()
