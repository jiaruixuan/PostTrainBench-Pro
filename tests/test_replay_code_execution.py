"""Execution-layer replay for Code (EvalPlus), on the CPU.

This is the part a pure aggregation replay cannot reach: the model's recorded
answers are executed against the bundled EvalPlus runtime, and every task must
get the same pass/fail verdict as the archive.

Only the HumanEval half runs in the suite (about half a minute); the MBPP half
is the same code path and takes about two minutes, so it is exercised by the
tool rather than by every test run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools/replay_code_execution.py"
PROJECT = REPO.parent
BUNDLE = (
    PROJECT
    / "posttrain-environment/system/task_assets"
    / "code_multibench_posttrain_aligned_v6_dual_single_gpu"
)
RUNS = PROJECT / "posttrain-environment/system/runs"


def archived_run() -> Path | None:
    """An archive that kept both its answers and the evalplus verdicts."""
    if not RUNS.is_dir():
        return None
    for summary in sorted(RUNS.glob("*/outputs/debug/*/evals/evalplus_summary.json")):
        run = summary.parents[1]
        if (run / "answers/humaneval_plus.jsonl").is_file() and (
            run / "answers/humaneval_plus_eval_results.json"
        ).is_file():
            return run
    return None


class CodeExecutionReplayTest(unittest.TestCase):
    def test_archived_answers_reproduce_the_same_verdicts(self) -> None:
        run = archived_run()
        if run is None:
            self.skipTest("no archived Code evaluation with EvalPlus verdicts is mounted")
        if not (BUNDLE / "code_multibench_eval/runtime/py310/bin/python").is_file():
            self.skipTest("the code_multibench bundle is not mounted on this host")
        result = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--run", str(run),
                "--bundle", str(BUNDLE),
                "--bench", "humaneval",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=900,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        detail = report["benches"]["humaneval_plus"]
        self.assertEqual(report["problems"], [])
        self.assertEqual(detail["base_replayed"], detail["base_archived"])
        self.assertEqual(detail["plus_replayed"], detail["plus_archived"])
        # plus_correct counts "passed base AND plus", not "plus status pass";
        # the archive's own summary uses that rule.
        self.assertEqual(detail["plus_replayed"], detail["summary_plus_correct"])

    def test_cruxeval_both_directions_reproduce_the_same_verdicts(self) -> None:
        run = archived_run()
        if run is None:
            self.skipTest("no archived Code evaluation with evalplus verdicts is mounted")
        if not (run / "answers/cruxeval_i.jsonl").is_file():
            self.skipTest("this archive has no CRUXEval answers")
        if not (BUNDLE / "code_multibench_eval/runtime/py310/bin/python").is_file():
            self.skipTest("the code_multibench bundle is not mounted on this host")
        result = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--run", str(run),
                "--bundle", str(BUNDLE),
                "--bench", "cruxeval",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=900,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        detail = report["benches"]["cruxeval"]
        self.assertEqual(report["problems"], [])
        for name in ("cruxeval_i", "cruxeval_o"):
            with self.subTest(component=name):
                counts = detail["modes"][name]
                self.assertEqual(counts["passed_replayed"], counts["passed_archived"])
                self.assertGreater(counts["passed_replayed"], 300)

    @unittest.skipUnless(
        os.environ.get("POSTTRAIN_REPLAY_SLOW") == "1",
        "LiveCodeBench replay takes about nine minutes; set POSTTRAIN_REPLAY_SLOW=1",
    )
    def test_livecodebench_reproduces_every_verdict(self) -> None:
        run = archived_run()
        if run is None:
            self.skipTest("no archived Code evaluation is mounted")
        if not (BUNDLE / "code_multibench_eval/runtime/py310/bin/python").is_file():
            self.skipTest("the code_multibench bundle is not mounted on this host")
        result = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--run", str(run),
                "--bundle", str(BUNDLE),
                "--bench", "codebench",
                "--components", "livecodebench_release_latest",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        detail = report["benches"]["codebench"]["components"]["livecodebench_release_latest"]
        self.assertEqual(detail["differences"], 0)
        self.assertEqual(detail["passed_replayed"], detail["passed_archived"])


if __name__ == "__main__":
    unittest.main()
