"""Only a run's own Slurm steps are cancelled.

`cancel` asks Slurm which steps belong to the allocation the run holds, then
cancels the ones whose name carries this run's id.  A self-allocating site has no
single allocation to ask about, so the scheduler conversation is pinned here
instead of through a site profile.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lib"))

import cancel_run  # noqa: E402 - path bootstrap above


class CancelStepsTest(unittest.TestCase):
    def run_with_fakes(self, steps: str, squeue_exit: int = 0):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        fake_bin = root / "bin"
        fake_bin.mkdir()
        log = root / "scancel.log"
        (root / "steps.txt").write_text(steps, encoding="utf-8")
        squeue = fake_bin / "squeue"
        squeue.write_text(
            f"#!/bin/sh\n[ {squeue_exit} -eq 0 ] || exit {squeue_exit}\n"
            f'cat "{root}/steps.txt"\n',
            encoding="utf-8",
        )
        scancel = fake_bin / "scancel"
        scancel.write_text(
            f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{log}"\n', encoding="utf-8"
        )
        for path in (squeue, scancel):
            path.chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": f"{fake_bin}:/usr/bin:/bin"}):
            cancelled = cancel_run.cancel_steps("123", "run_1")
        return cancelled, log

    def test_only_the_runs_own_steps_are_cancelled(self) -> None:
        cancelled, log = self.run_with_fakes(
            "123.7|pt_run_1_9876\n"
            "123.8|pt_another_run_1234\n"
            "123.9|unrelated\n"
            "not-a-step\n"
        )
        self.assertEqual(cancelled, ["123.7"])
        self.assertEqual(log.read_text(encoding="utf-8").split(), ["123.7"])

    def test_no_allocation_means_no_steps(self) -> None:
        self.assertEqual(cancel_run.cancel_steps("", "run_1"), [])

    def test_a_job_id_that_is_not_a_number_is_refused(self) -> None:
        with self.assertRaises(cancel_run.CancellationError):
            cancel_run.cancel_steps("12; rm -rf /", "run_1")

    def test_an_unreadable_scheduler_is_an_error_not_an_empty_answer(self) -> None:
        with self.assertRaises(cancel_run.CancellationError):
            self.run_with_fakes("", squeue_exit=1)


if __name__ == "__main__":
    unittest.main()
