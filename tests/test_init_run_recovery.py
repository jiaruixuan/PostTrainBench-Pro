"""An interrupted `init-run` must not poison the run id.

The initialiser creates the directory skeleton first and validates the site
afterwards, so a rejected site used to leave a run that could not be used and
could not be re-initialised.  A directory without `run_config.json` is that
debris; the next attempt removes it and starts clean.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CTL = (REPO / "bin/posttrainctl").read_text()


class InitRunRecoveryTest(unittest.TestCase):
    def test_an_unfinished_run_directory_is_reclaimed(self) -> None:
        self.assertIn('if [ -e "$dir" ] && [ ! -f "$dir/provenance/run_config.json" ]', CTL)
        self.assertIn('rm -rf "$dir"', CTL)

    def test_a_finished_run_is_still_refused(self) -> None:
        self.assertIn('[ ! -e "$dir" ] || die "run already exists: ${run_id}"', CTL)

    def test_a_failed_attempt_removes_what_it_created(self) -> None:
        self.assertIn("local init_complete=\"\"", CTL)
        self.assertIn("trap '[ -n \"$init_complete\" ] || rm -rf \"$dir\"' EXIT", CTL)
        self.assertIn("init_complete=1", CTL)
        self.assertIn("trap - EXIT", CTL)

    def test_the_reclaim_happens_before_the_refusal(self) -> None:
        reclaim = CTL.index('run_config.json" ]')
        refuse = CTL.index('die "run already exists')
        self.assertLess(reclaim, refuse)


if __name__ == "__main__":
    unittest.main()
