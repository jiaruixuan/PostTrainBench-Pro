"""The layer-C acceptance script must stay runnable, not merely present.

It drives the real CLI through the real seams, so a wrong command or a wrong
path only shows up when it runs.  Two such mistakes surfaced the first time it
ran end to end on the A100 box: the run area was created before `init-run`,
which refuses a run directory that already exists, and `gpu-debug` was given
`--script workspace/eval.sh` even though the CLI resolves `--script` inside the
run workspace.  Both are pinned here so the script keeps matching the contract
it drives.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools/a100_bounded_flow.sh"


class BoundedFlowScriptTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = SCRIPT.read_text()

    def test_run_area_is_created_only_after_init_run(self) -> None:
        # posttrainctl init-run dies on an existing directory, so creating the
        # run area first would make the script fail on its very first command.
        init = self.text.index('init-run "$RUN"')
        mkdir = self.text.index('mkdir -p "$RUN_ROOT/$RUN/data"')
        self.assertLess(init, mkdir)

    def test_gpu_debug_script_is_named_relative_to_the_workspace(self) -> None:
        calls = re.findall(r'gpu-debug "\$RUN"[^\n]*--script (\S+)', self.text)
        self.assertTrue(calls, "the eval step no longer calls gpu-debug")
        for value in calls:
            self.assertFalse(value.startswith("/"), value)
            self.assertFalse(value.startswith("workspace/"), value)

    def test_the_script_reports_a_single_verdict(self) -> None:
        self.assertIn("LAYER-C-OK", self.text)


if __name__ == "__main__":
    unittest.main()
