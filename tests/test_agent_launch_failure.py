"""A failed argv translation must stop the launch, not shorten it.

`mapfile -t argv < <(fn)` reports mapfile's status, so a translation that died
halfway used to hand a partial argv to the runtime: on Docker the image name was
consumed as the value of `--network` and the command's own `bash` became the
image.  The agent path now checks the producer's status before executing it.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CTL = (REPO / "bin/posttrainctl").read_text()


class AgentLaunchFailureTest(unittest.TestCase):
    def test_the_agent_argv_is_captured_with_its_status(self) -> None:
        self.assertIn('if ! agent_argv_text="$(container_prefix', CTL)
        self.assertIn('mapfile -t agent_argv <<<"$agent_argv_text"', CTL)

    def test_no_launch_site_swallows_the_status(self) -> None:
        self.assertNotIn('mapfile -t agent_argv < <(container_prefix', CTL)


if __name__ == "__main__":
    unittest.main()
