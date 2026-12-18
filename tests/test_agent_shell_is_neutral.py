"""`agent-shell` is a login container, not a Codex install.

It used to be implemented as `cmd_agent_shell_impl codex ...`, so a bare shell
demanded a Codex binary and a provider config -- which a box that only wants to
inspect the run does not have.  The runtime is now chosen by the caller:
`codex-run` asks for Codex, `agent-shell` asks for nothing.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CTL = (REPO / "bin/posttrainctl").read_text()
COMMON = (REPO / "lib/common.sh").read_text()


class AgentShellIsNeutralTest(unittest.TestCase):
    def test_agent_shell_requests_no_runtime(self) -> None:
        self.assertIn('cmd_agent_shell_impl none "" "$@"', CTL)

    def test_both_switches_accept_no_runtime(self) -> None:
        self.assertEqual(COMMON.count('    none|"") ;;'), 2)


if __name__ == "__main__":
    unittest.main()
