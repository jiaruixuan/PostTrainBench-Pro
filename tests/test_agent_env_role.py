"""The container environment keeps the variable the old harness exported.

`POSTTRAIN_AGENT_ROLE` used to select one of several agent-network roles
(d1/d2/d3/j/e), each with its own HOME and cache roots.  The new harness has a
single agent environment, but tooling inside the container still reads the
variable, so dropping it would be an invisible break for anything outside this
repository.  Both container environment prefixes set it.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMMON = (REPO / "lib/common.sh").read_text()


class AgentEnvRoleTest(unittest.TestCase):
    def test_both_container_prefixes_export_the_role(self) -> None:
        self.assertEqual(
            COMMON.count('export POSTTRAIN_AGENT_ROLE="agent"'),
            2,
            "the agent and evaluation prefixes both run inside the container",
        )

    def test_the_role_is_a_plain_token(self) -> None:
        values = re.findall(r'export POSTTRAIN_AGENT_ROLE="([^"]*)"', COMMON)
        self.assertTrue(values)
        for value in values:
            self.assertRegex(value, r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


if __name__ == "__main__":
    unittest.main()
