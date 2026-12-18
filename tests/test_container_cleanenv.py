"""The container sees the run, not the cluster it happens to run on.

Agent and evaluation containers are launched with `--cleanenv`, so the only
environment they inherit is what the prefixes export.  That is what keeps a
partition name, an allocation job or a physical GPU index out of the agent's context:
two agents on two clusters must see the same environment, or a skill that reads
it will behave differently per site.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMMON = (REPO / "lib/common.sh").read_text()

SITE_FACTS = ("allocation_", "SITE_", "SLURM_", "POSTTRAIN_SITE")


def prefix_bodies() -> list[str]:
    bodies = []
    for match in re.finditer(r"^container_\w*env_prefix\(\) \{\n(.*?)^\}", COMMON, re.S | re.M):
        bodies.append(match.group(1))
    return bodies


class ContainerCleanEnvTest(unittest.TestCase):
    def test_containers_are_launched_clean(self) -> None:
        self.assertGreaterEqual(COMMON.count("--cleanenv"), 2)

    def test_no_site_fact_is_exported_into_a_container(self) -> None:
        bodies = prefix_bodies()
        self.assertTrue(bodies, "no container environment prefix found")
        for body in bodies:
            for name in SITE_FACTS:
                self.assertNotIn(name, body, f"{name} leaked into a container")

    def test_the_run_identity_is_still_exported(self) -> None:
        bodies = prefix_bodies()
        self.assertTrue(any("export RUN_ID=" in body for body in bodies))


if __name__ == "__main__":
    unittest.main()
