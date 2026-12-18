"""The agent container needs a host CUDA toolkit only under Singularity.

A Docker image carries its own CUDA, and this box has no toolkit at all.  The
check that produced "CUDA toolkit not found" for every Docker site belongs to the
Singularity path, exactly as it already did for the compute container.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMMON = (REPO / "lib/common.sh").read_text()


class AgentCudaRequirementTest(unittest.TestCase):
    def test_the_agent_toolkit_bind_is_conditional(self) -> None:
        self.assertIn('if [ "${CONTAINER_RUNTIME:-singularity}" != "docker" ]; then', COMMON)
        self.assertIn("agent_cuda_args=", COMMON)

    def test_the_compute_container_keeps_the_same_rule(self) -> None:
        self.assertIn("local cuda_bind_args=()", COMMON)


if __name__ == "__main__":
    unittest.main()
