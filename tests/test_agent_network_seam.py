"""The login side reaches out; the compute side does not.  Both say so once.

Before this seam existed, the compute half was a site-driven argument while the
agent half was implicit: a launch command simply did not pass `--net`, so "the
agent has network" was a property of that command rather than a decision anyone
wrote down.  The agent network is now a mode, and the decision lives in one
function.
"""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEAM = REPO / "lib/backends/container.sh"


def agent_args(runtime: str, mode: str) -> list[str]:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp",
        "CONTAINER_RUNTIME": runtime,
        "AGENT_NETWORK_MODE": mode,
    }
    result = subprocess.run(
        ["bash", "-c", f'source "{SEAM}"\ncontainer_agent_network_args\n'],
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return result.stdout.split()


class AgentNetworkSeamTest(unittest.TestCase):
    def test_singularity_host_mode_passes_no_flag(self) -> None:
        # No --net is the host namespace; saying nothing is the whole contract.
        self.assertEqual(agent_args("singularity", "host"), [])

    def test_docker_host_mode_is_explicit(self) -> None:
        self.assertEqual(agent_args("docker", "host"), ["--network", "host"])

    def test_isolated_mode_cuts_the_agent_off(self) -> None:
        self.assertEqual(
            agent_args("singularity", "isolated"), ["--net", "--network=none"]
        )
        self.assertEqual(agent_args("docker", "isolated"), ["--network", "none"])

    def test_an_unknown_mode_is_refused(self) -> None:
        with self.assertRaises(AssertionError):
            agent_args("singularity", "sometimes")

    def test_the_agent_launch_asks_the_seam(self) -> None:
        ctl = (REPO / "bin/posttrainctl").read_text()
        self.assertIn("container_agent_network_args", ctl)


if __name__ == "__main__":
    unittest.main()
