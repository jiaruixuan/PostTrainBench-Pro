"""The network rule is one rule: compute containers are cut off, nothing else.

Historically the login-side agent ran with a working network while the compute
step could not reach anything.  The harness must keep that asymmetry explicit:
an isolated site must produce `--network none`, a shared site must say `host`,
and neither may fall back to Docker's bridge, which is a different network and
on at least one bare-metal box does not exist at all.
"""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEAM = REPO / "lib/backends/container.sh"


def prefix(network: str) -> list[str]:
    script = (
        'container_prefix "/img/posttrain.sif" 1 "%s" -- '
        "--bind /runs/x:/run/workspace:rw"
    ) % network
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp",
        "CONTAINER_RUNTIME": "docker",
        "SITE_GPU_STRENGTH": "env",
        "CONTAINER_GPU_DEVICES": "0",
    }
    result = subprocess.run(
        ["bash", "-c", f'source "{SEAM}"\n{script}\n'],
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return result.stdout.split()


class NetworkPolicyTest(unittest.TestCase):
    def test_an_isolated_site_cuts_the_container_off(self) -> None:
        argv = prefix("--network none")
        self.assertIn("--network", argv)
        self.assertEqual(argv[argv.index("--network") + 1], "none")

    def test_a_shared_site_says_host_and_never_bridge(self) -> None:
        argv = prefix("")
        self.assertEqual(argv[argv.index("--network") + 1], "host")
        self.assertNotIn("bridge", argv)

    def test_the_isolation_has_no_default(self) -> None:
        config = (REPO / "config.sh").read_text()
        self.assertIn(
            'CONTAINER_NETWORK_ISOLATION="${CONTAINER_NETWORK_ISOLATION:-}"', config
        )


if __name__ == "__main__":
    unittest.main()
