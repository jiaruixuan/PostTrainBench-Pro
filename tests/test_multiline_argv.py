"""One token per line means one token per line.

`read -r -a` reads a single line, so parsing a multi-line argv with it kept the
first token and dropped the rest.  In the container seam that turned
`--network\nhost` into a bare `--network`, which Docker answered with
"invalid reference format"; on the compute side the same mistake would drop
`--network=none` from an isolation launch.
"""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEAM = REPO / "lib/backends/container.sh"
CTL = (REPO / "bin/posttrainctl").read_text()


def argv(network_text: str) -> list[str]:
    script = (
        f'container_prefix "/img" 0 "{network_text}" -- --bind /a:/b'
    )
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp",
        "CONTAINER_RUNTIME": "docker",
        "SITE_GPU_STRENGTH": "env",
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


class MultilineArgvTest(unittest.TestCase):
    def test_a_two_token_network_survives(self) -> None:
        self.assertEqual(argv("--network\nhost"), ["docker", "run", "--rm", "--user",
                          f"{__import__('os').getuid()}:{__import__('os').getgid()}",
                          "--shm-size", "8192m", "--network", "host", "-v", "/a:/b", "/img"])

    def test_the_seam_splits_every_line(self) -> None:
        seam = (REPO / "lib/backends/container.sh").read_text()
        # Both shapes arrive: one flag per line, or several on a line.
        self.assertIn('while IFS= read -r line; do', seam)
        self.assertIn('read -r -a parts <<<"$line"', seam)
        self.assertNotIn('read -r -a network <<<"$network_text"', seam)

    def test_the_call_sites_use_mapfile(self) -> None:
        self.assertIn('mapfile -t network_args <<<"$network_args_text"', CTL)
        self.assertIn('mapfile -t agent_network_args <<<"$agent_network_text"', CTL)


if __name__ == "__main__":
    unittest.main()
