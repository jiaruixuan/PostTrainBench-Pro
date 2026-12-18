"""The agent container follows the site's runtime, like the compute one.

The scheduler and the container runtime are independent choices: a site may have
Slurm with Docker, Slurm with Singularity, or neither.  The agent launch used to
spell `singularity exec` and ignore CONTAINER_RUNTIME, so a Docker site could run
its compute containers and not its agent.
"""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEAM = REPO / "lib/backends/container.sh"
CTL = REPO / "bin/posttrainctl"


def prefix(runtime: str, use_nv: str, network: str) -> list[str]:
    script = f'container_prefix "/img/posttrain.sif" {use_nv} "{network}" -- --bind /runs/x:/run/workspace:rw'
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp",
        "CONTAINER_RUNTIME": runtime,
        "SITE_GPU_STRENGTH": "env",
        "CONTAINER_GPU_DEVICES": "0" if use_nv == "1" else "",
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


class AgentContainerRuntimeTest(unittest.TestCase):
    def test_the_agent_launch_uses_the_seam(self) -> None:
        self.assertNotIn('singularity exec "${agent_network_args', CTL.read_text())
        self.assertIn("container_prefix", CTL.read_text())

    def test_docker_agent_gets_no_gpu(self) -> None:
        argv = prefix("docker", "0", "")
        self.assertNotIn("--gpus", argv)
        self.assertNotIn("--device", argv)

    def test_docker_compute_still_gets_a_gpu(self) -> None:
        argv = prefix("docker", "1", "")
        self.assertIn("--gpus", argv)

    def test_docker_agent_binds_and_networks_as_the_host(self) -> None:
        argv = prefix("docker", "0", "--network host")
        self.assertEqual(argv[:3], ["docker", "run", "--rm"])
        self.assertIn("-v", argv)
        self.assertEqual(argv[argv.index("--network") + 1], "host")

    def test_singularity_agent_keeps_the_old_argv(self) -> None:
        argv = prefix("singularity", "0", "")
        self.assertEqual(argv[:2], ["singularity", "exec"])
        self.assertNotIn("--nv", argv)


if __name__ == "__main__":
    unittest.main()
