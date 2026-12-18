"""The container seam must reproduce the singularity argv and translate Docker.

The nine launch sites used to spell `singularity exec --nv ... image` inline.
They now expand `container_prefix`, so this test pins the exact argv for
Singularity (which must not move) and the translation Docker needs (binds become
`-v`, runtime-only flags disappear, `--network=none` becomes `--network none`).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEAM = REPO / "lib/backends/container.sh"
CTL = REPO / "bin/posttrainctl"

BINDS = (
    '--writable-tmpfs --containall --no-home '
    '--bind /data/bench:/assets/benchmarks:ro '
    '--bind /runs/x:/run/workspace:rw'
)


def prefix(
    runtime: str,
    extra: str = "--",
    network: str = "--net --network=none",
    **env: str,
) -> subprocess.CompletedProcess:
    script = f'container_prefix "/img/posttrain.sif" 1 "{network}" {extra} {BINDS}'
    environment = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "CONTAINER_RUNTIME": runtime,
                   "CONTAINER_GPU_DEVICES": "2"}
    environment.update(env)
    return subprocess.run(
        ["bash", "-c", f'source "{SEAM}"\n{script}\n'],
        capture_output=True,
        text=True,
        env=environment,
    )


class ContainerSeamTest(unittest.TestCase):
    def fake_driver_cache(self, root: Path) -> str:
        library = root / "libcuda.so.1"
        library.touch()
        loader = root / "ldconfig"
        loader.write_text(f"#!/bin/sh\nprintf '%s\\n' 'libcuda.so.1 (libc6) => {library}'\n")
        loader.chmod(0o755)
        return str(loader)

    def test_singularity_argv_is_unchanged(self) -> None:
        result = prefix("singularity")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.split(),
            [
                "singularity",
                "exec",
                "--nv",
                "--net",
                "--network=none",
                "--writable-tmpfs",
                "--containall",
                "--no-home",
                "--bind",
                "/data/bench:/assets/benchmarks:ro",
                "--bind",
                "/runs/x:/run/workspace:rw",
                "/img/posttrain.sif",
            ],
        )

    def test_apptainer_uses_the_same_argv(self) -> None:
        result = prefix("apptainer")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split()[0], "apptainer")
        self.assertEqual(result.stdout.split()[1:], prefix("singularity").stdout.split()[1:])

    def test_docker_translates_mounts_and_drops_runtime_flags(self) -> None:
        result = prefix("docker", network="--network none")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.split(),
            [
                "docker",
                "run",
                "--rm",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "--shm-size",
                "8192m",
                "--gpus",
                "device=2",
                "-e",
                "CUDA_VISIBLE_DEVICES=0",
                "-e",
                "POSTTRAIN_PHYSICAL_GPU_DEVICES=2",
                "--network",
                "none",
                "-v",
                "/data/bench:/assets/benchmarks:ro",
                "-v",
                "/runs/x:/run/workspace:rw",
                "/img/posttrain.sif",
            ],
        )

    def test_unknown_runtime_is_refused(self) -> None:
        result = prefix("podman")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown container runtime", result.stderr)

    def test_unexpected_argument_is_refused(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "-c",
                f'source "{SEAM}"\ncontainer_prefix /img 0 "" -- --frobnicate\n',
            ],
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("unexpected argument", result.stderr)

    def test_launch_sites_use_the_seam(self) -> None:
        text = CTL.read_text(encoding="utf-8")
        # The only remaining inline call is the probe inside a quoted string.
        # The last inline launch site (the agent container) now goes through
        # container_prefix too, so nothing may spell the runtime by hand.
        self.assertEqual(text.count("singularity exec"), 0)
        # The agent container is the one runtime argv the CLI still builds; both
        # GPU launch paths ask the launcher instead.
        self.assertEqual(text.count("container_prefix"), 1)
        launcher = (REPO / "lib/gpu_step_launch.sh").read_text(encoding="utf-8")
        self.assertEqual(launcher.count('container_prefix "$IMAGE_PATH"'), 1)

    def test_docker_runs_as_the_invoking_user(self) -> None:
        """Singularity runs as the caller; Docker as root would own the output."""
        result = prefix("docker", network="--network none", SITE_GPU_STRENGTH="env")
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = result.stdout.split()
        self.assertEqual(argv[argv.index("--user") + 1], f"{os.getuid()}:{os.getgid()}")

    def test_docker_user_can_be_overridden_for_a_site_that_needs_root(self) -> None:
        result = prefix(
            "docker",
            network="--network none",
            SITE_GPU_STRENGTH="env",
            CONTAINER_DOCKER_USER="0:0",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = result.stdout.split()
        self.assertEqual(argv[argv.index("--user") + 1], "0:0")

    def test_docker_refuses_singularity_shaped_network_flags(self) -> None:
        result = prefix("docker", network="--net --network=none")
        self.assertEqual(result.returncode, 2)
        self.assertIn("not docker-shaped", result.stderr)

    def test_docker_device_binding_passes_the_granted_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("nvidiactl", "nvidia-uvm", "nvidia0"):
                (root / name).touch()
            result = prefix(
                "docker",
                network="--network none",
                SITE_GPU_STRENGTH="device",
                CONTAINER_GPU_DEVICES="0",
                CONTAINER_DEV_ROOT=str(root),
                CONTAINER_LDCONFIG_BIN=self.fake_driver_cache(root),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            argv = result.stdout.split()
            self.assertIn("--device", argv)
            self.assertIn(f"{root}/nvidia0", argv)
            self.assertNotIn("--gpus", argv)

    def test_docker_device_binding_refuses_a_gpu_it_was_not_given(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nvidiactl").touch()
            result = prefix(
                "docker",
                network="--network none",
                SITE_GPU_STRENGTH="device",
                CONTAINER_GPU_DEVICES="5",
                CONTAINER_DEV_ROOT=str(root),
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("nvidia5 does not exist", result.stderr)

    def test_docker_empty_binding_is_refused(self) -> None:
        result = prefix(
            "docker",
            network="--network none",
            SITE_GPU_STRENGTH="env",
            CONTAINER_GPU_DEVICES="",
        )
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("all", result.stdout.split())
        self.assertIn("explicit numeric GPU devices", result.stderr)

    def test_docker_multiple_devices_keep_one_csv_field(self) -> None:
        result = prefix("docker", network="--network none", CONTAINER_GPU_DEVICES="2,5")
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = result.stdout.splitlines()
        self.assertEqual(argv[argv.index("--gpus") + 1], '"device=2,5"')
        self.assertIn("CUDA_VISIBLE_DEVICES=0,1", argv)
        self.assertIn("POSTTRAIN_PHYSICAL_GPU_DEVICES=2,5", argv)
        self.assertNotIn("all", argv)

    def test_docker_rejects_overlay(self) -> None:
        result = prefix("docker", extra="-- --overlay /tmp/persistent.img", network="--network none")
        self.assertEqual(result.returncode, 2)
        self.assertIn("does not support", result.stderr)

    def test_docker_shm_is_explicit_and_configurable(self) -> None:
        result = prefix("docker", network="--network none", CONTAINER_SHM_SIZE_MB="4096")
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = result.stdout.splitlines()
        self.assertEqual(argv[argv.index("--shm-size") + 1], "4096m")

    def test_docker_without_isolation_uses_host_networking(self) -> None:
        """The bridge is not guaranteed to exist; singularity shares the host."""
        result = prefix("docker", network="", SITE_GPU_STRENGTH="env")
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = result.stdout.split()
        self.assertIn("--network", argv)
        self.assertEqual(argv[argv.index("--network") + 1], "host")
        self.assertNotIn("bridge", argv)

    def test_docker_device_binding_tells_the_container_which_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("nvidiactl", "nvidia0", "nvidia1"):
                (root / name).touch()
            result = prefix(
                "docker",
                network="--network none",
                SITE_GPU_STRENGTH="device",
                CONTAINER_GPU_DEVICES="0,1",
                CONTAINER_DEV_ROOT=str(root),
                CONTAINER_LDCONFIG_BIN=self.fake_driver_cache(root),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            argv = result.stdout.split()
            self.assertIn("-e", argv)
            self.assertIn("CUDA_VISIBLE_DEVICES=0,1", argv)


if __name__ == "__main__":
    unittest.main()
