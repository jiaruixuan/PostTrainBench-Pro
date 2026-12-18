"""An agent container never inherits a GPU, and a device step still gets one.

Docker attaches devices from the argv, so "does this container need a GPU?" has
to be answered by the caller.  The agent says no explicitly; the isolated
training path says yes by carrying the device nodes it owns.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEAM = REPO / "lib/backends/container.sh"
CTL = (REPO / "bin/posttrainctl").read_text()


def prefix(use_nv: str, devices: str, dev_root: str = "/dev") -> list[str]:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp",
        "CONTAINER_RUNTIME": "docker",
        "SITE_GPU_STRENGTH": "device",
        "CONTAINER_GPU_DEVICES": devices,
        "CONTAINER_DEV_ROOT": dev_root,
        "CONTAINER_LDCONFIG_BIN": str(Path(dev_root) / "ldconfig"),
    }
    script = f'container_prefix "/img" {use_nv} "--network none" -- --bind /a:/b'
    result = subprocess.run(
        ["bash", "-c", f'source "{SEAM}"\n{script}\n'],
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return result.stdout.split()


class AgentNoGpuLeakTest(unittest.TestCase):
    def test_the_agent_clears_the_device_list(self) -> None:
        self.assertIn('CONTAINER_GPU_DEVICES=""', CTL)

    def test_a_device_step_still_asks_for_its_gpu(self) -> None:
        # Even with use_nv=0, a caller that names its devices gets them.
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("nvidiactl", "nvidia6"):
                Path(tmp, name).touch()
            library = Path(tmp, "libcuda.so.1")
            library.touch()
            loader = Path(tmp, "ldconfig")
            loader.write_text(f'#!/bin/sh\nprintf "libcuda.so.1 => {library}\\n"\n')
            loader.chmod(0o755)
            argv = prefix("0", "6", dev_root=tmp)
        self.assertTrue(
            any(token.startswith("--device") for token in argv)
            or any("/dev/nvidia6" in token for token in argv),
            argv,
        )

    def test_no_devices_means_no_gpu(self) -> None:
        argv = prefix("0", "")
        self.assertNotIn("--gpus", argv)
        self.assertNotIn("--device", argv)


if __name__ == "__main__":
    unittest.main()
