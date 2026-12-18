"""A site may keep Singularity outside PATH; the harness has to find it there.

This cluster installs Singularity CE 4.2.1 under
/opt/singularity/4.2.1/bin, which is on no login shell's PATH.
Until the seam prepared that directory, every command that needed the runtime
died with "cannot find singularity" even though it was installed.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEAM = REPO / "lib/backends/container.sh"


def run_seam(bin_dir: str) -> subprocess.CompletedProcess:
    script = (
        'container_prepare_runtime_path || exit $?\n'
        'command -v singularity || exit 3\n'
    )
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp",
        "SINGULARITY_BIN_DIR": bin_dir,
    }
    return subprocess.run(
        ["bash", "-c", f'source "{SEAM}"\n{script}'],
        capture_output=True,
        text=True,
        env=env,
    )


class SingularityBinDirTest(unittest.TestCase):
    def test_the_configured_directory_becomes_findable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "singularity"
            fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake.chmod(0o755)
            result = run_seam(tmp)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), str(fake))

    def test_an_empty_setting_leaves_path_alone(self) -> None:
        result = run_seam("")
        self.assertEqual(result.returncode, 3, result.stderr)

    def test_a_missing_directory_is_refused(self) -> None:
        result = run_seam("/nonexistent/singularity/bin")
        self.assertEqual(result.returncode, 2)
        self.assertIn("is not a directory", result.stderr)

    def test_the_directory_is_not_added_twice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "singularity"
            fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake.chmod(0o755)
            env = {
                "PATH": f"{tmp}:/usr/bin:/bin",
                "HOME": "/tmp",
                "SINGULARITY_BIN_DIR": tmp,
            }
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    f'source "{SEAM}"\ncontainer_prepare_runtime_path\necho "$PATH"',
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count(f"{tmp}:"), 1)


if __name__ == "__main__":
    unittest.main()
