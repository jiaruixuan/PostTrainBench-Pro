"""The physical-GPU lock has to mean "one run per card".

These tests source ``lib/physical_gpu_lock.sh`` -- the file ``bin/posttrainctl``
sources -- instead of copying the functions out of the CLI.  That matters: the
previous version sliced ``acquire_physical_gpu_lock`` out of the source text,
but the helper it calls (``physical_gpu_lock_index``) sits above the slice, so
the lock path came out as ``physical-gpu-hn1-.flock`` and the wait test passed
without ever waiting.  A contract test cannot go green on the wrong file.
"""

import fcntl
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / "lib/physical_gpu_lock.sh"


class PhysicalGpuLockTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / ".locks").mkdir()

    def lock_name(self, device, node="hn1", offset=None):
        index = device + (offset or 0)
        return self.root / f".locks/physical-gpu-{node}-{index}.flock"

    def run_script(self, script, timeout=10):
        environment = dict(os.environ)
        environment.update({"POSTTRAIN_ROOT": str(self.root), "PATH": "/usr/bin:/bin"})
        body = (
            "set -eu\n"
            'die() { printf "%s\\n" "$*" >&2; exit 1; }\n'
            f'source "{LIB}"\n'
            f"{script}\n"
        )
        return subprocess.run(
            ["bash", "-c", body], capture_output=True, text=True,
            env=environment, timeout=timeout,
        )

    def seed(self, device, content="existing lock inode must survive\n", node="hn1", offset=None):
        lock = self.lock_name(device, node=node, offset=offset)
        lock.write_text(content)
        return lock

    def test_acquisition_preserves_existing_lock_file(self):
        lock = self.seed(7)
        before = lock.stat().st_ino
        result = self.run_script("acquire_physical_gpu_lock hn1 7; printf 'acquired\\n'")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(lock.stat().st_ino, before)
        self.assertEqual(lock.read_text(), "existing lock inode must survive\n")
        self.assertEqual(result.stdout, "acquired\n")

    def test_acquisition_waits_for_existing_owner(self):
        lock = self.seed(7)
        with lock.open("a") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            proc = subprocess.Popen(
                [
                    "bash", "-c",
                    "set -eu\n"
                    'die() { printf "%s\\n" "$*" >&2; exit 1; }\n'
                    f'source "{LIB}"\n'
                    "acquire_physical_gpu_lock hn1 7; printf 'acquired\\n'\n",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                env={**os.environ, "POSTTRAIN_ROOT": str(self.root), "PATH": "/usr/bin:/bin"},
            )
            try:
                with self.assertRaises(subprocess.TimeoutExpired):
                    proc.communicate(timeout=0.5)
                fcntl.flock(owner, fcntl.LOCK_UN)
                stdout, stderr = proc.communicate(timeout=10)
                self.assertEqual(proc.returncode, 0, stderr)
                self.assertEqual(stdout, "acquired\n")
                self.assertIn("reserved by another run", stderr)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()

    def test_device_zero_locks_card_zero_directly(self):
        physical = self.seed(0, content="physical card 0\n")
        result = self.run_script(
            "acquire_physical_gpu_lock hn1 0; printf '%s\\n' \"$PHYSICAL_GPU_LOCK_PATH\""
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(result.stdout.strip()), physical)
        self.assertEqual(physical.read_text(), "physical card 0\n")

    def test_a_allocation_without_an_offset_locks_the_index_it_sees(self):
        seen = self.seed(3, content="card 3\n")
        result = self.run_script(
            "acquire_physical_gpu_lock hn1 3; printf '%s\\n' \"$PHYSICAL_GPU_LOCK_PATH\""
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(result.stdout.strip()), seen)
        self.assertEqual(seen.read_text(), "card 3\n")

    def test_release_is_idempotent(self):
        result = self.run_script(
            "acquire_physical_gpu_lock hn1 1; release_physical_gpu_lock; "
            "release_physical_gpu_lock; printf 'released\\n'"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "released\n")

    def test_a_released_lock_can_be_taken_again(self):
        result = self.run_script(
            "acquire_physical_gpu_lock hn1 2; release_physical_gpu_lock; "
            "acquire_physical_gpu_lock hn1 2; printf 'twice\\n'"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "twice\n")

    def test_a_malformed_device_is_refused(self):
        result = self.run_script("acquire_physical_gpu_lock hn1 1,2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exactly one device", result.stderr)


if __name__ == "__main__":
    unittest.main()
