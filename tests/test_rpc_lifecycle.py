import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
LIFECYCLE = HARNESS / "lib" / "rpc_lifecycle.py"


class RpcLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(LIFECYCLE.is_file(), "RPC lifecycle helper is missing")
        self.temp = tempfile.TemporaryDirectory()
        self.rpc_root = Path(self.temp.name) / "rpc"
        for name in ("requests", "processing"):
            (self.rpc_root / name).mkdir(parents=True)
        self.broker = subprocess.Popen(["sleep", "30"])

    def tearDown(self):
        if self.broker.poll() is None:
            self.broker.terminate()
            self.broker.wait(timeout=5)
        self.temp.cleanup()

    def start_waiter(self, idle_seconds="0.25", max_wait_seconds="60"):
        return subprocess.Popen(
            [
                sys.executable,
                str(LIFECYCLE),
                "wait-quiescent",
                "--rpc-root",
                str(self.rpc_root),
                "--broker-pid",
                str(self.broker.pid),
                "--idle-seconds",
                idle_seconds,
                "--poll-seconds",
                "0.02",
                "--max-wait-seconds",
                max_wait_seconds,
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def test_request_arriving_during_idle_grace_resets_quiescence(self):
        waiter = self.start_waiter()
        time.sleep(0.12)
        request = self.rpc_root / "requests" / "late.json"
        request.write_text("{}\n", encoding="utf-8")
        time.sleep(0.20)
        self.assertIsNone(waiter.poll())
        request.unlink()

        stdout, stderr = waiter.communicate(timeout=3)
        self.assertEqual(waiter.returncode, 0, stderr)
        self.assertIn("RPC tree is quiescent", stdout)

    def test_processing_file_outlives_unrelated_quota_marker(self):
        processing = self.rpc_root / "processing" / "train.json"
        processing.write_text("{}\n", encoding="utf-8")
        quota_marker = Path(self.temp.name) / "gpu_quota_active"
        quota_marker.write_text("active\n", encoding="utf-8")
        waiter = self.start_waiter(idle_seconds="0.15")

        quota_marker.unlink()
        time.sleep(0.20)
        self.assertIsNone(waiter.poll())
        processing.unlink()

        _, stderr = waiter.communicate(timeout=3)
        self.assertEqual(waiter.returncode, 0, stderr)

    def test_deadline_stops_waiting_and_reports_pending_requests(self):
        """Ensure RPC drain wait is strictly bounded so a stalled caller cannot hold a lease indefinitely."""

        pending = self.rpc_root / "processing" / "stuck-eval.json"
        pending.write_text("{}\n", encoding="utf-8")
        waiter = self.start_waiter(idle_seconds="30", max_wait_seconds="0.3")

        _, stderr = waiter.communicate(timeout=5)
        self.assertEqual(waiter.returncode, 2, stderr)
        self.assertIn("not quiescent after 0.3s", stderr)
        self.assertIn("processing/stuck-eval.json", stderr)

    def test_broker_death_fails_instead_of_reporting_quiescence(self):
        waiter = self.start_waiter(idle_seconds="0.5")
        time.sleep(0.10)
        self.broker.terminate()
        self.broker.wait(timeout=3)

        _, stderr = waiter.communicate(timeout=3)
        self.assertNotEqual(waiter.returncode, 0)
        self.assertIn("broker exited before RPC tree became quiescent", stderr)

    def test_unreaped_broker_death_fails_instead_of_reporting_quiescence(self):
        waiter = self.start_waiter(idle_seconds="0.5")
        time.sleep(0.10)
        self.broker.terminate()

        _, stderr = waiter.communicate(timeout=3)
        self.broker.wait(timeout=3)
        self.assertNotEqual(waiter.returncode, 0)
        self.assertIn("broker exited before RPC tree became quiescent", stderr)


if __name__ == "__main__":
    unittest.main()
