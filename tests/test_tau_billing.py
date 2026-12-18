"""Exercise the real quota ledger with a CPU-only Tau worker."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "linux", "quota uses Linux process identity")
class TauBillingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.config(60)

    def config(self, seconds):
        (self.run_dir / "task_config.json").write_text(json.dumps({
            "resource_policy": {"max_gpu_hours": seconds / 3600, "max_gpus": 1}
        }))

    def launch(self, body, final=False, trap_term=True):
        driver = self.run_dir / "driver.sh"
        term_trap = "trap 'exit 143' TERM\n" if trap_term else ""
        driver.write_text('''set -eu
''' + term_trap + '''allocate() {
  mkdir "$TAU_QUOTA_GATE"
  touch "$TAU_QUOTA_GATE/allocated"
  until test -f "$TAU_QUOTA_GATE/authorized"; do sleep .02; done
  date +%s.%N > authorized
}
''' + body)
        proc = subprocess.Popen([sys.executable, "-c", """
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tau_eval_runner import _run_driver
sys.exit(_run_driver(Path.cwd(), "driver.sh", dict(os.environ), sys.argv[2] == "True"))
""", str(ROOT / "lib"), str(final)], cwd=self.run_dir)
        def cleanup():
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=25)
        self.addCleanup(cleanup)
        return proc

    def ledger(self):
        base = self.run_dir / "provenance"
        self.assertFalse(list((base / "gpu_quota_active").glob("*.json")))
        return [json.loads(p.read_text()) for p in (base / "gpu_quota_finalized").glob("*.json")]

    def test_wait_longer_than_budget_is_free(self):
        self.config(1)
        proc = self.launch("sleep 1.3; date +%s.%N > granted; allocate; sleep .15")
        self.assertEqual(proc.wait(timeout=10), 0)
        record, = self.ledger()
        self.assertGreaterEqual(record["start_epoch"], float((self.run_dir / "granted").read_text()))
        self.assertLessEqual(record["exec_start_epoch"], float((self.run_dir / "authorized").read_text()))
        self.assertAlmostEqual(record["gpu_seconds"], record["end_epoch"] - record["exec_start_epoch"])
        self.assertGreaterEqual(record["gpu_seconds"], .15)
        self.assertLess(record["gpu_seconds"], 1)

    def test_setup_failure(self):
        self.assertEqual(self.launch("exit 17").wait(timeout=10), 17)
        self.assertEqual(self.ledger(), [])

    def test_worker_failure(self):
        self.assertEqual(self.launch("allocate; sleep .1; exit 18").wait(timeout=10), 18)
        record, = self.ledger()
        self.assertEqual(record["exit_code"], 18)
        self.assertGreaterEqual(record["gpu_seconds"], .1)

    def test_cancel(self):
        for active in (False, True):
            with self.subTest(active=active):
                proc = self.launch(("allocate" if active else "touch queued") + "; sleep 60")
                marker = self.run_dir / ("authorized" if active else "queued")
                for _ in range(200):
                    if marker.exists():
                        break
                    time.sleep(.025)
                self.assertTrue(marker.exists())
                proc.send_signal(signal.SIGTERM)
                self.assertEqual(proc.wait(timeout=10), 143)
                self.assertEqual([r["exit_code"] for r in self.ledger()], [143] if active else [])

    def test_timeout(self):
        self.config(1)
        self.assertEqual(self.launch("allocate; sleep 60").wait(timeout=10), 124)
        record, = self.ledger()
        self.assertEqual(record["exit_code"], 124)
        self.assertGreaterEqual(record["gpu_seconds"], 1)

    def test_operator_final_outside_budget(self):
        proc = self.launch('test -z "${TAU_QUOTA_GATE:-}"', final=True)
        self.assertEqual(proc.wait(timeout=10), 0)
        self.assertEqual(self.ledger(), [])

    def test_sigkill_driver_keeps_lease_active_as_unconfirmed(self):
        proc = self.launch("allocate; kill -9 $$")
        self.assertEqual(proc.wait(timeout=10), 70)
        base = self.run_dir / "provenance"
        active = list((base / "gpu_quota_active").glob("*.json"))
        self.assertEqual(len(active), 1, "signal-killed driver must retain active cleanup_unconfirmed lease")
        self.assertEqual(list((base / "gpu_quota_finalized").glob("*.json")), [])
        rec = json.loads(active[0].read_text())
        self.assertTrue(rec.get("cleanup_unconfirmed"))
        self.assertEqual(rec.get("reconcile_status"), "cleanup_unconfirmed")

    def test_untrapped_sigterm_while_active_keeps_lease_unconfirmed(self):
        proc = self.launch("allocate; sleep 60", trap_term=False)
        marker = self.run_dir / "authorized"
        for _ in range(200):
            if marker.exists():
                break
            time.sleep(.025)
        self.assertTrue(marker.exists())
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=10), 70)
        base = self.run_dir / "provenance"
        active = list((base / "gpu_quota_active").glob("*.json"))
        self.assertEqual(len(active), 1, "untrapped SIGTERM without EXIT cleanup must retain active lease")
        self.assertEqual(list((base / "gpu_quota_finalized").glob("*.json")), [])
        rec = json.loads(active[0].read_text())
        self.assertTrue(rec.get("cleanup_unconfirmed"))
        self.assertEqual(rec.get("reconcile_status"), "cleanup_unconfirmed")

    def test_cleanup_failed_keeps_lease_active_and_blocks_double_booking(self):
        proc = self.launch(
            'allocate; printf "cleanup_failed\\n" > "${TAU_QUOTA_GATE}.cleanup_failed"; exit 70'
        )
        self.assertEqual(proc.wait(timeout=10), 70)
        base = self.run_dir / "provenance"
        active = list((base / "gpu_quota_active").glob("*.json"))
        self.assertEqual(len(active), 1, "unconfirmed cleanup must keep active lease open")
        self.assertEqual(list((base / "gpu_quota_finalized").glob("*.json")), [])
        rec = json.loads(active[0].read_text())
        self.assertTrue(rec.get("cleanup_unconfirmed"))
        self.assertEqual(rec.get("reconcile_status"), "cleanup_unconfirmed")

        # Reconciliation must NOT auto-finalize an unconfirmed-cleanup lease.
        rec_proc = subprocess.run(
            [sys.executable, str(ROOT / "lib/gpu_quota.py"), "reconcile", "--run-dir", str(self.run_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(rec_proc.returncode, 0)
        self.assertEqual(len(list((base / "gpu_quota_active").glob("*.json"))), 1)

        # Subsequent GPU check must fail because the 1 GPU is still held by the unconfirmed lease.
        chk = subprocess.run(
            [sys.executable, str(ROOT / "lib/gpu_quota.py"), "check", "--run-dir", str(self.run_dir), "--op", "eval-tau", "--gpus", "1"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(chk.returncode, 0)
