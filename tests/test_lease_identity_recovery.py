import argparse
import json
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import cancel_run
import gpu_quota
from process_identity import SLURM_STEP_ID_RE


class LeaseIdentityRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        self.path = self.run / "provenance/gpu_quota_active/fixture.json"
        self.path.parent.mkdir(parents=True)
        self.record = dict(lease_id="fixture", op="train-run", gpus=1, charged_gpus=1,
            start_epoch=time.time() - 10, owner_pid=987654, owner_start_ticks=1,
            owner_host=socket.gethostname(), pgid=987655, pgid_start_ticks=2,
            pgid_created_by_run=True)
        self.path.write_text(json.dumps(self.record))
        (self.run / "task_config.json").write_text("{}")

    def tearDown(self):
        self.tmp.cleanup()

    def reconcile(self, leader, members_alive):
        with patch.object(gpu_quota, "same_process", return_value=False), \
             patch.object(gpu_quota, "group_snapshot", return_value=(leader, members_alive)):
            return gpu_quota.reconcile_run(self.run)

    def test_replaced_leader_settles_old_identity(self):
        report = self.reconcile(dict(pid=987655, pgid=987655, sid=987655,
                                     start_ticks=999, state="S"), True)
        self.assertEqual(report["finalized"], 1)
        final = json.loads((self.run / "provenance/gpu_quota_finalized/fixture.json").read_text())
        self.assertEqual(final["accounting_status"], "pgid_leader_replaced")

    def test_leaderless_members_keep_lease_active(self):
        report = self.reconcile(None, True)
        self.assertEqual(report["active"], 1)
        self.assertEqual(json.loads(self.path.read_text())["reconcile_status"], "leader_gone_members_alive")

    def test_zombie_replacement_with_live_members_remains_billable(self):
        report = self.reconcile(dict(pid=987655, pgid=987655, sid=987655,
                                     start_ticks=999, state="Z"), True)
        self.assertEqual(report["active"], 1)
        self.assertEqual(json.loads(self.path.read_text())["reconcile_status"], "leader_gone_members_alive")

    def test_dead_owner_and_empty_group_settle(self):
        report = self.reconcile(None, False)
        self.assertEqual(report["finalized"], 1)
        final = json.loads((self.run / "provenance/gpu_quota_finalized/fixture.json").read_text())
        self.assertEqual(final["finalize_reason"], "owner_exited")
        self.assertTrue(final["end_time_estimated"])

    def test_remote_cancel_reports_partial_without_freeing_budget(self):
        self.record["owner_host"] = "unreachable-other-host"
        self.path.write_text(json.dumps(self.record))
        args = argparse.Namespace(run_dir=str(self.run), run_id=self.run.name,
            quota_tool=str(ROOT / "lib/gpu_quota.py"), allocation_job_id="", grace_seconds=3)
        result = cancel_run.cancel_run(args)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["leases_finalized"], [])
        self.assertEqual(result["remaining_leases"][0]["lease_id"], "fixture")
        self.assertEqual(result["remaining_leases"][0]["owner_host"], "unreachable-other-host")
        self.assertTrue(self.path.exists())

    def test_only_numeric_scheduler_steps_are_cancellable(self):
        for value in ("123", "123.batch", "123.extern", "123_4.0", "123.0;kill"):
            with self.subTest(value=value):
                self.assertIsNone(SLURM_STEP_ID_RE.fullmatch(value))
        self.assertIsNotNone(SLURM_STEP_ID_RE.fullmatch("456.0"))
