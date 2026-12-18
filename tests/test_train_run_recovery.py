import importlib.util
import fcntl
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
MODULE_PATH = HARNESS / "lib/train_run_recovery.py"
SPEC = importlib.util.spec_from_file_location("train_run_recovery", MODULE_PATH)
RECOVERY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RECOVERY)


class TrainRunRecoveryQuotaCompatibilityTest(unittest.TestCase):
    def test_quota_env_accepts_wrapper_identity_superset(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "quota.env"
            path.write_text(
                "lease_id=lease-1\n"
                "timeout_seconds=60\n"
                "start_epoch=1\n"
                "start_time=fixture\n"
                "allocation_job_id=205295\n"
                "slurm_step_id=205295.42\n"
                "slurm_node=hn1\n"
                "physical_gpu_devices=3\n"
                "slurm_allocated_gpus=8\n",
                encoding="utf-8",
            )

            values = RECOVERY.read_quota_env(path)

            self.assertEqual(values["lease_id"], "lease-1")
            self.assertEqual(values["slurm_step_id"], "205295.42")

    def test_matching_ledger_skips_partial_line_and_duplicate_lease(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "gpu_quota_ledger.jsonl"
            record = {
                "lease_id": "lease-1",
                "op": "train-run",
                "exit_code": 0,
            }
            path.write_text(
                '{"partial":\n'
                + json.dumps(record)
                + "\n"
                + json.dumps(record)
                + "\n",
                encoding="utf-8",
            )

            matched = RECOVERY.matching_ledger_record(path, "lease-1")

            self.assertEqual(matched, record)


class TrainRunCancelledRecoveryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name) / "run_test"
        self.train_id = "train_run_0001"
        RECOVERY.prepare(self.run, self.train_id, "252074", "hn1", "base",
                         1, 8, 1024, "train.sh", "/fixture/image.sif", "a" * 64)
        self.provenance = self.run / "provenance/train_runs" / self.train_id
        RECOVERY.atomic_write_json(self.provenance / "preallocation_transaction.json", {
            "schema_version": 1, "status": "committed", "run_id": self.run.name,
            "train_run_id": self.train_id,
        })
        logs = self.run / "logs/train_runs" / self.train_id
        logs.mkdir(parents=True)
        (logs / "stdout.log").write_text("saved intermediate checkpoint\n")
        (logs / "stderr.log").write_text("training interrupted\n")
        self.checkpoint = self.run / "checkpoints" / self.train_id
        self.checkpoint.mkdir(parents=True)
        (self.checkpoint / "model.safetensors").write_bytes(b"partial checkpoint fixture")
        quota = self.run / "tmp/train_runs" / self.train_id / "quota.env"
        quota.parent.mkdir(parents=True)
        quota.write_text(
            "lease_id=lease-1\ntimeout_seconds=60\nstart_epoch=1\nstart_time=fixture\n"
            "allocation_job_id=252074\nslurm_step_id=252074.3334\nslurm_node=hn1\n"
            "physical_gpu_devices=0\nslurm_allocated_gpus=8\n"
        )
        self.ledger_path = self.run / "provenance/gpu_quota_ledger.jsonl"
        self.ledger = {
            "lease_id": "lease-1", "op": "train-run", "exit_code": 137,
            "command_exit_code": 130, "accounting_status": "reconciled",
            "slurm_state": "CANCELLED", "allocation_job_id": "252074",
            "slurm_step_id": "252074.3334", "slurm_node": "hn1",
            "start_time": "2026-09-22T13:26:02+0800",
            "end_time": "2026-09-22T17:24:35+0800",
        }
        self.write_ledger()

    def write_ledger(self):
        self.ledger_path.write_text(json.dumps(self.ledger) + "\n")

    def test_cancelled_cli_registers_checkpoint_and_preserves_failure_and_accounting(self):
        before_ledger = self.ledger_path.read_bytes()
        before_model = (self.checkpoint / "model.safetensors").read_bytes()
        result = subprocess.run([
            sys.executable, str(MODULE_PATH), "finalize", "--run-dir", str(self.run),
            "--train-id", self.train_id, "--cancelled",
        ], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads((self.provenance / "train_run_manifest.json").read_text())
        self.assertEqual(manifest["completion_status"], "failed")
        self.assertEqual(manifest["exit_code"], 130)
        self.assertEqual(manifest["effective_exit_code"], 130)
        self.assertEqual(manifest["cancellation_recovery"]["slurm_exit_code"], 137)
        recorded = json.loads((self.provenance / "checkpoint_manifest.json").read_text())
        self.assertEqual(recorded, RECOVERY.checkpoint_manifest(self.checkpoint))
        self.assertEqual(self.ledger_path.read_bytes(), before_ledger)
        self.assertEqual((self.checkpoint / "model.safetensors").read_bytes(), before_model)

    def test_default_recovery_still_rejects_cancelled_training(self):
        with self.assertRaisesRegex(RECOVERY.RecoveryError, "did not complete successfully"):
            RECOVERY.finalize(self.run, self.train_id)
        self.assertFalse((self.provenance / "checkpoint_manifest.json").exists())

    def test_successful_recovery_remains_successful(self):
        self.ledger.update(exit_code=0, command_exit_code=0, slurm_state="COMPLETED")
        self.write_ledger()
        RECOVERY.finalize(self.run, self.train_id)
        manifest = json.loads((self.provenance / "train_run_manifest.json").read_text())
        self.assertEqual(manifest["completion_status"], "completed")
        self.assertEqual(manifest["exit_code"], 0)
        self.assertNotIn("cancellation_recovery", manifest)

    def test_cancelled_mode_rejects_unreconciled_or_non_cancelled_records(self):
        original = dict(self.ledger)
        for key, value in [
            ("accounting_status", "pending"), ("slurm_state", "RUNNING"),
            ("slurm_state", "FAILED"), ("slurm_state", "COMPLETED"),
            ("exit_code", 0), ("command_exit_code", 0),
            ("command_exit_code", "130"), ("op", "gpu-debug"),
        ]:
            with self.subTest(key=key, value=value):
                self.ledger = {**original, key: value}
                self.write_ledger()
                with self.assertRaisesRegex(RECOVERY.RecoveryError, "reconciled cancellation"):
                    RECOVERY.finalize(self.run, self.train_id, cancelled=True)
                self.assertFalse((self.provenance / "checkpoint_manifest.json").exists())

    def test_cancelled_mode_rejects_mismatched_step(self):
        self.ledger["slurm_step_id"] = "252074.9999"
        self.write_ledger()
        with self.assertRaisesRegex(RECOVERY.RecoveryError, "mismatched slurm_step_id"):
            RECOVERY.finalize(self.run, self.train_id, cancelled=True)
        self.assertFalse((self.provenance / "checkpoint_manifest.json").exists())

    def test_active_target_lease_prevents_recovery(self):
        active = self.run / "provenance/gpu_quota_active/lease-1.json"
        RECOVERY.atomic_write_json(active, {"lease_id": "lease-1"})
        with self.assertRaisesRegex(RECOVERY.RecoveryError, "still active"):
            RECOVERY.finalize(self.run, self.train_id, cancelled=True)
        self.assertFalse((self.provenance / "checkpoint_manifest.json").exists())

    def test_existing_gpu_operation_lock_prevents_recovery(self):
        lock = self.run / ".locks/gpu-operation.flock"
        lock.parent.mkdir(parents=True)
        with lock.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RECOVERY.RecoveryError, "another GPU operation"):
                RECOVERY.finalize(self.run, self.train_id, cancelled=True)
        self.assertFalse((self.provenance / "checkpoint_manifest.json").exists())

    def test_changed_existing_checkpoint_manifest_prevents_recovery(self):
        path = self.provenance / "checkpoint_manifest.json"
        RECOVERY.atomic_write_json(path, RECOVERY.checkpoint_manifest(self.checkpoint))
        (self.checkpoint / "model.safetensors").write_bytes(b"changed checkpoint fixture")
        with self.assertRaisesRegex(RECOVERY.RecoveryError, "does not match checkpoint contents"):
            RECOVERY.finalize(self.run, self.train_id, cancelled=True)
        self.assertFalse((self.provenance / "train_run_manifest.json").exists())

    def test_repeated_recovery_does_not_rewrite_final_records(self):
        RECOVERY.finalize(self.run, self.train_id, cancelled=True)
        path = self.provenance / "train_run_manifest.json"
        before = path.read_bytes()
        self.assertEqual(RECOVERY.finalize(self.run, self.train_id, cancelled=True),
                         f"already finalized {self.train_id}")
        self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
