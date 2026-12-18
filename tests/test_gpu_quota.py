import datetime
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
QUOTA = HARNESS / "lib" / "gpu_quota.py"
ALLOCATED_STEP = HARNESS / "lib" / "run_allocated_step.sh"


class GpuQuotaTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name)
        (self.run_dir / "provenance").mkdir()
        (self.run_dir / "task_config.json").write_text(
            json.dumps({"resource_policy": {"max_gpu_hours": 1, "max_gpus": 2}}),
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def quota(self, *args, check=True):
        return subprocess.run(
            [sys.executable, str(QUOTA), *args, "--run-dir", str(self.run_dir)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=check,
        )

    def summary(self):
        result = self.quota("summary", "--json")
        return json.loads(result.stdout)

    def write_fake_sacct(self, output, exit_code=0):
        path = self.run_dir / "fake_sacct.py"
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "args = sys.argv[1:]\n"
            "if '-j' not in args or args[args.index('-j') + 1] != '205295.42':\n"
            "    print('unexpected job query', file=sys.stderr)\n"
            "    raise SystemExit(91)\n"
            f"sys.stdout.write({output!r})\n"
            f"raise SystemExit({exit_code})\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def test_check_does_not_start_accounting(self):
        self.quota("check", "--op", "gpu-debug", "--gpus", "1")
        summary = self.summary()
        self.assertEqual(summary["active"], [])
        self.assertEqual(summary["used_gpu_seconds"], 0)

    def test_allocated_wrapper_accounts_only_command_runtime(self):
        metadata = self.run_dir / "quota.env"
        started = time.monotonic()
        subprocess.run(
            [
                "bash",
                str(ALLOCATED_STEP),
                "--quota-tool",
                str(QUOTA),
                "--run-dir",
                str(self.run_dir),
                "--op",
                "train-run",
                "--gpus",
                "2",
                "--metadata",
                str(metadata),
                "--",
                "bash",
                "-c",
                "sleep 0.2",
            ],
            check=True,
        )
        elapsed = time.monotonic() - started
        summary = self.summary()
        self.assertTrue(metadata.is_file())
        self.assertEqual(summary["active"], [])
        self.assertEqual(summary["finalized_records"], 1)
        self.assertGreater(summary["finalized_gpu_seconds"], 0.2)
        self.assertLess(summary["finalized_gpu_seconds"], elapsed * 2 + 0.5)

    def test_allocated_wrapper_fails_closed_without_required_slurm_identity(self):
        metadata = self.run_dir / "quota.env"

        result = subprocess.run(
            [
                "bash",
                str(ALLOCATED_STEP),
                "--quota-tool",
                str(QUOTA),
                "--run-dir",
                str(self.run_dir),
                "--op",
                "train-run",
                "--gpus",
                "1",
                "--metadata",
                str(metadata),
                "--require-slurm-identity",
                "--",
                "true",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Slurm step identity is required", result.stderr)
        self.assertFalse(metadata.exists())

    def test_allocated_wrapper_records_slurm_and_physical_gpu_identity(self):
        metadata = self.run_dir / "quota.env"
        env = {
            **os.environ,
            "SLURM_JOB_ID": "205295",
            "SLURM_STEP_ID": "42",
            "SLURMD_NODENAME": "hn1",
            "SLURM_STEP_GPUS": "0,1,2,3,4,5,6,7",
            "POSTTRAIN_PHYSICAL_GPU_DEVICES": "3",
        }

        subprocess.run(
            [
                "bash",
                str(ALLOCATED_STEP),
                "--quota-tool",
                str(QUOTA),
                "--run-dir",
                str(self.run_dir),
                "--op",
                "train-run",
                "--gpus",
                "1",
                "--metadata",
                str(metadata),
                "--",
                "true",
            ],
            env=env,
            check=True,
        )

        active_paths = list(
            (self.run_dir / "provenance/gpu_quota_active").glob("*.json")
        )
        self.assertEqual(len(active_paths), 1)
        record = json.loads(active_paths[0].read_text(encoding="utf-8"))
        self.assertEqual(record["charged_gpus"], 1)
        self.assertEqual(record["allocation_job_id"], "205295")
        self.assertEqual(record["slurm_step_id"], "205295.42")
        self.assertEqual(record["slurm_node"], "hn1")
        self.assertEqual(record["physical_gpu_devices"], [3])
        self.assertEqual(record["slurm_allocated_gpus"], 8)

        now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
        later = now + datetime.timedelta(seconds=1)
        sacct = self.write_fake_sacct(
            "205295.42|COMPLETED|"
            f"{now.isoformat()}|{later.isoformat()}|hn1|"
            "cpu=14,gres/gpu:h100=8,mem=220G,node=1|0:0\n"
        )
        self.quota("reconcile", "--sacct-bin", str(sacct))
        finalized = next(self.ledger_records())
        self.assertEqual(finalized["billing_basis"], "slurm_step_wall_time")
        self.assertAlmostEqual(finalized["elapsed_seconds"],
            max(0, later.timestamp() - max(now.timestamp(), record["exec_start_epoch"])), places=3)

    def test_reconcile_finalizes_terminal_slurm_step_at_sacct_end(self):
        start = datetime.datetime.fromisoformat(
            "2026-08-26T05:22:13+08:00"
        ).timestamp()
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        (active / "lease-terminal.json").write_text(
            json.dumps(
                {
                    "lease_id": "lease-terminal",
                    "op": "train-run",
                    "gpus": 1,
                    "charged_gpus": 1,
                    "start_epoch": start,
                    "start_time": "2026-08-26T05:22:13+0800",
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                    "slurm_node": "hn1",
                    "physical_gpu_devices": [3],
                    "slurm_allocated_gpus": 8,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct(
            "205295.42|CANCELLED by 23237|2026-08-26T05:22:13+08:00|"
            "2026-08-26T05:23:13+08:00|hn1|"
            "cpu=14,gres/gpu:h100=8,mem=220G,node=1|0:9\n"
        )

        result = self.quota("reconcile", "--sacct-bin", str(sacct))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.summary()["active"], [])
        record = json.loads(
            (self.run_dir / "provenance/gpu_quota_ledger.jsonl").read_text(
                encoding="utf-8"
            )
        )
        self.assertAlmostEqual(record["elapsed_seconds"], 60.0, places=3)
        self.assertEqual(record["slurm_state"], "CANCELLED")
        self.assertEqual(record["slurm_exit_code"], "0:9")
        self.assertEqual(record["exit_code"], 137)
        self.assertEqual(record["finalize_reason"], "slurm_terminal")
        self.assertEqual(record["accounting_status"], "reconciled")
        self.assertEqual(record["billing_basis"], "slurm_step_wall_time")

    def test_reconcile_uses_slurm_start_instead_of_local_lease_start(self):
        slurm_start = datetime.datetime.fromisoformat(
            "2026-08-26T05:22:13+08:00"
        ).timestamp()
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        (active / "lease-slurm-wall.json").write_text(
            json.dumps(
                {
                    "lease_id": "lease-slurm-wall",
                    "op": "train-run",
                    "gpus": 1,
                    "charged_gpus": 1,
                    "start_epoch": slurm_start - 300,
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct(
            "205295.42|COMPLETED|2026-08-26T05:22:13+08:00|"
            "2026-08-26T05:23:13+08:00|hn1|gres/gpu:h100=8|0:0\n"
        )

        self.quota("reconcile", "--sacct-bin", str(sacct))

        record = next(self.ledger_records())
        self.assertAlmostEqual(record["elapsed_seconds"], 60.0, places=3)
        self.assertAlmostEqual(record["slurm_start_epoch"], slurm_start, places=3)
        self.assertAlmostEqual(record["lease_start_epoch"], slurm_start - 300, places=3)

    def test_external_tau_stalled_heartbeat_preserves_only_live_matching_owner(self):
        owner = subprocess.Popen([
            sys.executable, "-c", "import time; time.sleep(60)",
            "/test/tau_eval_runner.py", "--run-dir", str(self.run_dir),
        ])
        try:
            time.sleep(0.05)
            active = self.run_dir / "provenance/gpu_quota_active"
            active.mkdir()
            now = time.time()
            for name, heartbeat_age, timeout, pid in [
                ("live", 85, 3600, owner.pid),
                ("stale", 601, 3600, owner.pid),
                ("budget_expired", 85, 100, owner.pid),
                ("wrong_owner", 85, 3600, os.getpid()),
            ]:
                (active / f"{name}.json").write_text(json.dumps({
                    "lease_id": name, "gpus": 1, "op": "eval-tau",
                    "pid": pid, "start_epoch": now - 120,
                    "legacy_unbound_since_epoch": now - heartbeat_age,
                    "timeout_seconds": timeout,
                }))
            self.quota("reconcile")
            self.assertEqual([p.stem for p in active.glob("*.json")], ["live"])
            record = json.loads((active / "live.json").read_text())
            self.assertEqual(record["legacy_unbound_since_epoch"], now - 85)
            self.assertEqual(record["timeout_seconds"], 3600)
            owner.terminate()
            owner.wait()
            self.quota("reconcile")
            self.assertFalse((active / "live.json").exists())
        finally:
            if owner.poll() is None:
                owner.terminate()
                owner.wait()

    def test_reconcile_freezes_legacy_unbound_lease_after_grace(self):
        now = time.time()
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        path = active / "legacy.json"
        path.write_text(
            json.dumps(
                {
                    "lease_id": "legacy",
                    "gpus": 1,
                    "start_epoch": now - 120,
                    "legacy_unbound_since_epoch": now - 61,
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = self.quota("reconcile", "--missing-grace-seconds", "60")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(path.exists())
        record = next(self.ledger_records())
        self.assertEqual(record["accounting_status"], "unaccounted")
        self.assertEqual(record["finalize_reason"], "legacy_unbound")

    def test_reconcile_freezes_terminal_step_without_end_after_grace(self):
        now = time.time()
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        path = active / "terminal-no-end.json"
        path.write_text(
            json.dumps(
                {
                    "lease_id": "terminal-no-end",
                    "gpus": 1,
                    "charged_gpus": 1,
                    "start_epoch": now - 120,
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                    "terminal_waiting_end_since_epoch": now - 61,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct(
            "205295.42|CANCELLED|2026-08-26T05:22:13+08:00|Unknown|"
            "hn1|gres/gpu:h100=8|0:9\n"
        )

        result = self.quota(
            "reconcile", "--sacct-bin", str(sacct), "--missing-grace-seconds", "60"
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(path.exists())
        record = next(self.ledger_records())
        self.assertEqual(record["accounting_status"], "unaccounted")
        self.assertEqual(record["finalize_reason"], "slurm_terminal_without_end")

    def test_reconcile_quarantines_malformed_lease_without_blocking_others(self):
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        (active / "broken.json").write_text('{"lease_id":', encoding="utf-8")
        good = active / "good.json"
        good.write_text(
            json.dumps(
                {
                    "lease_id": "good",
                    "gpus": 1,
                    "start_epoch": time.time(),
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct(
            "205295.42|RUNNING|2026-08-26T05:22:13+08:00|Unknown|"
            "hn1|gres/gpu:h100=8|0:0\n"
        )

        result = self.quota("reconcile", "--sacct-bin", str(sacct))

        report = json.loads(result.stdout)
        self.assertEqual(report["quarantined"], 1)
        self.assertTrue(good.exists())
        self.assertFalse((active / "broken.json").exists())
        quarantined = list(
            (self.run_dir / "provenance/gpu_quota_unaccounted").glob("broken.*.json")
        )
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].read_text(encoding="utf-8"), '{"lease_id":')

    def test_reconcile_quarantines_semantically_invalid_lease(self):
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        broken = active / "semantic.json"
        original = {
            "lease_id": "semantic",
            "gpus": 1,
            "start_epoch": "not-a-number",
            "allocation_job_id": "205295",
            "slurm_step_id": "205295.42",
        }
        broken.write_text(json.dumps(original) + "\n", encoding="utf-8")

        result = self.quota("reconcile")

        report = json.loads(result.stdout)
        self.assertEqual(report["quarantined"], 1)
        self.assertFalse(broken.exists())
        quarantined = list(
            (self.run_dir / "provenance/gpu_quota_unaccounted").glob(
                "semantic.*.json"
            )
        )
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(json.loads(quarantined[0].read_text(encoding="utf-8")), original)

    def test_reconcile_quarantines_null_gpu_count(self):
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        broken = active / "null-gpus.json"
        broken.write_text(
            json.dumps(
                {
                    "lease_id": "null-gpus",
                    "gpus": None,
                    "start_epoch": time.time(),
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = self.quota("reconcile")

        self.assertEqual(json.loads(result.stdout)["quarantined"], 1)
        self.assertFalse(broken.exists())

    def test_reconcile_bounds_invalid_slurm_timestamp_as_query_error(self):
        now = time.time()
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        path = active / "bad-slurm-time.json"
        path.write_text(
            json.dumps(
                {
                    "lease_id": "bad-slurm-time",
                    "gpus": 1,
                    "start_epoch": now - 120,
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                    "query_error_since_epoch": now - 61,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct(
            "205295.42|COMPLETED|not-a-time|also-bad|hn1|"
            "gres/gpu:h100=8|0:0\n"
        )

        result = self.quota(
            "reconcile",
            "--sacct-bin",
            str(sacct),
            "--query-error-grace-seconds",
            "60",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(path.exists())
        record = next(self.ledger_records())
        self.assertEqual(record["finalize_reason"], "slurm_query_unavailable")
        self.assertEqual(record["accounting_status"], "unaccounted")

    def test_reconcile_bounds_empty_slurm_state_as_query_error(self):
        now = time.time()
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        path = active / "empty-state.json"
        path.write_text(
            json.dumps(
                {
                    "lease_id": "empty-state",
                    "gpus": 1,
                    "start_epoch": now - 120,
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                    "query_error_since_epoch": now - 61,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct(
            "205295.42||2026-08-26T05:22:13+08:00|"
            "2026-08-26T05:23:13+08:00|hn1|gres/gpu:h100=8|0:0\n"
        )

        result = self.quota(
            "reconcile",
            "--sacct-bin",
            str(sacct),
            "--query-error-grace-seconds",
            "60",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(path.exists())
        self.assertEqual(
            next(self.ledger_records())["finalize_reason"],
            "slurm_query_unavailable",
        )

    def ledger_records(self):
        path = self.run_dir / "provenance/gpu_quota_ledger.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue

    def test_reconcile_freezes_step_missing_beyond_grace(self):
        now = time.time()
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        lease_path = active / "lease-missing.json"
        lease_path.write_text(
            json.dumps(
                {
                    "lease_id": "lease-missing",
                    "op": "gpu-debug",
                    "gpus": 1,
                    "charged_gpus": 1,
                    "start_epoch": now - 120,
                    "start_time": "fixture",
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct("")

        first = self.quota(
            "reconcile",
            "--sacct-bin",
            str(sacct),
            "--missing-grace-seconds",
            "60",
        )
        self.assertEqual(first.returncode, 0, first.stderr)
        pending = json.loads(lease_path.read_text(encoding="utf-8"))
        self.assertEqual(pending["reconcile_status"], "slurm_step_missing")
        pending["missing_since_epoch"] = now - 61
        lease_path.write_text(json.dumps(pending) + "\n", encoding="utf-8")

        second = self.quota(
            "reconcile",
            "--sacct-bin",
            str(sacct),
            "--missing-grace-seconds",
            "60",
        )

        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertFalse(lease_path.exists())
        record = json.loads(
            (self.run_dir / "provenance/gpu_quota_ledger.jsonl").read_text(
                encoding="utf-8"
            )
        )
        self.assertAlmostEqual(record["end_epoch"], now - 61, delta=0.2)
        self.assertEqual(record["exit_code"], 255)
        self.assertEqual(record["finalize_reason"], "slurm_step_missing")
        self.assertEqual(record["accounting_status"], "unaccounted")

    def test_reconcile_freezes_persistent_slurm_query_failure(self):
        now = time.time()
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        lease_path = active / "lease-query-error.json"
        lease_path.write_text(
            json.dumps(
                {
                    "lease_id": "lease-query-error",
                    "op": "train-run",
                    "gpus": 1,
                    "charged_gpus": 1,
                    "start_epoch": now - 120,
                    "start_time": "fixture",
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                    "query_error_since_epoch": now - 61,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct("scheduler unavailable\n", exit_code=2)

        result = self.quota(
            "reconcile",
            "--sacct-bin",
            str(sacct),
            "--query-error-grace-seconds",
            "60",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(lease_path.exists())
        record = json.loads(
            (self.run_dir / "provenance/gpu_quota_ledger.jsonl").read_text(
                encoding="utf-8"
            )
        )
        self.assertAlmostEqual(record["end_epoch"], now - 61, delta=0.2)
        self.assertEqual(record["exit_code"], 255)
        self.assertEqual(record["finalize_reason"], "slurm_query_unavailable")
        self.assertEqual(record["accounting_status"], "unaccounted")

    def test_reconcile_all_skips_runs_without_active_leases(self):
        run_root = self.run_dir / "runs"
        empty_run = run_root / "empty-run"
        (empty_run / "provenance/gpu_quota_active").mkdir(parents=True)

        result = subprocess.run(
            [
                sys.executable,
                str(QUOTA),
                "reconcile-all",
                "--run-root",
                str(run_root),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertEqual(json.loads(result.stdout)["reports"], [])

    def test_reconcile_rejects_non_finite_grace(self):
        result = self.quota(
            "reconcile", "--missing-grace-seconds", "nan", check=False
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be a finite positive number", result.stderr)

    def test_max_gpu_limit_is_checked_before_allocation(self):
        result = self.quota(
            "check",
            "--op",
            "gpu-debug",
            "--gpus",
            "3",
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exceeds task resource_policy.max_gpus=2", result.stderr)

    def test_reserve_rejects_concurrent_gpus_above_run_limit(self):
        self.quota("reserve", "--op", "gpu-debug", "--gpus", "1")

        result = self.quota(
            "reserve",
            "--op",
            "gpu-debug",
            "--gpus",
            "2",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "active 1 + requested 2 GPUs exceeds task resource_policy.max_gpus=2",
            result.stderr,
        )
        self.assertEqual(len(self.summary()["active"]), 1)

    def test_concurrency_check_uses_charged_gpus_for_new_leases(self):
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        (active / "new-schema.json").write_text(
            json.dumps(
                {
                    "lease_id": "new-schema",
                    "charged_gpus": 2,
                    "start_epoch": time.time(),
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct(
            "205295.42|RUNNING|2026-08-26T05:22:13+08:00|Unknown|"
            "hn1|gres/gpu:h100=8|0:0\n"
        )

        result = self.quota(
            "check",
            "--op",
            "gpu-debug",
            "--gpus",
            "1",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("active 2 + requested 1 GPUs", result.stderr)

    def test_reserve_can_require_complete_slurm_identity(self):
        result = self.quota(
            "reserve",
            "--op",
            "gpu-debug",
            "--gpus",
            "1",
            "--require-slurm-identity",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Slurm step identity is required", result.stderr)
        self.assertEqual(list((self.run_dir / "provenance").glob("gpu_quota_active/*")), [])

    def test_stale_legacy_lock_directory_is_migrated(self):
        legacy_lock = self.run_dir / "provenance/gpu_quota.lock"
        legacy_lock.mkdir()

        result = self.quota("reserve", "--op", "gpu-debug", "--gpus", "1")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(legacy_lock.is_file())

    def test_quota_lock_is_released_when_allocation_is_sigkilled(self):
        marker = self.run_dir / "lock-held"
        lock = self.run_dir / "provenance/gpu_quota.lock"
        code = (
            "import pathlib,sys,time; "
            f"sys.path.insert(0, {str(QUOTA.parent)!r}); "
            "import gpu_quota; "
            f"lock=pathlib.Path({str(lock)!r}); marker=pathlib.Path({str(marker)!r}); "
            "ctx=gpu_quota.quota_lock(lock); ctx.__enter__(); "
            "marker.write_text('held'); time.sleep(30)"
        )
        allocation = subprocess.Popen([sys.executable, "-c", code])
        try:
            deadline = time.monotonic() + 5
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(marker.exists())
            os.kill(allocation.pid, signal.SIGKILL)
            allocation.wait(timeout=5)

            result = self.quota("reserve", "--op", "gpu-debug", "--gpus", "1")

            self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            if allocation.poll() is None:
                allocation.kill()
                allocation.wait()

    def test_allocated_wrapper_finalizes_failed_command(self):
        metadata = self.run_dir / "failed-quota.env"
        result = subprocess.run(
            [
                "bash",
                str(ALLOCATED_STEP),
                "--quota-tool",
                str(QUOTA),
                "--run-dir",
                str(self.run_dir),
                "--op",
                "gpu-debug",
                "--gpus",
                "1",
                "--metadata",
                str(metadata),
                "--",
                "bash",
                "-c",
                "sleep 0.1; exit 17",
            ],
            check=False,
        )
        self.assertEqual(result.returncode, 17)
        summary = self.summary()
        self.assertEqual(summary["active"], [])
        self.assertEqual(summary["finalized_records"], 1)

        ledger = (self.run_dir / "provenance" / "gpu_quota_ledger.jsonl").read_text(
            encoding="utf-8"
        )
        self.assertEqual(json.loads(ledger)["exit_code"], 17)

    def test_finalize_accepts_an_explicit_end_time_for_recovery(self):
        reserved = self.quota(
            "reserve", "--op", "train-run", "--gpus", "2"
        ).stdout.splitlines()
        values = dict(line.split("=", 1) for line in reserved if "=" in line)
        end_epoch = float(values["start_epoch"]) + 10.0

        self.quota(
            "finalize",
            "--lease-id",
            values["lease_id"],
            "--exit-code",
            "143",
            "--end-epoch",
            str(end_epoch),
        )

        summary = self.summary()
        self.assertEqual(summary["active"], [])
        self.assertAlmostEqual(summary["finalized_gpu_seconds"], 20.0, places=3)
        ledger = json.loads(
            (self.run_dir / "provenance" / "gpu_quota_ledger.jsonl").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(ledger["exit_code"], 143)

    def test_finalize_is_idempotent_after_ledger_append_before_active_unlink(self):
        reserved = self.quota(
            "reserve", "--op", "train-run", "--gpus", "1"
        ).stdout.splitlines()
        values = dict(line.split("=", 1) for line in reserved if "=" in line)
        lease_id = values["lease_id"]
        active_path = self.run_dir / f"provenance/gpu_quota_active/{lease_id}.json"

        self.quota("finalize", "--lease-id", lease_id, "--exit-code", "0")
        finalized = json.loads(
            (self.run_dir / f"provenance/gpu_quota_finalized/{lease_id}.json").read_text(
                encoding="utf-8"
            )
        )
        active_path.parent.mkdir(parents=True, exist_ok=True)
        active_path.write_text(json.dumps(finalized) + "\n", encoding="utf-8")

        self.quota("finalize", "--lease-id", lease_id, "--exit-code", "0")

        records = [
            record
            for record in self.ledger_records()
            if record.get("lease_id") == lease_id
        ]
        self.assertEqual(len(records), 1)
        self.assertFalse(active_path.exists())

    def test_summary_tolerates_partial_jsonl_and_deduplicates_lease_ids(self):
        ledger = self.run_dir / "provenance/gpu_quota_ledger.jsonl"
        record = {
            "lease_id": "once",
            "gpu_seconds": 12,
            "elapsed_seconds": 12,
        }
        ledger.write_text(
            json.dumps(record) + "\n" + json.dumps(record) + "\n" + '{"lease_id":',
            encoding="utf-8",
        )

        summary = self.summary()

        self.assertEqual(summary["finalized_records"], 1)
        self.assertEqual(summary["finalized_gpu_seconds"], 12)

    def test_orphaned_long_running_step_keeps_billing(self):
        """Long task / orphan: the caller is gone, the GPU work is not.

        Billing must follow the Slurm step, not the launcher that asked for
        it: a lease started hours ago whose launcher pid no longer exists is
        still real GPU time and must stay reserved until the step ends.
        """

        start = datetime.datetime.fromisoformat(
            "2026-08-26T05:22:13+08:00"
        ).timestamp()
        active = self.run_dir / "provenance/gpu_quota_active"
        active.mkdir()
        (active / "lease-orphan.json").write_text(
            json.dumps(
                {
                    "lease_id": "lease-orphan",
                    "op": "gpu-debug",
                    "gpus": 1,
                    "charged_gpus": 1,
                    "pid": 2147483,  # launcher long gone
                    "start_epoch": start,
                    "start_time": "2026-08-26T05:22:13+0800",
                    "allocation_job_id": "205295",
                    "slurm_step_id": "205295.42",
                    "slurm_node": "hn1",
                    "physical_gpu_devices": [3],
                    "slurm_allocated_gpus": 8,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        sacct = self.write_fake_sacct(
            "205295.42|RUNNING|2026-08-26T05:22:13+08:00||hn1|"
            "cpu=14,gres/gpu:h100=8,mem=220G,node=1|0:0\n"
        )

        result = self.quota("reconcile", "--sacct-bin", str(sacct))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((active / "lease-orphan.json").is_file())
        self.assertFalse(
            (self.run_dir / "provenance/gpu_quota_ledger.jsonl").exists()
        )
        report = json.loads(result.stdout)
        self.assertEqual(report["active"], 1)
        self.assertEqual(report["finalized"], 0)

    def write_active(self, lease_id: str, **fields) -> Path:
        record = {"lease_id": lease_id, "gpus": 1, "start_epoch": time.time()}
        record.update(fields)
        path = self.run_dir / "provenance" / "gpu_quota_active" / f"{lease_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return path

    def reconcile(self) -> dict:
        result = subprocess.run(
            [sys.executable, str(QUOTA), "reconcile", "--run-dir", str(self.run_dir)],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_unreadable_record_with_a_live_owner_keeps_its_reservation(self):
        lease = self.run_dir / "provenance/gpu_quota_active/live_lease.json"
        lease.parent.mkdir(parents=True, exist_ok=True)
        lease.write_text(
            '{"lease_id": "live_lease", "gpus": 1, "pid": %d, "start_epoch": %.3f,'
            % (os.getpid(), time.time()),
            encoding="utf-8",
        )

        report = self.reconcile()

        self.assertEqual(report["quarantined"], 0)
        self.assertEqual(report["unreadable_alive"], 1)
        self.assertTrue(lease.is_file())
        self.assertEqual(
            list((self.run_dir / "provenance/gpu_quota_unaccounted").glob("*.json")),
            [],
        )

    def test_unreadable_record_with_a_dead_owner_is_quarantined(self):
        lease = self.run_dir / "provenance/gpu_quota_active/dead_lease.json"
        lease.parent.mkdir(parents=True, exist_ok=True)
        lease.write_text(
            '{"lease_id": "dead_lease", "gpus": 1, "pid": 2147483'
            ', "start_epoch": 1.0',
            encoding="utf-8",
        )

        report = self.reconcile()

        self.assertEqual(report["quarantined"], 1)
        self.assertFalse(lease.exists())
        self.assertEqual(
            len(list((self.run_dir / "provenance/gpu_quota_unaccounted").glob("*.json"))),
            1,
        )

    def test_quarantined_lease_of_a_running_owner_is_restored(self):
        quarantine = self.run_dir / "provenance/gpu_quota_unaccounted"
        quarantine.mkdir(parents=True, exist_ok=True)
        now = time.time()
        (quarantine / f"stuck.{int(now)}.abcd1234.json").write_text(
            json.dumps(
                {
                    "lease_id": "stuck",
                    "gpus": 1,
                    "pid": os.getpid(),
                    "start_epoch": now,
                    "legacy_unbound_since_epoch": now,
                }
            )
            + "\n",
            encoding="utf-8",
        )

        report = self.reconcile()

        self.assertEqual(report["restored"], 1)
        restored = (
            self.run_dir / "provenance/gpu_quota_active/stuck.json"
        )
        self.assertTrue(restored.is_file())
        record = json.loads(restored.read_text(encoding="utf-8"))
        self.assertIn("restored_epoch", record)
        # The same pass then reconciles it normally; the restore marker stays.
        self.assertGreater(record["restored_epoch"], 0)
        self.assertEqual(list(quarantine.glob("*.json")), [])

    def test_settled_lease_is_not_restored_from_quarantine(self):
        quarantine = self.run_dir / "provenance/gpu_quota_unaccounted"
        quarantine.mkdir(parents=True, exist_ok=True)
        now = time.time()
        (quarantine / f"settled.{int(now)}.deadbeef.json").write_text(
            json.dumps(
                {
                    "lease_id": "settled",
                    "gpus": 1,
                    "pid": os.getpid(),
                    "start_epoch": now,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (self.run_dir / "provenance/gpu_quota_ledger.jsonl").write_text(
            json.dumps({"lease_id": "settled", "gpu_seconds": 1}) + "\n",
            encoding="utf-8",
        )

        report = self.reconcile()

        self.assertEqual(report["restored"], 0)
        self.assertFalse(
            (self.run_dir / "provenance/gpu_quota_active/settled.json").exists()
        )
        self.assertEqual(len(list(quarantine.glob("*.json"))), 1)

    def unit_key(self, run_root: Path) -> str:
        result = subprocess.run(
            [sys.executable, str(QUOTA), "unit-key", "--run-root", str(run_root)],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def test_reconciler_identity_follows_the_inode_not_the_path(self):
        """The same run tree reached through two paths is one instance."""

        real = self.run_dir / "primary_runs"
        real.mkdir()
        alias = self.run_dir / "alias_runs"
        alias.symlink_to(real)

        primary = self.unit_key(real)
        self.assertEqual(len(primary), 16)
        self.assertEqual(self.unit_key(alias), primary)

        other = self.run_dir / "other_runs"
        other.mkdir()
        self.assertNotEqual(self.unit_key(other), primary)

    def test_reconciler_identity_rejects_a_missing_run_root(self):
        result = subprocess.run(
            [
                sys.executable,
                str(QUOTA),
                "unit-key",
                "--run-root",
                str(self.run_dir / "absent"),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("run root does not exist", result.stderr)


if __name__ == "__main__":
    unittest.main()
