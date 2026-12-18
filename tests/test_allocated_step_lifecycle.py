"""Real Linux process tests; no GPU, scheduler or paid services required."""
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
sys.path.insert(0, str(ROOT / "lib"))
from process_identity import group_alive, identity
from cancel_run import CancellationError, finalize_leases


@unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux process identities")
class AllocatedStepLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        (self.run / "task_config.json").write_text(json.dumps({
            "resource_policy": {"max_gpu_hours": 1, "max_gpus": 1}}))
        self.processes = []
        self.groups = []

    def tearDown(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
        for group in self.groups:
            if group_alive(group):
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for process in self.processes:
            process.communicate(timeout=15)
        self.tmp.cleanup()

    def quota(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "lib/gpu_quota.py"),
            *args, "--run-dir", str(self.run)], check=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def wait_until(self, condition, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = condition()
            if result:
                return result
            time.sleep(0.02)
        self.fail("process condition not reached before deadline")

    def active(self):
        paths = list((self.run / "provenance/gpu_quota_active").glob("*.json"))
        return json.loads(paths[0].read_text()) if paths else None

    def start(self, command, quota_tool=None, env=None):
        process = subprocess.Popen(["bash", str(ROOT / "lib/run_allocated_step.sh"),
            "--quota-tool", str(quota_tool or ROOT / "lib/gpu_quota.py"),
            "--run-dir", str(self.run), "--op", "train-run", "--gpus", "1",
            "--metadata", str(self.run / "host_control/quota.env"), "--", *command],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        self.processes.append(process)
        return process

    def start_long(self):
        marker = self.run / "started"
        process = self.start([sys.executable, "-c",
            f"from pathlib import Path; import time; Path({str(marker)!r}).touch(); time.sleep(120)"])
        self.wait_until(marker.exists)
        record = self.active()
        self.groups.append(record["pgid"])
        return process, record

    def final_records(self):
        return [json.loads(p.read_text()) for p in
                (self.run / "provenance/gpu_quota_finalized").glob("*.json")]

    def operator_start(self, command, timeout=30, kill_before_gate=False):
        area = self.run / "host_control/operator_final/test"
        area.mkdir(parents=True, mode=0o700)
        (area / "receipt.json").write_text('{}')
        entry = [sys.executable, "-I", str(ROOT / "lib/allocated_step.py")]
        if kill_before_gate:
            bootstrap = (f"import sys; sys.path.insert(0, {str(ROOT / 'lib')!r}); "
                         "import allocated_step as c,os,signal; "
                         "c.os.write=lambda *args: os.kill(os.getpid(),signal.SIGKILL); "
                         "raise SystemExit(c.main())")
            entry = [sys.executable, "-I", "-c", bootstrap]
        process = subprocess.Popen([*entry, "--operator-area", str(area), "--timeout-seconds", str(timeout),
            "--run-dir", str(self.run), "--op", "operator-final", "--gpus", "1",
            "--metadata", str(area / "process.env"), "--", *command],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.processes.append(process)
        return process, area

    def test_operator_controller_stops_group_without_agent_quota(self):
        marker = self.run / "operator-started"
        process, area = self.operator_start([sys.executable, "-c",
            f"import subprocess,time; from pathlib import Path; "
            f"subprocess.Popen(['sleep','120']); Path({str(marker)!r}).touch(); time.sleep(120)"])
        self.wait_until(marker.exists)
        record = json.loads((area / "process.json").read_text())
        self.groups.append(record["pgid"])
        process.terminate()
        _, error = process.communicate(timeout=15)
        self.assertEqual(process.returncode, 143, error)
        self.assertFalse(group_alive(record["pgid"]))
        final = json.loads((area / "process.json").read_text())
        self.assertEqual(final["state"], "finished")
        self.assertEqual(final["exit_code"], 143)
        self.assertFalse(self.active())
        self.assertEqual(self.final_records(), [])

    def test_operator_controller_has_explicit_wall_timeout(self):
        process, area = self.operator_start(["sleep", "120"], timeout=1)
        _, error = process.communicate(timeout=10)
        self.assertEqual(process.returncode, 124, error)
        self.assertEqual(json.loads((area / "process.json").read_text())["exit_code"], 124)
        self.assertEqual(self.final_records(), [])

    def test_operator_orphan_can_be_stopped_only_with_matching_group_identity(self):
        import operator_final
        marker = self.run / "orphan-started"
        process, area = self.operator_start([sys.executable, "-c",
            f"from pathlib import Path; import time; Path({str(marker)!r}).touch(); time.sleep(120)"])
        self.wait_until(marker.exists)
        record = json.loads((area / "process.json").read_text())
        self.groups.append(record["pgid"])
        process.kill()
        process.wait(timeout=5)
        changed = dict(record, pgid_start_ticks=record["pgid_start_ticks"]+1)
        (area / "process.json").write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "unverifiable"):
            operator_final.stop(self.run, area)
        self.assertTrue(group_alive(record["pgid"]))
        (area / "process.json").write_text(json.dumps(record))
        self.assertTrue(operator_final.stop(self.run, area)["stopped"])
        self.assertFalse(group_alive(record["pgid"]))
        final_process = json.loads((area / "process.json").read_text())
        self.assertEqual(final_process["state"], "finished")
        self.assertFalse(final_process['termination_escalated'])
        self.assertTrue((area/'result.json').exists())
        self.assertEqual(len((area.parent/'ledger.jsonl').read_text().splitlines()), 1)

    def test_operator_stop_escalates_only_after_term_grace(self):
        import operator_final
        marker = self.run/'ignoring-term'
        process, area = self.operator_start([sys.executable, '-c',
            f'import signal,time; from pathlib import Path; signal.signal(signal.SIGTERM,signal.SIG_IGN); Path({str(marker)!r}).touch(); time.sleep(120)'])
        self.wait_until(marker.exists)
        record = json.loads((area/'process.json').read_text())
        self.groups.append(record['pgid'])
        process.kill()
        process.wait(timeout=5)
        start = time.monotonic()
        self.assertTrue(operator_final.stop(self.run, area)['stopped'])
        self.assertGreaterEqual(time.monotonic()-start, 10)
        self.assertTrue(json.loads((area/'process.json').read_text())['termination_escalated'])
        self.assertFalse(group_alive(record['pgid']))

    def test_operator_death_before_gate_never_executes_command(self):
        import operator_final
        marker = self.run / "must-not-run"
        process, area = self.operator_start(["touch", str(marker)], kill_before_gate=True)
        process.communicate(timeout=10)
        self.assertEqual(process.returncode, -signal.SIGKILL)
        record = json.loads((area / "process.json").read_text())
        self.assertEqual(record["state"], "gated")
        self.assertFalse(marker.exists())
        self.wait_until(lambda: not group_alive(record["pgid"]))
        self.assertTrue(operator_final.stop(self.run, area)["stopped"])
        self.assertEqual(json.loads((area / "process.json").read_text())["state"], "finished")

    def test_fast_command_preserves_exit_and_owner_identity(self):
        process = self.start([sys.executable, "-c", "import time; time.sleep(.01)"])
        _, error = process.communicate(timeout=10)
        self.assertEqual(process.returncode, 0, error)
        records = self.final_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["owner_pid"], process.pid)
        self.assertGreater(records[0]["owner_start_ticks"], 0)
        self.assertLess(records[0]["gpu_seconds"], 2)

    def test_signals_finalize_once_and_stop_the_private_group(self):
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(signal=signum):
                before = len(self.final_records())
                process, record = self.start_long()
                process.send_signal(signum)
                _, error = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 128 + signum, error)
                self.assertFalse(group_alive(record["pgid"]))
                self.assertEqual(len(self.final_records()), before + 1)
                (self.run / "started").unlink()

    def test_live_local_lease_survives_expired_legacy_grace(self):
        process, record = self.start_long()
        path = self.run / "provenance/gpu_quota_active" / (record["lease_id"] + ".json")
        record.update(start_epoch=time.time() - 120, legacy_unbound_since_epoch=time.time() - 120)
        path.write_text(json.dumps(record))
        summary = json.loads(self.quota("summary", "--json").stdout)
        self.assertEqual(len(summary["active"]), 1)
        self.assertEqual(summary["active"][0]["reconcile_status"], "local_owner_active")
        self.assertIsNone(process.poll())

    def test_killed_controller_leaves_tracked_orphan_that_cancel_stops(self):
        process, record = self.start_long()
        process.kill()
        process.wait(timeout=5)
        summary = json.loads(self.quota("summary", "--json").stdout)
        self.assertEqual(summary["active"][0]["reconcile_status"], "orphan_step_running")
        warnings = []
        finalized = finalize_leases(self.run, self.run.name, ROOT / "lib/gpu_quota.py", .2, warnings)
        self.assertIn(record["lease_id"], finalized)
        self.assertFalse(group_alive(record["pgid"]))
        self.assertFalse(self.active())

    def test_death_before_gate_never_executes_command(self):
        # The wrapper persists a valid bind, then waits while still owning only
        # its inherited quota command descriptors. It never inherits the gate.
        tool = self.run / "delayed_quota.py"
        bound = self.run / "bound"
        tool.write_text("import subprocess, sys, time\n"
            f"rc = subprocess.call([sys.executable, {str(ROOT / 'lib/gpu_quota.py')!r}, *sys.argv[1:]])\n"
            "if sys.argv[1] == 'bind-step' and rc == 0:\n"
            f"    from pathlib import Path; Path({str(bound)!r}).write_text(str(__import__('os').getpid()))\n"
            "    time.sleep(3)\n"
            "sys.exit(rc)\n")
        marker = self.run / "should_not_execute"
        process = self.start([sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"], tool)
        self.wait_until(bound.exists)
        record = self.active()
        self.groups.append(record["pgid"])
        process.kill()
        process.wait(timeout=5)
        self.wait_until(lambda: not group_alive(record["pgid"]))
        self.assertFalse(marker.exists())
        self.quota("summary", "--json")
        self.assertFalse(self.active())

    def test_pid_reuse_cannot_authorize_group_cancellation(self):
        process, record = self.start_long()
        path = self.run / "provenance/gpu_quota_active" / (record["lease_id"] + ".json")
        record["owner_start_ticks"] += 1
        record["pgid_start_ticks"] += 1
        path.write_text(json.dumps(record))
        warnings = []
        with self.assertRaises(CancellationError):
            finalize_leases(self.run, self.run.name, ROOT / "lib/gpu_quota.py", .1, warnings)
        self.assertTrue(any("unverified process group" in warning for warning in warnings))
        self.assertTrue(group_alive(record["pgid"]))
        self.assertIsNone(process.poll())

    def test_timeout_returns_124(self):
        (self.run / "task_config.json").write_text(json.dumps({
            "resource_policy": {"max_gpu_hours": 1 / 3600, "max_gpus": 1}}))
        process = self.start(["sleep", "120"])
        _, error = process.communicate(timeout=10)
        self.assertEqual(process.returncode, 124, error)

    def test_timeout_escalates_ignored_term_to_137(self):
        (self.run / "task_config.json").write_text(json.dumps({
            "resource_policy": {"max_gpu_hours": 1 / 3600, "max_gpus": 1}}))
        process = self.start([sys.executable, "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)"])
        _, error = process.communicate(timeout=75)
        self.assertEqual(process.returncode, 137, error)
        self.assertEqual(len(self.final_records()), 1)

    def test_repeated_signal_keeps_original_exit_code(self):
        process, record = self.start_long()
        for _ in range(12):
            try:
                process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                break
            time.sleep(.005)
        _, error = process.communicate(timeout=15)
        self.assertEqual(process.returncode, 143, error)
        self.assertNotIn("Traceback", error)
        self.assertEqual(len(self.final_records()), 1)


if __name__ == "__main__":
    unittest.main()
