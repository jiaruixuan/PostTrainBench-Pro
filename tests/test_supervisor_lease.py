import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
LEASE_CLI = HARNESS / "lib" / "supervisor_lease.py"


class SupervisorLeaseTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.lease = self.root / "supervisor-lease"

    def tearDown(self):
        self.temp.cleanup()

    def cli(self, command, *arguments):
        return subprocess.run(
            [sys.executable, str(LEASE_CLI), command, *map(str, arguments)],
            text=True,
            capture_output=True,
        )

    def acquire_args(self, harness="codex", launch_token="a" * 32):
        return [
            "--lease-dir",
            self.lease,
            "--run-id",
            "run-lease",
            "--harness",
            harness,
            "--launch-token",
            launch_token,
            "--identity-sha256",
            "c" * 64,
            "--tmux-name",
            "posttrain-test-lease",
        ]

    def acquire(self, harness="codex", launch_token="a" * 32):
        return self.cli("acquire", *self.acquire_args(harness, launch_token))

    def release(self, owner):
        return self.cli(
            "release",
            "--lease-dir",
            self.lease,
            "--lease-token",
            owner["lease_token"],
            "--generation",
            owner["generation"],
        )

    def owner_args(self, owner):
        return [
            "--lease-dir",
            self.lease,
            "--lease-token",
            owner["lease_token"],
            "--generation",
            owner["generation"],
        ]

    def test_two_processes_cannot_acquire_same_run_lease(self):
        command = [
            sys.executable,
            str(LEASE_CLI),
            "acquire",
            *map(str, self.acquire_args()),
        ]
        first = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        second = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        results = [first.communicate(timeout=5), second.communicate(timeout=5)]
        returncodes = [first.returncode, second.returncode]

        self.assertEqual(returncodes.count(0), 1, results)
        self.assertEqual(sum(code != 0 for code in returncodes), 1, results)
        loser_stderr = results[returncodes.index(next(code for code in returncodes if code != 0))][1]
        self.assertIn("supervisor lease already owned", loser_stderr)
        owner = json.loads((self.lease / "owner.json").read_text(encoding="utf-8"))
        self.assertEqual(owner["harness"], "codex")

    def test_old_generation_cannot_release_replacement(self):
        first_result = self.acquire("codex", "a" * 32)
        self.assertEqual(first_result.returncode, 0, first_result.stderr)
        first = json.loads(first_result.stdout)
        self.assertEqual(self.release(first).returncode, 0)

        second_result = self.acquire("antigravity", "b" * 32)
        self.assertEqual(second_result.returncode, 0, second_result.stderr)
        second = json.loads(second_result.stdout)
        stale = self.release(first)

        self.assertNotEqual(stale.returncode, 0)
        self.assertIn("lease identity mismatch", stale.stderr)
        current = json.loads((self.lease / "owner.json").read_text(encoding="utf-8"))
        self.assertEqual(current["lease_token"], second["lease_token"])
        self.assertGreater(second["generation"], first["generation"])

    def test_symlink_owner_is_rejected(self):
        first_result = self.acquire()
        self.assertEqual(first_result.returncode, 0, first_result.stderr)
        owner = self.lease / "owner.json"
        outside = self.root / "outside.json"
        outside.write_text("{}\n", encoding="utf-8")
        owner.unlink()
        owner.symlink_to(outside)

        result = self.acquire("antigravity", "b" * 32)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("owner record is not a regular non-symlink file", result.stderr)
        self.assertEqual(outside.read_text(encoding="utf-8"), "{}\n")

    def test_validate_rejects_wrong_token_and_accepts_exact_identity(self):
        acquired = self.acquire()
        self.assertEqual(acquired.returncode, 0, acquired.stderr)
        owner = json.loads(acquired.stdout)
        wrong = self.cli(
            "validate",
            "--lease-dir",
            self.lease,
            "--lease-token",
            "f" * 32,
            "--generation",
            owner["generation"],
        )
        exact = self.cli("validate", *self.owner_args(owner))

        self.assertNotEqual(wrong.returncode, 0)
        self.assertIn("lease identity mismatch", wrong.stderr)
        self.assertEqual(exact.returncode, 0, exact.stderr)
        self.assertEqual(json.loads(exact.stdout)["lease_token"], owner["lease_token"])

    def test_live_bound_child_blocks_release_until_dead_and_cleared(self):
        acquired = self.acquire()
        self.assertEqual(acquired.returncode, 0, acquired.stderr)
        owner = json.loads(acquired.stdout)
        child = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            bound = self.cli(
                "bind-child",
                *self.owner_args(owner),
                "--pid",
                child.pid,
                "--pgid",
                os.getpgid(child.pid),
            )
            self.assertEqual(bound.returncode, 0, bound.stderr)
            refused = self.release(owner)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("bound child is still live", refused.stderr)

            child.terminate()
            child.wait(timeout=5)
            cleared = self.cli("clear-child", *self.owner_args(owner))
            self.assertEqual(cleared.returncode, 0, cleared.stderr)
            self.assertEqual(self.release(owner).returncode, 0)
        finally:
            if child.poll() is None:
                os.killpg(os.getpgid(child.pid), signal.SIGKILL)
                child.wait(timeout=5)

    def test_bind_supervisor_records_process_start_identity(self):
        acquired = self.acquire()
        self.assertEqual(acquired.returncode, 0, acquired.stderr)
        owner = json.loads(acquired.stdout)
        process = subprocess.Popen(["sleep", "30"])
        try:
            bound = self.cli(
                "bind-supervisor",
                *self.owner_args(owner),
                "--pid",
                process.pid,
            )
            self.assertEqual(bound.returncode, 0, bound.stderr)
            inspected = self.cli("inspect", "--lease-dir", self.lease)
            self.assertEqual(inspected.returncode, 0, inspected.stderr)
            supervisor = json.loads(inspected.stdout)["supervisor"]
            self.assertEqual(supervisor["pid"], process.pid)
            self.assertGreater(supervisor["start_time_ticks"], 0)
            self.assertEqual(supervisor["boot_id"], json.loads(acquired.stdout)["boot_id"])
        finally:
            process.terminate()
            process.wait(timeout=5)

    def test_adopt_legacy_requires_matching_run_and_supervisor_script(self):
        script = self.root / "supervise_external_agent_run.sh"
        script.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
        script.chmod(0o755)
        process = subprocess.Popen([str(script), "run-lease"])
        try:
            adopted = self.cli(
                "adopt-legacy",
                *self.acquire_args("antigravity", "d" * 32),
                "--supervisor-pid",
                process.pid,
            )
            self.assertEqual(adopted.returncode, 0, adopted.stderr)
            owner = json.loads(adopted.stdout)
            self.assertEqual(owner["harness"], "antigravity")
            self.assertEqual(owner["supervisor"]["pid"], process.pid)
        finally:
            process.terminate()
            process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
