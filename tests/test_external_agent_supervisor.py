import json
import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
SUPERVISOR = HARNESS / "lib" / "supervise_external_agent_run.sh"
READINESS = HARNESS / "lib" / "supervisor_readiness.py"
AGENT_HARNESSES = HARNESS / "lib" / "agent_harnesses.py"
RECOVERY = HARNESS / "lib" / "train_run_recovery.py"


class ExternalAgentSupervisorTest(unittest.TestCase):
    def test_permanent_failure_stops_after_configured_restart_limit(self):
        root = Path(self._temp.name)
        fake_harness, run_dir, calls = self.make_fixture(root)
        (fake_harness / "bin/posttrainctl").write_text(
            """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$FAKE_CALLS"
if [ "$(wc -l < "$FAKE_CALLS")" -le 3 ]; then
  exit 9
fi
mkdir -p "$FAKE_RUN/provenance/submissions"
printf '{}\\n' > "$FAKE_RUN/provenance/submissions/final.submitted_ckpt_manifest.json"
""",
            encoding="utf-8",
        )
        (fake_harness / "bin/posttrainctl").chmod(0o755)
        env = os.environ.copy()
        env.update(
            {
                "EXTERNAL_AGENT_SUPERVISOR_RETRY_SECONDS": "0",
                "EXTERNAL_AGENT_SUPERVISOR_MAX_RESTARTS": "2",
                "FAKE_CALLS": str(calls),
                "FAKE_RUN": str(run_dir),
            }
        )

        result = subprocess.run(
            [
                "bash",
                str(SUPERVISOR),
                str(fake_harness),
                "dsh",
                "run_limited",
                str(run_dir),
                "workspace/task_prompt.md",
                "example-dsh-model",
                "max",
                "0",
                "tmux-limited",
                "0123456789abcdef0123456789abcdef",
                "a" * 64,
                "",
            ],
            env=env,
            check=False,
            timeout=5,
        )

        self.assertEqual(result.returncode, 9)
        self.assertEqual(len(calls.read_text(encoding="utf-8").splitlines()), 3)
        failure = json.loads(
            (run_dir / "provenance/supervisor_failure.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(failure["harness"], "dsh")
        self.assertEqual(failure["attempts"], 3)
        self.assertEqual(failure["max_restarts"], 2)
        self.assertEqual(failure["exit_code"], 9)
        self.assertEqual(failure["reason"], "restart_limit_exhausted")


    def test_claude_defaults_to_unlimited_exact_session_resume(self):
        self._exercise_claude_recovery(cancel=False)

    def test_claude_unlimited_recovery_stops_on_operator_cancellation(self):
        self._exercise_claude_recovery(cancel=True)

    def _exercise_claude_recovery(self, cancel):
        root = Path(self._temp.name)
        fake_harness, run_dir, calls = self.make_fixture(root)
        ctl = fake_harness / "bin/posttrainctl"
        ctl.write_text("""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$FAKE_CALLS"
count="$(wc -l < "$FAKE_CALLS")"
if [ "$count" -eq 6 ]; then
  mkdir -p "$FAKE_RUN/provenance/submissions"
  printf '{}\\n' > "$FAKE_RUN/provenance/submissions/final.submitted_ckpt_manifest.json"
elif [ "$CANCEL_TEST" = "1" ] && [ "$count" -eq 2 ]; then
  printf '# Operator cancellation\\n' > "$FAKE_RUN/workspace/operator_intervention.md"
fi
exit 0
""")
        ctl.chmod(0o755)
        env = os.environ.copy()
        env.pop("EXTERNAL_AGENT_SUPERVISOR_MAX_RESTARTS", None)
        env.update({"EXTERNAL_AGENT_SUPERVISOR_RETRY_SECONDS": "0",
                    "FAKE_CALLS": str(calls), "FAKE_RUN": str(run_dir),
                    "CANCEL_TEST": "1" if cancel else "0"})
        session = "01234567-89ab-4def-8123-456789abcdef"
        result = subprocess.run(
            ["bash", str(SUPERVISOR), str(fake_harness), "claude", "run_test",
             str(run_dir), "workspace/task_prompt.md", "example-claude-alt-flash", "max",
             "0", "test-claude-unlimited", "0"*32, "a"*64, session],
            env=env, capture_output=True, text=True, timeout=10)
        attempts = calls.read_text().splitlines()
        self.assertEqual(len(attempts), 2 if cancel else 6, result.stderr)
        if not cancel:
            self.assertEqual(result.returncode, 0, result.stderr)
        for attempt in attempts[1:]:
            self.assertIn("--resume", attempt)
            self.assertIn("--session-id " + session, attempt)
        self.assertFalse((run_dir/"provenance/supervisor_failure.json").exists())

    def make_fixture(self, root: Path):
        fake_harness = root / "harness"
        fake_bin = fake_harness / "bin"
        fake_lib = fake_harness / "lib"
        run_dir = root / "run"
        fake_bin.mkdir(parents=True)
        fake_lib.mkdir()
        self.assertTrue(READINESS.is_file())
        (fake_lib / "supervisor_readiness.py").symlink_to(READINESS)
        (fake_lib / "host_control.py").symlink_to(HARNESS / "lib/host_control.py")
        (fake_lib / "agent_harnesses.py").symlink_to(AGENT_HARNESSES)
        (fake_lib / "train_run_recovery.py").symlink_to(RECOVERY)
        (run_dir / "workspace").mkdir(parents=True)
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )
        calls = root / "calls.txt"
        fake_ctl = fake_bin / "posttrainctl"
        fake_ctl.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$FAKE_CALLS"
count="$(wc -l < "$FAKE_CALLS")"
if [ "$count" -eq 1 ]; then
  exit 9
fi
mkdir -p "$FAKE_RUN/provenance/submissions"
printf '{}\\n' > "$FAKE_RUN/provenance/submissions/final.submitted_ckpt_manifest.json"
""",
            encoding="utf-8",
        )
        fake_ctl.chmod(0o755)
        validator = fake_lib / "validate_submission.py"
        validator.write_text(
            """#!/usr/bin/env python3
import sys
from pathlib import Path

run_dir = Path(sys.argv[sys.argv.index("--run-dir") + 1])
found = next(run_dir.glob("provenance/submissions/*.submitted_ckpt_manifest.json"), None)
raise SystemExit(0 if found else 1)
""",
            encoding="utf-8",
        )
        validator.chmod(0o755)
        return fake_harness, run_dir, calls

    def run_supervisor(
        self,
        harness: str,
        model: str,
        effort: str = "max",
    ):
        root = Path(self._temp.name)
        fake_harness, run_dir, calls = self.make_fixture(root)
        env = os.environ.copy()
        env.update(
            {
                "EXTERNAL_AGENT_SUPERVISOR_RETRY_SECONDS": "0",
                "FAKE_CALLS": str(calls),
                "FAKE_RUN": str(run_dir),
            }
        )
        session_id = (
            "01234567-89ab-4def-8123-456789abcdef"
            if harness == "claude"
            else ""
        )
        subprocess.run(
            [
                "bash",
                str(SUPERVISOR),
                str(fake_harness),
                harness,
                "run_test",
                str(run_dir),
                "workspace/task_prompt.md",
                model,
                effort,
                "0",
                f"test-{harness}",
                "0123456789abcdef0123456789abcdef",
                "a" * 64,
                session_id,
            ],
            env=env,
            check=True,
        )
        return calls.read_text(encoding="utf-8").splitlines()

    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._temp.cleanup()

    def test_publishes_ready_after_lock_and_removes_it_on_exit(self):
        self.assertTrue(READINESS.is_file())
        root = Path(self._temp.name)
        fake_harness = root / "ready-harness"
        fake_bin = fake_harness / "bin"
        fake_lib = fake_harness / "lib"
        run_dir = root / "ready-run"
        fake_bin.mkdir(parents=True)
        fake_lib.mkdir()
        (run_dir / "workspace").mkdir(parents=True)
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )
        (fake_lib / "supervisor_readiness.py").symlink_to(READINESS)
        (fake_lib / "host_control.py").symlink_to(HARNESS / "lib/host_control.py")
        (fake_lib / "agent_harnesses.py").symlink_to(AGENT_HARNESSES)
        (fake_lib / "train_run_recovery.py").symlink_to(RECOVERY)
        (fake_lib / "validate_submission.py").write_text(
            "#!/usr/bin/env python3\nraise SystemExit(1)\n", encoding="utf-8"
        )
        ctl = fake_bin / "posttrainctl"
        ctl.write_text("#!/usr/bin/env bash\nexec sleep 30\n", encoding="utf-8")
        ctl.chmod(0o755)
        process = subprocess.Popen(
            [
                "bash",
                str(SUPERVISOR),
                str(fake_harness),
                "dsh",
                "run_ready",
                str(run_dir),
                "workspace/task_prompt.md",
                "example-dsh-model",
                "max",
                "0",
                "tmux-ready",
                "0123456789abcdef0123456789abcdef",
                "a" * 64,
                "",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        ready = run_dir / "provenance/dsh_supervisor/ready.json"
        try:
            deadline = time.monotonic() + 3
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(ready.is_file())
            record = json.loads(ready.read_text(encoding="utf-8"))
            self.assertEqual(record["pid"], process.pid)
            self.assertEqual(record["harness"], "dsh")
            self.assertTrue((run_dir / ".locks/dsh-supervisor.lock").is_file())
        finally:
            if process.poll() is None:
                process.terminate()
            process.communicate(timeout=8)
        self.assertFalse(ready.exists())

    def test_reacquires_lock_after_supervisor_is_killed(self):
        root = Path(self._temp.name)
        fake_harness = root / "crash-harness"
        fake_bin = fake_harness / "bin"
        fake_lib = fake_harness / "lib"
        run_dir = root / "crash-run"
        fake_bin.mkdir(parents=True)
        fake_lib.mkdir()
        (run_dir / "workspace").mkdir(parents=True)
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )
        (fake_lib / "supervisor_readiness.py").symlink_to(READINESS)
        (fake_lib / "host_control.py").symlink_to(HARNESS / "lib/host_control.py")
        (fake_lib / "agent_harnesses.py").symlink_to(AGENT_HARNESSES)
        (fake_lib / "train_run_recovery.py").symlink_to(RECOVERY)
        (fake_lib / "validate_submission.py").write_text(
            "#!/usr/bin/env python3\nraise SystemExit(1)\n", encoding="utf-8"
        )
        child_pid_file = root / "external-child.pid"
        ctl = fake_bin / "posttrainctl"
        ctl.write_text(
            "#!/usr/bin/env bash\nprintf '%s\\n' \"$$\" > \"$FAKE_CHILD_PID\"\nexec sleep 30\n",
            encoding="utf-8",
        )
        ctl.chmod(0o755)
        env = os.environ.copy()
        env["FAKE_CHILD_PID"] = str(child_pid_file)

        def start_supervisor():
            return subprocess.Popen(
                [
                    "bash",
                    str(SUPERVISOR),
                    str(fake_harness),
                    "dsh",
                    "run_crash",
                    str(run_dir),
                    "workspace/task_prompt.md",
                    "example-dsh-model",
                    "max",
                    "1",
                    "test-dsh-crash",
                    "0123456789abcdef0123456789abcdef",
                    "a" * 64,
                    "",
                ],
                env=env,
                start_new_session=True,
            )

        ready = run_dir / "provenance/dsh_supervisor/ready.json"
        first = start_supervisor()
        second = None
        contender = None
        orphan_pid = None
        try:
            deadline = time.monotonic() + 3
            while (
                (not ready.exists() or not child_pid_file.exists())
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            self.assertTrue(ready.is_file())
            self.assertTrue(child_pid_file.is_file())
            orphan_pid = int(child_pid_file.read_text(encoding="utf-8"))

            contender = start_supervisor()
            self.assertEqual(contender.wait(timeout=3), 1)
            record = json.loads(ready.read_text(encoding="utf-8"))
            self.assertEqual(record["pid"], first.pid)

            first.kill()
            first.wait(timeout=3)
            second = start_supervisor()
            deadline = time.monotonic() + 3
            record = None
            while time.monotonic() < deadline:
                if ready.exists():
                    record = json.loads(ready.read_text(encoding="utf-8"))
                    if record["pid"] == second.pid:
                        break
                time.sleep(0.02)
            self.assertIsNotNone(record)
            self.assertEqual(record["pid"], second.pid)
            self.assertIsNone(second.poll())
        finally:
            if second is not None and second.poll() is None:
                second.terminate()
                second.wait(timeout=8)
            if contender is not None and contender.poll() is None:
                contender.kill()
                contender.wait(timeout=3)
            if first.poll() is None:
                first.kill()
                first.wait(timeout=3)
            if orphan_pid is not None:
                try:
                    os.killpg(orphan_pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    def test_claude_retries_the_exact_session_then_stops_after_submission(self):
        calls = self.run_supervisor("claude", "example-claude-model")
        self.assertEqual(len(calls), 2)
        self.assertIn("claude-run run_test", calls[0])
        self.assertNotIn("--resume", calls[0])
        self.assertIn("--session-id 01234567-89ab-4def-8123-456789abcdef", calls[0])
        self.assertIn("--resume", calls[1])
        self.assertIn("--session-id 01234567-89ab-4def-8123-456789abcdef", calls[1])

    def test_dsh_retries_as_fresh_recovery_then_stops_after_submission(self):
        calls = self.run_supervisor("dsh", "example-dsh-model")
        self.assertEqual(len(calls), 2)
        self.assertIn("dsh-run run_test", calls[0])
        self.assertNotIn("--resume", calls[0])
        self.assertIn("--resume", calls[1])
        self.assertNotIn("--session-id", "\n".join(calls))

    def test_antigravity_retries_the_run_local_conversation(self):
        calls = self.run_supervisor(
            "antigravity", "example-agy-model", effort="high"
        )
        self.assertEqual(len(calls), 2)
        self.assertIn("antigravity-run run_test", calls[0])
        self.assertNotIn("--resume", calls[0])
        self.assertIn("--resume", calls[1])
        self.assertNotIn("--session-id", "\n".join(calls))


if __name__ == "__main__":
    unittest.main()
