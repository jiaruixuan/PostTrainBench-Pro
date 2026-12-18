import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
READINESS = HARNESS / "lib" / "supervisor_readiness.py"


class SupervisorReadinessTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(READINESS.is_file(), "Supervisor readiness helper is missing")
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ready = self.root / "ready.json"
        self.fake_bin = self.root / "bin"
        self.fake_bin.mkdir()
        tmux = self.fake_bin / "tmux"
        tmux.write_text(
            "#!/usr/bin/env bash\n"
            "[ \"$1\" = -L ] && [ \"$2\" = expected-tmux ] && "
            "[ \"$3\" = has-session ] && [ \"$5\" = expected-tmux ]\n",
            encoding="utf-8",
        )
        tmux.chmod(0o755)
        self.env = os.environ.copy()
        self.env["PATH"] = f"{self.fake_bin}:{self.env['PATH']}"
        self.owner = subprocess.Popen(["sleep", "30"])

    def tearDown(self):
        if self.owner.poll() is None:
            self.owner.terminate()
            self.owner.wait(timeout=5)
        self.temp.cleanup()

    def identity_args(self):
        return [
            "--path",
            str(self.ready),
            "--run-id",
            "run-ready",
            "--harness",
            "codex",
            "--tmux-name",
            "expected-tmux",
            "--launch-token",
            "0123456789abcdef0123456789abcdef",
            "--prompt-sha256",
            "a" * 64,
            "--model",
            "example-codex-model",
            "--reasoning-effort",
            "high",
        ]

    def publish(self):
        subprocess.run(
            [
                sys.executable,
                str(READINESS),
                "publish",
                *self.identity_args(),
                "--pid",
                str(self.owner.pid),
            ],
            check=True,
        )

    def wait(self):
        return subprocess.run(
            [
                sys.executable,
                str(READINESS),
                "wait",
                *self.identity_args(),
                "--timeout-seconds",
                "0.3",
                "--poll-seconds",
                "0.02",
            ],
            env=self.env,
            text=True,
            capture_output=True,
        )

    def test_exact_live_ready_record_is_accepted(self):
        self.publish()

        result = self.wait()

        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads(self.ready.read_text(encoding="utf-8"))
        self.assertEqual(record["pid"], self.owner.pid)
        self.assertEqual(record["harness"], "codex")

    def test_wrong_ready_record_is_rejected(self):
        self.publish()
        record = json.loads(self.ready.read_text(encoding="utf-8"))
        record["prompt_sha256"] = "b" * 64
        self.ready.write_text(json.dumps(record) + "\n", encoding="utf-8")

        result = self.wait()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ready record mismatch: prompt_sha256", result.stderr)

    def test_dead_supervisor_pid_is_rejected(self):
        self.publish()
        self.owner.terminate()
        self.owner.wait(timeout=5)

        result = self.wait()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("supervisor pid is not alive", result.stderr)

    def test_antigravity_is_a_supported_harness_identity(self):
        args = self.identity_args()
        args[args.index("codex")] = "antigravity"
        args[args.index("example-codex-model")] = "example-agy-model"
        args[args.index("high")] = "high"

        result = subprocess.run(
            [
                sys.executable,
                str(READINESS),
                "publish",
                *args,
                "--pid",
                str(self.owner.pid),
            ],
            text=True,
            capture_output=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads(self.ready.read_text(encoding="utf-8"))
        self.assertEqual(record["harness"], "antigravity")


if __name__ == "__main__":
    unittest.main()
