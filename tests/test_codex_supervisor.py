import json
import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
SUPERVISOR = HARNESS / "lib" / "supervise_codex_run.sh"
COMMON = HARNESS / "lib" / "common.sh"
READINESS = HARNESS / "lib" / "supervisor_readiness.py"
AGENT_HARNESSES = HARNESS / "lib" / "agent_harnesses.py"
RECOVERY = HARNESS / "lib" / "train_run_recovery.py"


class SingleCodexAuthCacheTest(unittest.TestCase):
    def test_gpu_runtime_preserves_refreshed_agent_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed, cache = root / "seed", root / "cache"
            seed.mkdir()
            cache.mkdir()
            (seed / "auth.json").write_text('{"token":"old-seed"}\n')
            auth = cache / "auth.json"
            auth.write_text('{"token":"refreshed-agent"}\n')
            script = f"""
set -eo pipefail
source {COMMON!s}
set +u
ENABLE_CODEX_BIND=1
CONTAINER_CODEX_HOME={cache!s}
CONTAINER_CODEX_AUTH_ROOT={seed!s}
eval "$(container_env_prefix)"
"""
            subprocess.run(["bash", "-c", script], check=True)
            self.assertFalse(auth.is_symlink())
            self.assertEqual(auth.read_text(), '{"token":"refreshed-agent"}\n')

    def test_exports_provider_env_key_from_mounted_provider_credential(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed"
            cache = root / "cache"
            seed.mkdir()
            cache.mkdir()
            (seed / "config.toml").write_text(
                '[model_providers.custom_provider]\nenv_key = "CUSTOM_PROVIDER_API_KEY"\n',
                encoding="utf-8",
            )
            (seed / "api.key").write_text(
                "fixture-provider-key\n", encoding="utf-8"
            )
            script = f"""
set -euo pipefail
source {COMMON!s}
RUN_ID=test
CONTAINER_CODEX_HOME={cache!s}
CONTAINER_CODEX_AUTH_ROOT={seed!s}
CODEX_AUTH_PATH={seed / 'auth.json'!s}
CONTAINER_CODEX_VENDOR_PATH=/opt/codex
CONTAINER_HARNESS_RPC_ROOT=/run/rpc
CONTAINER_HARNESS_BIN=/opt/posttrain/bin
CONTAINER_CONDA_ROOT_PATH=/opt/conda
CONTAINER_CUDA_TOOLKIT_PATH=/opt/cuda
CONTAINER_VERL_CONDA_ENV_PATH=/opt/verl
CONTAINER_BASE_CONDA_ENV_PATH=/opt/base
CONTAINER_VERL_SRC_PATH=/opt/verl-src
CONTAINER_LLAMA_FACTORY_SRC_PATH=/opt/llama-src
HF_HUB_ETAG_TIMEOUT=10
HF_HUB_DOWNLOAD_TIMEOUT=10
TORCH_CUDA_ARCH_LIST=9.0
ENABLE_CODEX_BIND=1
AGENT_HF_ENDPOINT=
eval "$(container_agent_env_prefix)"
test "$CUSTOM_PROVIDER_API_KEY" = fixture-provider-key
"""
            subprocess.run(["bash", "-c", script], check=True)

    def test_replaces_read_only_seed_symlink_then_preserves_refreshed_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed"
            cache = root / "cache"
            seed.mkdir()
            cache.mkdir()
            seed_auth = seed / "auth.json"
            seed_auth.write_text('{"token":"seed"}\n', encoding="utf-8")
            cache_auth = cache / "auth.json"
            cache_auth.symlink_to(seed_auth)

            script = f"""
set -euo pipefail
source {COMMON!s}
RUN_ID=test
CONTAINER_CODEX_HOME={cache!s}
CONTAINER_CODEX_AUTH_ROOT={seed!s}
CODEX_AUTH_PATH={seed_auth!s}
CONTAINER_CODEX_VENDOR_PATH=/opt/codex
CONTAINER_HARNESS_RPC_ROOT=/run/rpc
CONTAINER_HARNESS_BIN=/opt/posttrain/bin
CONTAINER_CONDA_ROOT_PATH=/opt/conda
CONTAINER_CUDA_TOOLKIT_PATH=/opt/cuda
CONTAINER_VERL_CONDA_ENV_PATH=/opt/verl
CONTAINER_BASE_CONDA_ENV_PATH=/opt/base
CONTAINER_VERL_SRC_PATH=/opt/verl-src
CONTAINER_LLAMA_FACTORY_SRC_PATH=/opt/llama-src
HF_HUB_ETAG_TIMEOUT=10
HF_HUB_DOWNLOAD_TIMEOUT=10
TORCH_CUDA_ARCH_LIST=9.0
ENABLE_CODEX_BIND=1
AGENT_HF_ENDPOINT=
eval "$(container_agent_env_prefix)"
"""
            subprocess.run(["bash", "-c", script], check=True)
            self.assertFalse(cache_auth.is_symlink())
            self.assertEqual(cache_auth.read_text(encoding="utf-8"), '{"token":"seed"}\n')
            self.assertEqual(cache_auth.stat().st_mode & 0o777, 0o600)

            cache_auth.write_text('{"token":"refreshed"}\n', encoding="utf-8")
            subprocess.run(["bash", "-c", script], check=True)
            self.assertEqual(
                cache_auth.read_text(encoding="utf-8"),
                '{"token":"refreshed"}\n',
            )


class CodexSupervisorTest(unittest.TestCase):
    def test_permanent_failure_stops_after_configured_restart_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_harness = root / "harness"
            fake_bin = fake_harness / "bin"
            fake_lib = fake_harness / "lib"
            run_dir = root / "run"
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
                """#!/usr/bin/env python3
import sys
from pathlib import Path

run_dir = Path(sys.argv[sys.argv.index("--run-dir") + 1])
found = next(
    run_dir.glob("provenance/submissions/*.submitted_ckpt_manifest.json"),
    None,
)
raise SystemExit(0 if found else 1)
""",
                encoding="utf-8",
            )
            calls = root / "calls.txt"
            ctl = fake_bin / "posttrainctl"
            ctl.write_text(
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
            ctl.chmod(0o755)
            env = os.environ.copy()
            env.update(
                {
                    "CODEX_SUPERVISOR_RETRY_SECONDS": "0",
                    "CODEX_SUPERVISOR_MAX_RESTARTS": "2",
                    "FAKE_CALLS": str(calls),
                    "FAKE_RUN": str(run_dir),
                }
            )

            result = subprocess.run(
                [
                    "bash",
                    str(SUPERVISOR),
                    str(fake_harness),
                    "run_limited",
                    str(run_dir),
                    "workspace/task_prompt.md",
                    "example-codex-model",
                    "high",
                    "0",
                    "tmux-limited",
                    "0123456789abcdef0123456789abcdef",
                    "a" * 64,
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
            self.assertEqual(failure["harness"], "codex")
            self.assertEqual(failure["attempts"], 3)
            self.assertEqual(failure["max_restarts"], 2)
            self.assertEqual(failure["exit_code"], 9)
            self.assertEqual(failure["reason"], "restart_limit_exhausted")

    def test_publishes_ready_after_lock_and_removes_it_on_exit(self):
        self.assertTrue(READINESS.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_harness = root / "harness"
            fake_bin = fake_harness / "bin"
            fake_lib = fake_harness / "lib"
            run_dir = root / "run"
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
                "#!/usr/bin/env python3\nraise SystemExit(1)\n",
                encoding="utf-8",
            )
            ctl = fake_bin / "posttrainctl"
            ctl.write_text(
                "#!/usr/bin/env bash\nexec sleep 30\n", encoding="utf-8"
            )
            ctl.chmod(0o755)
            process = subprocess.Popen(
                [
                    "bash",
                    str(SUPERVISOR),
                    str(fake_harness),
                    "run_ready",
                    str(run_dir),
                    "workspace/task_prompt.md",
                    "example-codex-model",
                    "high",
                    "0",
                    "tmux-ready",
                    "0123456789abcdef0123456789abcdef",
                    "a" * 64,
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            ready = run_dir / "provenance/codex_supervisor/ready.json"
            try:
                deadline = time.monotonic() + 3
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(ready.is_file())
                record = json.loads(ready.read_text(encoding="utf-8"))
                self.assertEqual(record["pid"], process.pid)
                self.assertEqual(record["harness"], "codex")
                self.assertTrue(
                    (run_dir / ".locks/codex-supervisor.lock").is_file()
                )
            finally:
                if process.poll() is None:
                    process.terminate()
                process.communicate(timeout=8)
            self.assertFalse(ready.exists())

    def test_reacquires_lock_after_supervisor_is_killed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_harness = root / "harness"
            fake_bin = fake_harness / "bin"
            fake_lib = fake_harness / "lib"
            run_dir = root / "run"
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
                "#!/usr/bin/env python3\nraise SystemExit(1)\n",
                encoding="utf-8",
            )
            child_pid_file = root / "child.pid"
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
                        "run_test",
                        str(run_dir),
                        "workspace/task_prompt.md",
                        "test-model",
                        "high",
                        "1",
                        "test-tmux",
                        "0123456789abcdef0123456789abcdef",
                        "a" * 64,
                    ],
                    env=env,
                    start_new_session=True,
                )

            ready = run_dir / "provenance/codex_supervisor/ready.json"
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

    def test_restarts_with_resume_and_stops_after_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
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
            fake_harness_link = root / "harness-link"
            fake_harness_link.symlink_to(fake_harness, target_is_directory=True)
            (run_dir / "workspace").mkdir(parents=True)
            (run_dir / "workspace" / "task_prompt.md").write_text(
                "# Task\n", encoding="utf-8"
            )
            calls = root / "calls.txt"
            fake_ctl = fake_bin / "posttrainctl"
            fake_ctl.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
case "$0" in
  "$FAKE_EXPECTED_HARNESS"/*) ;;
  *)
    mkdir -p "$FAKE_RUN/provenance/submissions"
    printf '{}\\n' > "$FAKE_RUN/provenance/submissions/final.submitted_ckpt_manifest.json"
    exit 8
    ;;
esac
[ -z "${RUN_ROOT+x}" ] || exit 12
[ -z "${POSTTRAIN_ROOT+x}" ] || exit 13
[ -z "${POSTTRAINCTL_SCRIPT_SNAPSHOT+x}" ] || exit 14
[ -z "${POSTTRAINCTL_PRESERVED_STDIN+x}" ] || exit 15
[ -z "${POSTTRAINCTL_ENVIRONMENT_DIR+x}" ] || exit 16
[ "$POSTTRAIN_CONFIG" = "$FAKE_EXPECTED_HARNESS/config.local.sh" ] || exit 17
printf '%s\\n' "$*" >> "$FAKE_CALLS"
count="$(wc -l < "$FAKE_CALLS")"
if [ "$count" -eq 1 ]; then
  mkdir -p "$FAKE_RUN/cache/codex_home/sessions"
  printf '{}\\n' > "$FAKE_RUN/cache/codex_home/sessions/session.jsonl"
  exit 9
fi
mkdir -p "$FAKE_RUN/provenance/submissions"
printf '{}\\n' > "$FAKE_RUN/provenance/submissions/final.submitted_ckpt_manifest.json"
""",
                encoding="utf-8",
            )
            fake_ctl.chmod(0o755)
            fake_validator = fake_lib / "validate_submission.py"
            fake_validator.write_text(
                """#!/usr/bin/env python3
import sys
from pathlib import Path

run_dir = Path(sys.argv[sys.argv.index("--run-dir") + 1])
manifests = run_dir.glob(
    "provenance/submissions/*.submitted_ckpt_manifest.json"
)
raise SystemExit(0 if next(manifests, None) else 1)
""",
                encoding="utf-8",
            )
            fake_validator.chmod(0o755)
            env = os.environ.copy()
            env.update(
                {
                    "CODEX_SUPERVISOR_RETRY_SECONDS": "0",
                    "FAKE_CALLS": str(calls),
                    "FAKE_EXPECTED_HARNESS": str(fake_harness),
                    "FAKE_RUN": str(run_dir),
                    "RUN_ROOT": str(root / "archived/runs"),
                    "POSTTRAIN_ROOT": str(root / "archived/system"),
                    "POSTTRAINCTL_SCRIPT_SNAPSHOT": "1",
                    "POSTTRAINCTL_PRESERVED_STDIN": "1",
                    "POSTTRAINCTL_ENVIRONMENT_DIR": str(root / "archived/harness"),
                }
            )

            subprocess.run(
                [
                    "bash",
                    str(SUPERVISOR),
                    str(fake_harness_link),
                    "run_test",
                    str(run_dir),
                    "workspace/task_prompt.md",
                    "test-model",
                    "high",
                    "0",
                    "test-tmux",
                    "0123456789abcdef0123456789abcdef",
                    "a" * 64,
                ],
                env=env,
                check=True,
            )

            invocations = calls.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(invocations), 2)
            self.assertNotIn("--resume", invocations[0])
            self.assertNotIn("--prompt", invocations[0])
            self.assertIn("--resume", invocations[1])
            self.assertNotIn("--prompt", invocations[1])
            self.assertIn("--model test-model", invocations[1])
            self.assertIn("--reasoning-effort high", invocations[1])
            self.assertIn(
                "--launch-token 0123456789abcdef0123456789abcdef",
                invocations[1],
            )
            supervisor_log = (
                run_dir / "logs" / "codex_supervisor.log"
            ).read_text(encoding="utf-8")
            self.assertIn(
                "launch_token=0123456789abcdef0123456789abcdef "
                f"prompt_sha256={'a' * 64} model=test-model effort=high",
                supervisor_log,
            )
            self.assertFalse((run_dir / "tmp" / "codex_supervisor.pid").exists())
            self.assertTrue((run_dir / ".locks" / "codex-supervisor.lock").is_file())


if __name__ == "__main__":
    unittest.main()
