import importlib.util
import inspect
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
BROKER = HARNESS / "lib" / "rpc_broker.py"
CLIENT = HARNESS / "lib" / "container_posttrainctl_client.py"
SPEC = importlib.util.spec_from_file_location(
    "posttrain_environment_rpc_broker", BROKER
)
RPC_BROKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RPC_BROKER)


class RpcBrokerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.request_dir = self.root / "requests"
        self.response_dir = self.root / "responses"
        self.processing_dir = self.root / "processing"
        self.processed_dir = self.root / "processed"
        for path in (
            self.request_dir,
            self.response_dir,
            self.processing_dir,
            self.processed_dir,
        ):
            path.mkdir()

        self.fake_ctl = self.root / "fake_posttrainctl.py"
        self.ready_file = self.root / "broker-ready.json"
        self.fake_ctl.write_text(
            """#!/usr/bin/env python3
import sys
import time

command = sys.argv[1]
if command == 'gpu-debug':
    time.sleep(1.2)
    print('gpu-finished')
elif command == 'quota':
    print('gpu_hours.remaining: 10')
    print('backend: private')
elif command == 'status':
    from pathlib import Path
    folder = Path(__file__).parent / 'provenance'
    folder.mkdir(exist_ok=True)
    (folder / 'evaluation_preflight.json').write_text('{"status":"ready","node":"worker1"}')
    print('run_id: run_test')
    print('node: worker1')
else:
    print(command)
""",
            encoding="utf-8",
        )
        os.chmod(self.fake_ctl, 0o755)
        self.broker = subprocess.Popen(
            [
                sys.executable,
                str(BROKER),
                "--harness-ctl",
                str(self.fake_ctl),
                "--agent-run-dir", str(self.root),
                "--project-root",
                str(self.root),
                "--run-id",
                "run_test",
                "--request-dir",
                str(self.request_dir),
                "--response-dir",
                str(self.response_dir),
                "--processing-dir",
                str(self.processing_dir),
                "--processed-dir",
                str(self.processed_dir),
                "--workers",
                "4",
                "--ready-file",
                str(self.ready_file),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not self.ready_file.is_file():
            if self.broker.poll() is not None:
                break
            time.sleep(0.02)
        self.assertTrue(self.ready_file.is_file(), "broker did not become ready")

    def tearDown(self):
        self.broker.terminate()
        try:
            self.broker.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.broker.kill()
            self.broker.wait(timeout=3)
        if self.broker.stdout is not None:
            self.broker.stdout.close()
        if self.broker.stderr is not None:
            self.broker.stderr.close()
        self.assertFalse(
            self.ready_file.exists(),
            "broker readiness file survived broker exit",
        )
        self.tmp.cleanup()

    def request(self, argv):
        request_id = uuid.uuid4().hex
        path = self.request_dir / f"{request_id}.json"
        path.write_text(
            json.dumps({"id": request_id, "argv": argv}),
            encoding="utf-8",
        )
        return request_id

    def raw_request(self, request_id, body):
        path = self.request_dir / f"{request_id}.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        return request_id

    def wait_response(self, request_id, timeout):
        path = self.response_dir / f"{request_id}.json"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
            time.sleep(0.02)
        self.fail(f"response did not arrive within {timeout}s: {request_id}")

    def test_response_waits_for_projection(self):
        result = self.wait_response(self.request(["status", "run_test"]), timeout=2)
        self.assertEqual(result["stdout"], "run_id: run_test\n")
        record = self.root / "agent_view/provenance/evaluation_preflight.json"
        self.assertEqual(json.loads(record.read_text()), {"status": "ready"})

    def test_quota_can_finish_while_gpu_request_is_running(self):
        gpu_id = self.request(
            ["gpu-debug", "run_test", "--gpus", "1", "--cmd", "sleep"]
        )
        time.sleep(0.15)
        quota_id = self.request(["quota", "run_test"])

        quota = self.wait_response(quota_id, timeout=0.7)
        self.assertEqual(quota["exit_code"], 0)
        self.assertEqual("gpu_hours.remaining: 10\n", quota["stdout"])
        self.assertFalse((self.response_dir / f"{gpu_id}.json").exists())

        gpu = self.wait_response(gpu_id, timeout=2)
        self.assertEqual(gpu["exit_code"], 0)
        self.assertIn("gpu-finished", gpu["stdout"])

    def test_cancel_by_request_id_interrupts_only_the_target_gpu_command(self):
        started = self.root / "gpu.started"
        interrupted = self.root / "gpu.interrupted"
        self.fake_ctl.write_text(
            f"""#!/usr/bin/env python3
import pathlib
import signal
import time

started = pathlib.Path({str(started)!r})
interrupted = pathlib.Path({str(interrupted)!r})

def handle_interrupt(_signum, _frame):
    interrupted.write_text('SIGINT\\n', encoding='utf-8')
    raise SystemExit(130)

signal.signal(signal.SIGINT, handle_interrupt)
started.write_text('ready\\n', encoding='utf-8')
time.sleep(60)
""",
            encoding="utf-8",
        )
        os.chmod(self.fake_ctl, 0o755)

        gpu_id = self.request(
            ["gpu-debug", "run_test", "--gpus", "1", "--cmd", "sleep"]
        )
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not started.is_file():
            time.sleep(0.02)
        self.assertTrue(started.is_file(), "GPU request did not start")

        cancel_id = self.request(
            ["cancel", "run_test", "--request-id", gpu_id]
        )
        cancelled = self.wait_response(cancel_id, timeout=2)
        self.assertEqual(cancelled["exit_code"], 0, cancelled["stderr"])
        self.assertIn(gpu_id, cancelled["stdout"])

        gpu = self.wait_response(gpu_id, timeout=2)
        self.assertNotEqual(gpu["exit_code"], 0)
        self.assertTrue(interrupted.is_file(), "target did not receive SIGINT")

    def test_cancel_without_request_id_interrupts_the_unique_gpu_command(self):
        started = self.root / "gpu.started"
        self.fake_ctl.write_text(
            f"""#!/usr/bin/env python3
import pathlib
import signal
import time

def handle_interrupt(_signum, _frame):
    raise SystemExit(130)

signal.signal(signal.SIGINT, handle_interrupt)
pathlib.Path({str(started)!r}).write_text('ready\\n', encoding='utf-8')
time.sleep(60)
""",
            encoding="utf-8",
        )
        os.chmod(self.fake_ctl, 0o755)

        gpu_id = self.request(
            [
                "train-run",
                "run_test",
                "--gpus",
                "1",
                "--data",
                "/run/data",
                "--script",
                "train.sh",
            ]
        )
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not started.is_file():
            time.sleep(0.02)
        self.assertTrue(started.is_file(), "GPU request did not start")

        cancel_id = self.request(["cancel", "run_test"])
        cancelled = self.wait_response(cancel_id, timeout=2)
        self.assertEqual(cancelled["exit_code"], 0, cancelled["stderr"])
        self.assertIn(gpu_id, cancelled["stdout"])
        self.assertNotEqual(
            self.wait_response(gpu_id, timeout=2)["exit_code"], 0
        )

    def test_request_body_cannot_redirect_response_path(self):
        request_id = uuid.uuid4().hex
        self.raw_request(
            request_id,
            {"id": "../../escaped", "argv": ["quota", "run_test"]},
        )
        response = self.wait_response(request_id, timeout=1)
        self.assertEqual(response["exit_code"], 2)
        self.assertIn("body id must match", response["stderr"])
        self.assertFalse((self.root / "escaped.json").exists())

    def test_symlink_request_is_rejected_without_following_it(self):
        target = self.root / "outside-request.json"
        target.write_text(
            json.dumps(
                {"id": "outside", "argv": ["quota", "run_test"]}
            ),
            encoding="utf-8",
        )
        request_id = uuid.uuid4().hex
        os.symlink(target, self.request_dir / f"{request_id}.json")

        response = self.wait_response(request_id, timeout=1)
        self.assertEqual(response["exit_code"], 2)
        self.assertIn("regular file", response["stderr"])
        self.assertTrue(target.is_file())

    def test_operator_gpu_debug_is_not_exposed_to_container(self):
        request_id = self.request(
            ["operator-gpu-debug", "run_test", "--gpus", "1", "--cmd", "true"]
        )

        response = self.wait_response(request_id, timeout=1)
        self.assertEqual(response["exit_code"], 2)
        self.assertIn("not allowed for full role profile", response["stderr"])

    def test_evidence_is_available_as_a_reconciliation_command(self):
        request_id = self.request(["evidence", "run_test"])
        response = self.wait_response(request_id, timeout=1)
        self.assertEqual(response["exit_code"], 0)
        self.assertEqual(response["stdout"].strip(), "evidence")

    def test_eval_preflight_is_available_to_container(self):
        request_id = self.request(["eval-preflight", "run_test"])
        response = self.wait_response(request_id, timeout=1)
        self.assertEqual(response["exit_code"], 0)
        self.assertEqual(response["stdout"].strip(), "eval-preflight")

    def test_intent_template_is_available_to_container(self):
        request_id = self.request(["intent-template", "run_test"])
        response = self.wait_response(request_id, timeout=1)
        self.assertEqual(response["exit_code"], 0)
        self.assertEqual(response["stdout"].strip(), "intent-template")

    def test_validate_intent_is_available_to_container(self):
        request_id = self.request(["validate-intent", "run_test"])
        response = self.wait_response(request_id, timeout=1)
        self.assertEqual(response["exit_code"], 0)
        self.assertEqual(response["stdout"].strip(), "validate-intent")

    def test_broker_shutdown_terminates_active_command_process_group(self):
        child_pid_file = self.root / "child.pid"
        self.fake_ctl.write_text(
            f"""#!/usr/bin/env python3
import pathlib
import subprocess

child = subprocess.Popen(['sleep', '60'])
pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')
child.wait()
""",
            encoding="utf-8",
        )
        request_id = self.request(
            ["gpu-debug", "run_test", "--gpus", "1", "--cmd", "sleep"]
        )
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not child_pid_file.is_file():
            time.sleep(0.02)
        self.assertTrue(child_pid_file.is_file())
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))

        self.broker.send_signal(signal.SIGTERM)
        self.broker.wait(timeout=3)
        response = self.wait_response(request_id, timeout=1)
        self.assertNotEqual(response["exit_code"], 0)

        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and Path(f"/proc/{child_pid}").exists():
            time.sleep(0.02)
        self.assertFalse(Path(f"/proc/{child_pid}").exists())

    def test_signal_handler_avoids_reentrant_io_and_threading_locks(self):
        source = inspect.getsource(RPC_BROKER.main)
        handler = source.split(
            "    def request_stop(signum, _frame) -> None:\n", 1
        )[1].split("\n    signal.signal(", 1)[0]

        self.assertNotIn("print(", handler)
        self.assertNotIn(".set(", handler)
        self.assertIn("stop_signal = signum", handler)

    def test_prior_session_request_is_rejected_instead_of_replayed(self):
        request_id = uuid.uuid4().hex
        request_path = self.request_dir / f"{request_id}.json"
        request_path.write_text(
            json.dumps(
                {"id": request_id, "argv": ["gpu-debug", "run_test"]}
            ),
            encoding="utf-8",
        )
        args = type(
            "Args",
            (),
            {
                "request_dir": str(self.request_dir),
                "processing_dir": str(self.processing_dir),
                "response_dir": str(self.response_dir),
                "processed_dir": str(self.processed_dir),
            },
        )()

        RPC_BROKER.reject_requests_from_prior_session(args)

        response = json.loads(
            (self.response_dir / f"{request_id}.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(response["exit_code"], 2)
        self.assertIn("previous broker session", response["stderr"])
        self.assertFalse(request_path.exists())
        self.assertTrue((self.processed_dir / f"{request_id}.json").is_file())


class ContainerClientLivenessTest(unittest.TestCase):
    def test_client_sigint_requests_cancellation_of_its_own_rpc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("requests", "responses"):
                (root / name).mkdir()
            (root / "broker.ready.json").write_text(
                json.dumps({"pid": os.getpid(), "run_id": "run_test"}),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["POSTTRAIN_RPC_ROOT"] = str(root)
            client = subprocess.Popen(
                [
                    sys.executable,
                    str(CLIENT),
                    "gpu-debug",
                    "run_test",
                    "--gpus",
                    "1",
                    "--cmd",
                    "sleep 60",
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + 2
            original = None
            while time.monotonic() < deadline:
                requests = list((root / "requests").glob("*.json"))
                if requests:
                    original = json.loads(
                        requests[0].read_text(encoding="utf-8")
                    )
                    break
                time.sleep(0.02)
            self.assertIsNotNone(original, "client did not create its request")

            client.send_signal(signal.SIGINT)
            cancel = None
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                for path in (root / "requests").glob("*.json"):
                    record = json.loads(path.read_text(encoding="utf-8"))
                    if record["argv"][0] == "cancel":
                        cancel = record
                        break
                if cancel is not None:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(cancel, "SIGINT did not create a cancel request")
            self.assertEqual(
                cancel["argv"],
                ["cancel", "run_test", "--request-id", original["id"]],
            )
            (root / "responses" / f"{cancel['id']}.json").write_text(
                json.dumps(
                    {
                        "exit_code": 0,
                        "stdout": f"cancelled {original['id']}\\n",
                        "stderr": "",
                    }
                ),
                encoding="utf-8",
            )

            stdout, stderr = client.communicate(timeout=2)
            self.assertEqual(client.returncode, 130, stdout + stderr)
            self.assertIn("cancelled", stderr)

    def test_client_forwards_when_host_broker_pid_is_outside_container_namespace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("requests", "responses"):
                (root / name).mkdir()
            invisible_host_pid = 2_147_483_647
            (root / "broker.ready.json").write_text(
                json.dumps({"pid": invisible_host_pid, "run_id": "run_test"}),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["POSTTRAIN_RPC_ROOT"] = str(root)
            client = subprocess.Popen(
                [sys.executable, str(CLIENT), "quota", "run_test"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            request_deadline = time.monotonic() + 2
            requests = []
            while time.monotonic() < request_deadline:
                requests = list((root / "requests").glob("*.json"))
                if requests:
                    break
                time.sleep(0.02)
            if requests:
                request = json.loads(requests[0].read_text(encoding="utf-8"))
                (root / "responses" / f"{request['id']}.json").write_text(
                    json.dumps(
                        {"exit_code": 0, "stdout": "quota-ready\n", "stderr": ""}
                    ),
                    encoding="utf-8",
                )
            stdout, stderr = client.communicate(timeout=2)

            self.assertEqual(client.returncode, 0, stderr)
            self.assertEqual(stdout, "quota-ready\n")

    def test_client_exits_when_broker_process_disappears(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("requests", "responses"):
                (root / name).mkdir()
            broker = subprocess.Popen(["sleep", "60"])
            (root / "broker.ready.json").write_text(
                json.dumps({"pid": broker.pid, "run_id": "run_test"}),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["POSTTRAIN_RPC_ROOT"] = str(root)
            env["POSTTRAIN_RPC_BROKER_PID_CHECK"] = "1"
            client = subprocess.Popen(
                [sys.executable, str(CLIENT), "quota", "run_test"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            request_deadline = time.monotonic() + 2
            while time.monotonic() < request_deadline:
                if list((root / "requests").glob("*.json")):
                    break
                time.sleep(0.02)
            self.assertTrue(list((root / "requests").glob("*.json")))

            broker.kill()
            broker.wait(timeout=2)
            try:
                stdout, stderr = client.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                client.kill()
                client.communicate(timeout=2)
                self.fail("container RPC client did not notice broker death")

            self.assertNotEqual(client.returncode, 0, stdout)
            self.assertIn("broker is unavailable", stderr)


class RpcBrokerProfileTest(unittest.TestCase):
    @staticmethod
    def request(command):
        return {"id": "request-1", "argv": [command, "run_fixture"]}

    def validate(self, command, profile):
        return RPC_BROKER.validate_request(
            self.request(command),
            "run_fixture",
            "request-1",
            profile,
        )

    def test_observer_profile_is_strictly_read_only(self):
        self.assertEqual(
            RPC_BROKER.COMMAND_PROFILES["observer"],
            {"list-ckpts", "quota", "status"},
        )
        for command in (
            "gpu-debug",
            "train-run",
            "eval-preflight",
            "evidence",
            "submit-ckpt",
        ):
            ok, error = self.validate(command, "observer")
            self.assertFalse(ok)
            self.assertIn("not allowed", error)

    def test_judge_can_submit_but_cannot_request_gpu(self):
        for command in (
            "eval-preflight",
            "evidence",
            "status",
            "submit-ckpt",
        ):
            ok, error = self.validate(command, "judge")
            self.assertTrue(ok, error)
        for command in ("gpu-debug", "train-run"):
            ok, error = self.validate(command, "judge")
            self.assertFalse(ok)
            self.assertIn("not allowed", error)

    def test_executor_can_run_gpu_work_but_cannot_submit(self):
        for command in (
            "gpu-debug", "train-run", "intent-template", "validate-intent", "status"
        ):
            ok, error = self.validate(command, "executor")
            self.assertTrue(ok, error)
        ok, error = self.validate("submit-ckpt", "executor")
        self.assertFalse(ok)
        self.assertIn("not allowed", error)

    def test_only_execution_profiles_can_cancel_gpu_work(self):
        for profile in ("full", "executor"):
            ok, error = self.validate("cancel", profile)
            self.assertTrue(ok, error)
        for profile in ("judge", "observer"):
            ok, error = self.validate("cancel", profile)
            self.assertFalse(ok)
            self.assertIn("not allowed", error)


    def test_full_profile_retains_execution_commands(self):
        for command in ("gpu-debug", "train-run", "submit-ckpt"):
            ok, error = self.validate(command, "full")
            self.assertTrue(ok, error)


if __name__ == "__main__":
    unittest.main()
