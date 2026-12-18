import importlib.util
import json
import os
import subprocess
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("docker_backend", Path(__file__).resolve().parents[1] / "lib/docker_backend.py")
backend = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(backend)


class DockerBackendTest(unittest.TestCase):
    def test_docker_nanosecond_timestamp(self):
        self.assertEqual(backend.docker_timestamp("2026-11-20T15:55:40.771729445Z"),
                         backend.docker_timestamp("2026-11-20T15:55:40.771729Z"))

    def test_missing_object_error_is_case_insensitive(self):
        for message in ["Error: No such object: test", "error: no such object: test"]:
            result = subprocess.CompletedProcess([], 1, stdout="[]", stderr=message)
            with patch.object(backend.subprocess, "run", return_value=result):
                self.assertIsNone(backend.inspect("test"))

    def test_run_id_cannot_escape_operator_root(self):
        with patch.dict(os.environ, POSTTRAIN_DOCKER_RUN_ROOT="/tmp/operator"):
            for value in ["../other", "/tmp/other", "a/b", "", "a\nb"]:
                with self.assertRaises(ValueError):
                    backend.run_path(value)

    def test_execution_defaults_do_not_grant_host_privileges(self):
        args = backend.base_args("test", "image", "run", "none", {"cpus": 1, "memory": "1g"})
        self.assertIn("--read-only", args)
        self.assertIn("--cap-drop=ALL", args)
        self.assertEqual(args[args.index("--network") + 1], "none")
        self.assertNotIn("--privileged", args)
        self.assertNotIn("/var/run/docker.sock", str(args))

    def test_snapshot_mutation_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "file").write_text("modified")
            (root / "manifest").write_text(json.dumps({"files": [{"path": "file", "sha256": "0" * 64}]}))
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                backend.verify_snapshot(root, root / "manifest")

    def test_gpu_in_reset_state_is_rejected_before_mounting(self):
        with patch.object(backend, "call", return_value="GPU-uuid, [GPU requires reset]"):
            with self.assertRaisesRegex(RuntimeError, "healthy"):
                backend.gpu_args(4)

    def test_active_reservation_survives_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backend.write(root / "docker_config.json", {"budget_seconds": 30})
            backend.write(root / "provenance/docker_jobs/a/state.json", {"status": "reserved", "id": "a"})
            backend.write(root / "provenance/docker_jobs/b/state.json", {"status": "finished", "gpu_seconds": 12})
            backend.write(root / "provenance/docker_jobs/c/state.json", {"status": "rejected", "gpu_seconds": 0})
            report = backend.quota(root)
            self.assertEqual(report["remaining_gpu_seconds"], 18)
            self.assertEqual(len(report["active"]), 1)

    def test_missing_container_does_not_silently_release_reservation(self):
        with patch.object(backend, "inspect", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "refusing to release"):
                backend.finish(Path("/operator/run"), {"container": "lost"})

    def test_exhausted_budget_cannot_create_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backend.write(root / "docker_config.json", {"gpu": 7, "budget_seconds": 1, "timeout_seconds": 10})
            backend.write(root / "provenance/docker_jobs/a/state.json", {"status": "finished", "gpu_seconds": 2})
            with patch.object(backend, "gpu_lock_path", return_value=root / "gpu.lock"), patch.object(backend, "call") as call:
                with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
                    backend.train(root, SimpleNamespace(gpus=1))
                call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
