import asyncio
import hashlib
import json
import os
from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest

from integrations.harbor.environment import PostTrainEnvironment
from integrations.harbor.verifier import _submission_digest
from lib.agent_view import AgentView


class AgentViewTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run = Path(folder.name).resolve()
        self.source = self.run / "provenance"
        self.source.mkdir()
        self.view = AgentView(self.run)

    def write(self, name, data):
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return path

    def test_identical_context_across_sites(self):
        self.write("../task_config.json", {"resource_policy": {"max_gpu_hours": 32, "node": "private"}})
        for backend, runtime in (("local", "docker"), ("slurm", "singularity"), ("holder", "singularity")):
            config = {"run_id": "r", "resource_backend": backend, "container_runtime": runtime,
                      "site_path": "/private", "unknown": 123, "allocation_node": "worker1"}
            original = self.write("run_config.json", config)
            self.write("run_evidence.json", {"observed_facts": {"resource_usage": {
                "slurm_job_id": 123, "gpu_hours": 1, "physical_gpu": 2, "api_key": "private"}}})
            view = AgentView(self.run)
            view.refresh()
            self.assertEqual(json.loads(original.read_text()), config)
            self.assertEqual(json.loads((view.dest / original.name).read_text()), {"run_id": "r", "max_gpu_hours": 32})
            facts = json.loads((view.dest / "run_evidence.json").read_text())
            self.assertEqual(facts["observed_facts"]["resource_usage"], {"gpu_hours": 1})
            self.assertEqual(view.text("worker1"), "[worker]")

    def test_conda_alias_preserves_installed_hook(self):
        root = self.run / "local"
        hook = root / "etc/profile.d/conda.sh"
        hook.parent.mkdir(parents=True)
        hook.write_text(f"export CONDA_EXE={root}/bin/conda\n")
        with patch.dict(os.environ, CONDA_ROOT_PATH=str(root), CONTAINER_CONDA_ROOT_PATH="/opt/conda"):
            view = AgentView(self.run)
        script = (view.root / "conda.sh").read_text()
        self.assertIn("/opt/conda/bin/conda", script)
        self.assertIn("-m conda", script)
        self.assertNotIn(str(root), script)
        self.assertIn(str(root), hook.read_text())

    def test_active_quota(self):
        status = self.view.response("quota", "active: lease op=eval-tau node=worker charged_gpus=1\n"
                                    "orphan Tau step: owner_host=worker pgid=23")
        self.assertIn("op=eval-tau charged_gpus=1", status)
        self.assertIn("cancel", status)
        self.assertNotIn("worker", status)

    def test_commands(self):
        status = self.view.response("status", "gpu_status: idle\nnode: host\ngpu_hours.used: 2\n")
        self.assertEqual(status, "gpu_status: idle\ngpu_hours.used: 2\n")
        quota = {"active": [{"op": "train-run", "owner_host": "host"}], "extra": "host", "max_gpus": 1}
        self.assertEqual(json.loads(self.view.response("quota", json.dumps(quota))),
                         {"active": [{"op": "train-run"}], "max_gpus": 1})
        self.assertEqual(self.view.text(f"{self.run}/data"), "/run/data")
        self.assertEqual(self.view.text(f"{self.run}-other"), f"{self.run}-other")
        self.assertNotIn("host", self.view.text("physical GPU 3 on host is reserved by another run; waiting"))

    def test_prompt_allowlist_and_invalid_records(self):
        prompt = self.write("agent_prompts/agent/start.md", {"task": "test"})
        self.write("train_runs/t/private_manifest.json", {"files": ["sensitive"]})
        state = self.write("evaluation_preflight.json", {"status": "ok"})
        (self.source / "base_model_manifest.json").symlink_to(state)
        self.view.refresh()
        self.assertEqual((self.view.dest / "agent_prompts/agent/start.md").read_bytes(), prompt.read_bytes())
        self.assertTrue((self.view.dest / state.name).is_file())
        prompt.unlink()
        state.write_text("{")
        self.view.refresh()
        self.assertFalse(any(p.is_file() for p in self.view.dest.rglob("*")))

    def test_training_log_flush_and_restart(self):
        log = self.run / "logs/train_runs/t/stdout.log"
        log.parent.mkdir(parents=True)
        log.write_text(f"{self.run}/data\npartial")
        (log.parent / "broker.log").write_text("private")
        dst = self.view.root / log.relative_to(self.run)
        self.view.refresh()
        self.assertEqual(dst.read_text(), "/run/data\n")
        self.assertFalse((dst.parent / "broker.log").exists())
        with log.open("a") as f:
            f.write(" line\nend")
        self.write("train_runs/t/train_run_manifest.json", {"exit_code": 0})
        self.view.refresh()
        self.assertEqual(dst.read_text(), "/run/data\npartial line\nend")
        log.unlink()
        AgentView(self.run).refresh()
        self.assertFalse(dst.exists())

    def test_harbor_binding_and_revocation(self):
        name = "submissions/t.submitted_ckpt_manifest.json"
        raw = self.write(name, {"submitted_path": str(self.run / "checkpoints"), "files": [], "node": "private"})
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        self.view.refresh()
        public = self.view.dest / name
        self.assertEqual(_submission_digest(public, projected=True), digest)
        public.write_text("{}")
        self.assertIsNone(_submission_digest(public, projected=True))
        self.assertEqual(_submission_digest(raw, projected=False), digest)
        raw.unlink()
        self.view.refresh()
        self.assertFalse(public.with_suffix(".binding").exists())

    def test_harbor_reference_download(self):
        self.write("../references/payload_mounts.json", {"mounts": [{"source": "/private", "target": "references/x"}]})
        view = AgentView(self.run)
        self.assertEqual(view.text("/private/file"), "/run/references/x/file")
        env = object.__new__(PostTrainEnvironment)
        env.run_dir = self.run
        dst = self.run / "download"
        asyncio.run(env.download_dir("/run/references", dst))
        self.assertEqual(json.loads((dst / "payload_mounts.json").read_text()), {"mounts": [{"target": "references/x"}]})
        with self.assertRaises(PermissionError):
            env._resolve_container_path("/run/provenance/file", writable=True)

    def test_reject_link_in_view(self):
        (self.view.dest / "submissions").symlink_to(self.source)
        with self.assertRaises(ValueError):
            self.view.refresh()
