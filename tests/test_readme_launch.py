"""Exercise the published Math launch examples without starting an agent."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CTL = ROOT / "bin/posttrainctl"
GUIDE = (ROOT / "docs/quickstart.md").read_text(encoding="utf-8")
SITE = next(block for block in GUIDE.split("```bash\n") if block.startswith("#!/usr/bin/env bash")).split("```")[0]
RUN = next(block for block in GUIDE.split("```bash\n") if block.startswith('DOMAIN="math"')).split("```")[0]


class ReadmeLaunchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "config.local.sh"
        self.config.write_text(SITE)
        self.env = dict(PATH=os.environ["PATH"], HOME=tmp.name, PT_CONFIG=str(self.config),
                        PT_RUNS=str(self.root / "runs"), PT_MODELS=str(self.root / "models"),
                        PT_ENV_VERL=str(self.root / "verl"), PT_ENV_BASE=str(self.root / "base"),
                        POSTTRAIN_ROOT=str(self.root / "system"))
        (self.root / "models/Qwen3-4B-Base").mkdir(parents=True)
        for path in ("verl/source/verl", "base/source/LLaMA-Factory"):
            src = self.root / path
            src.mkdir(parents=True)
            (src / "module.py").write_text("# fixture\n")

            self.run_cmd("git", "init", "-q", src)
            self.run_cmd("git", "-C", src, "add", "module.py")
            self.run_cmd("git", "-C", src, "-c", "user.name=Fixture", "-c",
                         "user.email=test@example.invalid", "commit", "-qm", "fixture")

    def run_cmd(self, *args, ok=True):
        proc = subprocess.run(args, cwd=ROOT, env=self.env, text=True, capture_output=True)
        self.assertEqual(proc.returncode == 0, ok, proc.stderr + proc.stdout)
        return proc.stdout if ok else proc.stderr

    def init(self, name):
        self.run_cmd("bash", CTL, "init-run", name)
        return json.loads((self.root / "runs" / name / "provenance/run_config.json").read_text())

    def test_agent_flags_in_both_examples(self):
        run = self.root / "math.env"
        run.write_text(RUN)
        for path in (run, ROOT / "examples/runs/run.env.example"):
            plan = self.run_cmd("bash", CTL, "launch-run", path, "--dry-run")
            self.assertIn("--model gpt-5.6-sol --reasoning-effort max", plan)
            self.assertNotIn("PT_GPU=", plan)

    def test_slurm_without_binding(self):
        for name in ("manual", "generated"):
            if name == "generated":
                self.config.unlink()
                self.run_cmd(sys.executable, ROOT / "tools/setup_site.py", "--init-local", self.config,
                             "--backend", "slurm", "--container", "singularity", "--partition", "gpu")
            cfg = self.init(name)
            self.assertEqual(cfg["resource_backend"], "slurm")
            self.assertIs(cfg["physical_gpu_isolation_required"], False)

    def test_local_docker_requires_binding(self):
        self.env.update(PT_BACKEND="local", PT_CONTAINER="docker", PT_IMAGE="posttrain-base:latest")
        self.assertIn("physical GPU", self.run_cmd("bash", CTL, "init-run", "missing", ok=False))
        self.env["PT_GPU"] = "local:0"
        cfg = self.init("pinned")
        self.assertIs(cfg["physical_gpu_isolation_required"], True)
        self.assertEqual(cfg["physical_cuda_visible_devices"], "0")
