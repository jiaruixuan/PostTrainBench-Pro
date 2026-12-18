"""Tests for tools/setup_site.py (detect, init-local, init-site, doctor)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SETUP_SITE = REPO / "tools/setup_site.py"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lib.site_config import load_site_config


def run_cli(*args: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(SETUP_SITE), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


class SetupSiteTest(unittest.TestCase):
    def test_detect_json_has_expected_structure(self) -> None:
        proc = run_cli("--detect", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertIn("scheduler", data)
        self.assertIn("containers", data)
        self.assertIn("recommended", data)
        self.assertIn(data["recommended"]["PT_BACKEND"], ("slurm", "local"))
        self.assertIn(data["recommended"]["PT_NET"], ("isolated", "shared"))

    def test_init_local_slurm_and_doctor_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            for tool in ("srun", "singularity"):
                exe = fake_bin / tool
                exe.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                exe.chmod(0o755)

            sif = root / "base.sif"
            sif.write_bytes(b"fake-sif-image")
            models = root / "models"
            (models / "Qwen3-4B-Base").mkdir(parents=True)
            runs = root / "runs"
            runs.mkdir()
            env_verl = root / "env_verl"
            env_verl.mkdir()
            env_base = root / "env_base"
            env_base.mkdir()
            out_cfg = root / "config.local.sh"

            gen = run_cli(
                "--init-local",
                str(out_cfg),
                "--backend",
                "slurm",
                "--container",
                "singularity",
                "--net",
                "isolated",
                "--partition",
                "gpu-h100",
                "--gpu-type",
                "h100",
                "--image",
                str(sif),
                "--models",
                str(models),
                "--runs",
                str(runs),
                "--env-verl",
                str(env_verl),
                "--env-base",
                str(env_base),
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            text = out_cfg.read_text(encoding="utf-8")
            self.assertIn('PT_BACKEND="${PT_BACKEND:-slurm}"', text)
            self.assertIn('PT_PARTITION="${PT_PARTITION:-gpu-h100}"', text)
            self.assertIn('PT_GPU_PIN="${PT_GPU_PIN:-0}"', text)

            # Doctor should pass with fake srun + singularity on PATH
            doc = run_cli(
                "--doctor",
                "--config",
                str(out_cfg),
                "--json",
                env_extra={
                    "PATH": f"{fake_bin}:/usr/bin:/bin",
                    "PT_SITE": "",
                    "POSTTRAIN_SITE": "",
                },
            )
            self.assertEqual(doc.returncode, 0, doc.stdout + doc.stderr)
            report = json.loads(doc.stdout)
            self.assertTrue(report["ok"])
            statuses = {c["check"]: c["status"] for c in report["checks"]}
            self.assertEqual(statuses["PT_BACKEND"], "OK")
            self.assertEqual(statuses["PT_PARTITION"], "OK")
            self.assertEqual(statuses["PT_NET"], "OK")
            self.assertEqual(statuses["PT_IMAGE"], "OK")

    def test_init_local_docker_and_doctor_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            docker = fake_bin / "docker"
            docker.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            docker.chmod(0o755)

            models = root / "models"
            (models / "Qwen3-4B-Base").mkdir(parents=True)
            runs = root / "runs"
            runs.mkdir()
            out_cfg = root / "config.local.sh"

            gen = run_cli(
                "--init-local",
                str(out_cfg),
                "--backend",
                "local",
                "--container",
                "docker",
                "--net",
                "isolated",
                "--image",
                "posttrain-base:latest",
                "--models",
                str(models),
                "--runs",
                str(runs),
                "--gpu",
                "local:0",
            )
            self.assertEqual(gen.returncode, 0, gen.stderr)
            text = out_cfg.read_text(encoding="utf-8")
            self.assertIn('PT_GPU_PIN="${PT_GPU_PIN:-1}"', text)
            self.assertIn('PT_GPU="${PT_GPU:-local:0}"', text)

            doc = run_cli(
                "--doctor",
                "--config",
                str(out_cfg),
                "--json",
                env_extra={
                    "PATH": f"{fake_bin}:/usr/bin:/bin",
                    "PT_SITE": "",
                    "POSTTRAIN_SITE": "",
                },
            )
            self.assertEqual(doc.returncode, 0, doc.stdout + doc.stderr)
            report = json.loads(doc.stdout)
            self.assertTrue(report["ok"])

    def test_doctor_fails_when_pt_net_or_partition_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_cfg = root / "bad.sh"
            bad_cfg.write_text(
                'PT_BACKEND="slurm"\nPT_PARTITION=""\nPT_NET=""\nPT_IMAGE="/nonexistent.sif"\n',
                encoding="utf-8",
            )
            doc = run_cli(
                "--doctor",
                "--config",
                str(bad_cfg),
                "--json",
                env_extra={
                    "PATH": "/usr/bin:/bin",
                    "PT_SITE": "",
                    "POSTTRAIN_SITE": "",
                },
            )
            self.assertEqual(doc.returncode, 1)
            report = json.loads(doc.stdout)
            self.assertFalse(report["ok"])
            statuses = {c["check"]: c["status"] for c in report["checks"]}
            self.assertEqual(statuses["PT_PARTITION"], "FAIL")
            self.assertEqual(statuses["PT_NET"], "FAIL")
            self.assertEqual(statuses["PT_IMAGE"], "FAIL")

    def test_init_site_generates_schema_valid_slurm_and_local_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sif = root / "base.sif"
            sif.write_bytes(b"test-sif-bytes")
            models = root / "models"
            models.mkdir()
            runs = root / "runs"
            runs.mkdir()
            assets = root / "datasets"
            assets.mkdir()
            cache = root / "cache"
            cache.mkdir()

            slurm_site = root / "slurm.json"
            p1 = run_cli(
                "--init-site",
                str(slurm_site),
                "--name",
                "test-slurm",
                "--backend",
                "slurm",
                "--container",
                "singularity",
                "--net",
                "isolated",
                "--partition",
                "gpu-h100",
                "--gpu-type",
                "h100",
                "--image",
                str(sif),
                "--models",
                str(models),
                "--runs",
                str(runs),
                "--asset-root",
                str(assets),
                "--cache-root",
                str(cache),
            )
            self.assertEqual(p1.returncode, 0, p1.stderr)
            cfg1 = load_site_config(slurm_site)
            self.assertEqual(cfg1.backend, "slurm")
            self.assertEqual(cfg1.partition, "gpu-h100")
            self.assertTrue(cfg1.egress)
            self.assertTrue(cfg1.image_digest.startswith("sha256:"))

            docker_site = root / "local-docker.json"
            p2 = run_cli(
                "--init-site",
                str(docker_site),
                "--name",
                "test-docker",
                "--backend",
                "local",
                "--container",
                "docker",
                "--net",
                "shared",
                "--image",
                "posttrain-base:latest",
                "--image-digest",
                "sha256:" + "a" * 64,
                "--models",
                str(models),
                "--runs",
                str(runs),
                "--asset-root",
                str(assets),
                "--cache-root",
                str(cache),
            )
            self.assertEqual(p2.returncode, 0, p2.stderr)
            cfg2 = load_site_config(docker_site)
            self.assertEqual(cfg2.backend, "local")
            self.assertEqual(cfg2.runtime, "docker")
            self.assertTrue(cfg2.egress)
            self.assertTrue(cfg2.gpu_physical_lock)
            self.assertEqual(cfg2.port_lease, "lease")

            no_egress_site = root / "no-egress.json"
            p3 = run_cli(
                "--init-site",
                str(no_egress_site),
                "--name",
                "test-no-egress",
                "--backend",
                "local",
                "--container",
                "docker",
                "--net",
                "isolated",
                "--image",
                "posttrain-base:latest",
                "--image-digest",
                "sha256:" + "b" * 64,
                "--models",
                str(models),
                "--runs",
                str(runs),
                "--asset-root",
                str(assets),
                "--cache-root",
                str(cache),
                "--no-egress",
            )
            self.assertEqual(p3.returncode, 0, p3.stderr)
            cfg3 = load_site_config(no_egress_site)
            self.assertFalse(cfg3.egress)


if __name__ == "__main__":
    unittest.main()
