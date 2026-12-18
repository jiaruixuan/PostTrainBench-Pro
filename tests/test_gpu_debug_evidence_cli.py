#!/usr/bin/env python3
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CTL = ROOT / "bin/posttrainctl"


class GpuDebugEvidenceCliTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="gpu-debug-evidence-")
        self.root = Path(self.temporary.name)
        self.run_root = self.root / "runs"
        self.run = self.run_root / "fixture"
        for relative in (
            "workspace",
            "references/evaluator",
            "outputs/debug/proxy",
            "provenance",
            "checkpoints",
            "env_source/verl",
            "env_source/LLaMA-Factory",
            "cache/python_user",
            "tmp",
            ".locks",
        ):
            (self.run / relative).mkdir(parents=True, exist_ok=True)
        for source_name in ("verl", "LLaMA-Factory"):
            (
                self.run
                / "env_source"
                / source_name
                / ".posttrain-source-snapshot-v1.json"
            ).write_text(
                '{"policy":"git-index-working-tree-v1","schema_version":1}\n',
                encoding="utf-8",
            )
        self.env = self.root / "env"
        (self.env / "bin").mkdir(parents=True)
        (self.env / "bin/python").symlink_to(Path(os.sys.executable))
        self.image = self.root / "image.sif"
        self.image.write_bytes(b"fixture image")
        self.base_models = self.root / "base-models"
        (self.base_models / "base").mkdir(parents=True)
        self.write_json(
            self.run / "task_config.json",
            {
                "run_id": "fixture",
                "base_model": {"id": "base"},
                "resource_policy": {"max_gpu_hours": None, "max_gpus": 1},
            },
        )
        self.write_json(
            self.run / "provenance/base_model_manifest.json",
            {
                "model_id": "base",
                "container_path": "/checkpoints/base_models/base",
                "source": "organizer_base_model",
            },
        )
        evaluator = self.run / "references/evaluator/eval.py"
        evaluator.write_text("print('fixture')\n", encoding="utf-8")
        (self.run / "workspace/run_eval.sh").write_text(
            "#!/usr/bin/env bash\ntrue\n", encoding="utf-8"
        )
        self.write_json(
            self.run / "workspace/eval_contract.json",
            {
                "schema_version": 1,
                "model_path": "/base-models/base",
                "summary_path": "/run/outputs/debug/proxy/summary.json",
                "protocol": {
                    "id": "proxy-v1",
                    "role": "proxy",
                    "predicts": "target-v1",
                    "metric": {
                        "name": "accuracy",
                        "json_pointer": "/accuracy",
                        "direction": "higher",
                    },
                },
                "implementation_files": [
                    "/run/references/evaluator/eval.py"
                ],
            },
        )
        self.fake_bin = self.root / "bin"
        self.fake_bin.mkdir()
        self.write_executable(
            "squeue",
            "#!/bin/sh\nprintf '123 hn1\\n'\n",
        )
        self.write_executable(
            "scontrol",
            "#!/bin/sh\nprintf 'JobId=123 NodeList=hn1\\n'\n",
        )
        self.write_executable(
            "srun",
            "#!/bin/sh\n"
            "metadata=''\n"
            "previous=''\n"
            "for argument in \"$@\"; do\n"
            "  if [ \"$previous\" = '--metadata' ]; then metadata=\"$argument\"; fi\n"
            "  previous=\"$argument\"\n"
            "done\n"
            "if [ -n \"$metadata\" ]; then\n"
            "  printf 'lease_id=fake-production-lease\\ntimeout_seconds=\\n' > \"$metadata\"\n"
            "  printf '%s\\n' '{\"lease_id\":\"fake-production-lease\",\"op\":\"gpu-debug\",\"gpus\":1,\"start_time\":\"2026-01-01T00:00:00+00:00\",\"end_time\":\"2026-01-01T00:00:36+00:00\",\"elapsed_seconds\":36,\"gpu_seconds\":36,\"gpu_hours\":0.01,\"exit_code\":0}' > \"$FAKE_RUN_DIR/provenance/gpu_quota_ledger.jsonl\"\n"
            "fi\n"
            "printf '{\"accuracy\": 0.75}\\n' > \"$FAKE_SUMMARY\"\n",
        )
        self.write_executable("singularity", "#!/bin/sh\nexit 0\n")
        # gpu-debug is an accounted GPU operation, so it requires the per-run
        # quota reconciler.  This test is about evidence plumbing, not about
        # installing a unit, so the daemon is faked as healthy: systemctl
        # accepts everything and loginctl reports lingering enabled.
        self.write_executable("systemctl", "#!/bin/sh\nexit 0\n")
        self.write_executable(
            "loginctl", "#!/bin/sh\n[ \"${1:-}\" != show-user ] || printf 'yes\\n'\n"
        )

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_json(path: Path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def write_executable(self, name: str, content: str):
        path = self.fake_bin / name
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def test_container_paths_flow_through_gpu_debug_and_finalize_evidence(self):
        # The simulated launcher validates the toolkit mount before calling srun.
        cuda = self.root / "cuda"
        (cuda / "bin").mkdir(parents=True)
        (cuda / "bin/nvcc").touch(mode=0o755)
        environment = os.environ.copy()
        environment["PT_CUDA"] = str(cuda)
        environment.update(
            {
                "PATH": f"{self.fake_bin}:{environment['PATH']}",
                "POSTTRAIN_ROOT": str(self.root),
                "RUN_ROOT": str(self.run_root),
                "IMAGE_PATH": str(self.image),
                "BASE_MODEL_ROOT": str(self.base_models),
                "DEFAULT_BASE_MODEL": "base",
                "VERL_CONDA_ENV_PATH": str(self.env),
                "BASE_CONDA_ENV_PATH": str(self.env),
                "VERL_SRC_PATH": str(self.run / "env_source/verl"),
                "LLAMA_FACTORY_SRC_PATH": str(
                    self.run / "env_source/LLaMA-Factory"
                ),
                "CONTAINER_RUNTIME": "singularity",
                "CONTAINER_NETWORK_ISOLATION": "shared",
                # Stated instead of inherited from the machine's config.local.sh:
                # the suite has to behave the same in a fresh checkout.
                "SITE_BACKEND": "slurm",
                "SITE_PARTITION": "testpart",
                "SLURMD_NODENAME": "hn1",
                "DEFAULT_CPUS_PER_GPU": "1",
                "REQUIRE_PHYSICAL_GPU_BINDING": "0",
                "GPU_QUOTA_RECONCILER_ENABLE": "1",
                # The reconciler is a per-user systemd unit; keep it inside the
                # test's temp tree instead of the operator's ~/.config.
                "XDG_CONFIG_HOME": str(self.root / "config"),
                "FAKE_SUMMARY": str(
                    self.run / "outputs/debug/proxy/summary.json"
                ),
                "FAKE_RUN_DIR": str(self.run),
                "HF_CACHE_PROXY_ENABLE": "0",
            }
        )
        result = subprocess.run(
            [
                str(CTL),
                "gpu-debug",
                "fixture",
                "--env",
                "verl",
                "--gpus",
                "1",
                "--evidence-contract",
                "/run/workspace/eval_contract.json",
                "--script",
                "/run/workspace/run_eval.sh",
            ],
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        observation = json.loads(
            (
                self.run
                / "provenance/evaluation_runs/eval_run_0001/observation.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(observation["status"], "completed")
        self.assertEqual(observation["metric"]["value"], 0.75)
        self.assertEqual(observation["resource_usage"]["gpus"], 1)
        self.assertEqual(
            observation["checkpoint_identity"]["kind"],
            "organizer_base_model",
        )
        self.assertEqual(
            observation["task_base_model_identity"]["identity_sha256"],
            observation["checkpoint_identity"]["identity_sha256"],
        )
        debug = json.loads(
            (self.run / "provenance/gpu_debug_runs.jsonl")
            .read_text(encoding="utf-8")
            .strip()
        )
        self.assertEqual(debug["evaluation_observation_id"], "eval_run_0001")
        self.assertEqual(
            hashlib.sha256(
                (self.run / "workspace/run_eval.sh").read_bytes()
            ).hexdigest(),
            hashlib.sha256(
                next(self.run.glob("tmp/posttrainctl_script_*.sh")).read_bytes()
            ).hexdigest(),
        )


if __name__ == "__main__":
    unittest.main()
