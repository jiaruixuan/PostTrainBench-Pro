"""Capture the exact argv the harness hands to srun/singularity for gpu-debug.

Used as an A/B probe around the backend extraction: the fixture mirrors
tests/test_gpu_debug_evidence_cli.py so the launch path is the real one, and
every fake scheduler/container binary records its argv instead of running.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
CTL = REPO / "bin/posttrainctl"

SRUN_FAKE = """#!__PYTHON__
import json
import os
import re
import sys

argv = sys.argv[1:]
with open(os.environ["ARGV_LOG"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps(argv) + chr(10))

if "--metadata" in argv:
    metadata = argv[argv.index("--metadata") + 1]
    with open(metadata, "w", encoding="utf-8") as handle:
        handle.write("lease_id=fake-production-lease" + chr(10) + "timeout_seconds=" + chr(10))
    with open(
        os.path.join(os.environ["FAKE_RUN_DIR"], "provenance/gpu_quota_ledger.jsonl"),
        "a",
        encoding="utf-8",
    ) as handle:
        handle.write(
            json.dumps(
                {
                    "lease_id": "fake-production-lease",
                    "op": "gpu-debug",
                    "gpus": 1,
                    "start_time": "2026-01-01T00:00:00+00:00",
                    "end_time": "2026-01-01T00:00:36+00:00",
                    "elapsed_seconds": 36,
                    "gpu_seconds": 36,
                    "gpu_hours": 0.01,
                    "exit_code": 0,
                }
            )
            + chr(10)
        )
with open(os.environ["FAKE_SUMMARY"], "w", encoding="utf-8") as handle:
    handle.write('{"accuracy": 0.75}' + chr(10))
"""

CONTAINER_FAKE = """#!__PYTHON__
import json
import os
import re
import sys

with open(os.environ["ARGV_LOG"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps(sys.argv[1:]) + chr(10))

# The evaluator normally writes this; the fake stands in for it so the evidence
# step at the end of gpu-debug finds a summary.
summary = os.environ.get("FAKE_SUMMARY")
if summary:
    with open(summary, "w", encoding="utf-8") as handle:
        handle.write('{"accuracy": 0.75}' + chr(10))
"""


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def build(root: Path) -> dict:
    run_root = root / "runs"
    run = run_root / "fixture"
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
        (run / relative).mkdir(parents=True, exist_ok=True)
    for name in ("verl", "LLaMA-Factory"):
        (
            run / "env_source" / name / ".posttrain-source-snapshot-v1.json"
        ).write_text(
            '{"policy":"git-index-working-tree-v1","schema_version":1}\n',
            encoding="utf-8",
        )
    env = root / "env"
    (env / "bin").mkdir(parents=True)
    (env / "bin/python").symlink_to(Path(sys.executable))
    image = root / "image.sif"
    image.write_bytes(b"fixture image")
    base_models = root / "base-models"
    (base_models / "base").mkdir(parents=True)
    write_json(
        run / "task_config.json",
        {
            "run_id": "fixture",
            "base_model": {"id": "base"},
            "resource_policy": {"max_gpu_hours": None, "max_gpus": 1},
        },
    )
    write_json(
        run / "provenance/base_model_manifest.json",
        {
            "model_id": "base",
            "container_path": "/checkpoints/base_models/base",
            "source": "organizer_base_model",
        },
    )
    (run / "references/evaluator/eval.py").write_text("print('fixture')\n", encoding="utf-8")
    (run / "workspace/run_eval.sh").write_text("#!/usr/bin/env bash\ntrue\n", encoding="utf-8")
    write_json(
        run / "workspace/eval_contract.json",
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
            "implementation_files": ["/run/references/evaluator/eval.py"],
        },
    )
    fake_bin = root / "bin"
    fake_bin.mkdir()
    executable(fake_bin / "squeue", "#!/bin/sh\nprintf '123 hn1\\n'\n")
    executable(fake_bin / "scontrol", "#!/bin/sh\nprintf 'JobId=123 NodeList=hn1\\n'\n")
    executable(fake_bin / "srun", SRUN_FAKE.replace("__PYTHON__", sys.executable))
    executable(fake_bin / "singularity", CONTAINER_FAKE.replace("__PYTHON__", sys.executable))
    executable(fake_bin / "docker", CONTAINER_FAKE.replace("__PYTHON__", sys.executable))
    return {"root": root, "run_root": run_root, "run": run, "image": image,
            "base_models": base_models, "env": env, "fake_bin": fake_bin}


def main() -> int:
    temporary = Path(tempfile.mkdtemp(prefix="launch-argv-"))
    paths = build(temporary)
    run = paths["run"]
    log = temporary / "argv.log"
    environment = {
        "PATH": f"{paths['fake_bin']}:{os.environ['PATH']}",
        "HOME": os.environ.get("HOME", "/tmp"),
        "USER": os.environ.get("USER", "fixture"),
        "LOGNAME": os.environ.get("USER", "fixture"),
        "POSTTRAIN_ROOT": str(temporary),
        "RUN_ROOT": str(paths["run_root"]),
        "IMAGE_PATH": str(paths["image"]),
        "BASE_MODEL_ROOT": str(paths["base_models"]),
        "DEFAULT_BASE_MODEL": "base",
        "VERL_CONDA_ENV_PATH": str(paths["env"]),
        "BASE_CONDA_ENV_PATH": str(paths["env"]),
        "VERL_SRC_PATH": str(run / "env_source/verl"),
        "LLAMA_FACTORY_SRC_PATH": str(run / "env_source/LLaMA-Factory"),
        "CONTAINER_RUNTIME": os.environ.get("AB_RUNTIME", "singularity"),
        "CONTAINER_NETWORK_ISOLATION": "shared",
        "SLURMD_NODENAME": "hn1",
        "DEFAULT_CPUS_PER_GPU": "1",
        "REQUIRE_PHYSICAL_GPU_BINDING": os.environ.get("AB_PHYSICAL", "0"),
        "SITE_BACKEND": os.environ.get("AB_BACKEND", "slurm"),
        "SITE_PARTITION": os.environ.get("AB_PARTITION", "testpart"),
        "FAKE_SUMMARY": str(run / "outputs/debug/proxy/summary.json"),
        "FAKE_RUN_DIR": str(run),
        "HF_CACHE_PROXY_ENABLE": "0",
        "ARGV_LOG": str(log),
    }
    result = subprocess.run(
        [
            str(CTL),
            os.environ.get("AB_SUBCOMMAND", "operator-gpu-debug"),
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
        capture_output=True,
        check=False,
    )
    lines = []
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            normalized = (
                line.replace(str(temporary), "<ROOT>")
                .replace(str(REPO), "<REPO>")
                .replace(os.environ.get("USER", "fixture"), "<USER>")
            )
            normalized = re.sub(r"pt_fixture_\d+", "pt_fixture_<PID>", normalized)
            lines.append(normalized)
    report = {
        "returncode": result.returncode,
        "lines": lines,
        "stderr_tail": result.stderr[-4000:],
    }
    text = json.dumps(report, indent=2)
    if OUT is not None:
        OUT.write_text(text + "\n", encoding="utf-8")
    print(text)
    shutil.rmtree(temporary, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
