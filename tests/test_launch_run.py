"""Tests for lib/launch_run.py and bin/posttrainctl launch-run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lib.launch_run import (
    _apply_budget_override,
    _build_init_subprocess_env,
    build_plan,
    main,
    parse_env_file,
)


class LaunchRunTest(unittest.TestCase):
    def test_example_run_env_parses_and_builds_plan(self) -> None:
        cfg = parse_env_file(REPO / "examples/runs/run.env.example")
        plan = build_plan(cfg, run_root=Path("/tmp/runs"))
        self.assertEqual(plan["init_env"]["PT_MODEL"], "Qwen3-4B-Base")
        self.assertIn("math_5bench_32k_v1/materialize.py", plan["materialize_cmd"][1])
        self.assertIn("--base-model-id", plan["materialize_cmd"])
        self.assertIn("--asset-source", plan["materialize_cmd"])
        self.assertIn("codex-run", plan["agent_cmd"])
        self.assertIn("gpt-5.6-sol", plan["agent_cmd"])
        self.assertIn("--detach", plan["agent_cmd"])

    def test_code_and_joint_plans_and_unknown_key_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code_env = root / "code.env"
            code_env.write_text(
                'DOMAIN="code"\nBASE_MODEL="Granite-3.3-2B-Base"\n'
                'ASSET_SOURCE="/tmp/code_assets"\nHARNESS="claude"\n'
                'AGENT_MODEL="claude-opus-4-6"\nREASONING_EFFORT="max"\n'
                'GPU="local:0"\nAUTO_SETUP="1"\nGPU_BUDGET_HOURS="12"\nDETACH="0"\n',
                encoding="utf-8",
            )
            plan = build_plan(parse_env_file(code_env), run_root=root / "runs")
            self.assertEqual(plan["init_env"]["PT_GPU"], "local:0")
            self.assertIn("--auto-setup", plan["materialize_cmd"])
            self.assertEqual(plan["gpu_budget_hours"], 12.0)
            self.assertIn("claude-run", plan["agent_cmd"])
            self.assertNotIn("--detach", plan["agent_cmd"])

            bad_env = root / "bad.env"
            bad_env.write_text('UNKNOWN_KNOB="1"\n', encoding="utf-8")
            with self.assertRaises(SystemExit):
                parse_env_file(bad_env)

            joint_env = root / "joint.env"
            joint_env.write_text(
                'DOMAIN="joint"\nBASE_MODEL="Qwen3-4B-Base"\nHARNESS="grok"\n'
                'AGENT_MODEL="grok-4"\nREASONING_EFFORT=""\n'
                'MATH_BENCHMARK_SOURCE="/tmp/math"\nCODE_ASSET_SOURCE="/tmp/code"\n'
                'TOOLUSE_ASSET_SOURCE="/tmp/tooluse"\nJOINT_BASELINE="/tmp/joint_base.json"\n',
                encoding="utf-8",
            )
            jplan = build_plan(parse_env_file(joint_env), run_root=root / "runs")
            self.assertIn("--joint-baseline", jplan["materialize_cmd"])
            self.assertNotIn("--reasoning-effort", jplan["agent_cmd"])

            # Shared ASSET_SOURCE root auto-selects math/data, tooluse, and --datasets-root.
            ds_root = root / "datasets"
            (ds_root / "math/data").mkdir(parents=True)
            (ds_root / "tooluse").mkdir(parents=True)
            shared_joint_env = root / "shared_joint.env"
            shared_joint_env.write_text(
                f'DOMAIN="joint"\nBASE_MODEL="Qwen3-4B-Base"\nHARNESS="codex"\n'
                f'AGENT_MODEL="gpt-5.6-sol"\nASSET_SOURCE="{ds_root}"\n',
                encoding="utf-8",
            )
            sjplan = build_plan(parse_env_file(shared_joint_env), run_root=root / "runs")
            self.assertIn("--math-benchmark-source", sjplan["materialize_cmd"])
            self.assertIn("--tooluse-asset-source", sjplan["materialize_cmd"])
            self.assertIn(str(ds_root / "tooluse"), sjplan["materialize_cmd"])
            self.assertIn("--datasets-root", sjplan["materialize_cmd"])

            bad_joint = root / "bad_joint.env"
            bad_joint.write_text(
                'DOMAIN="joint"\nBASE_MODEL="SmolLM3-3B-Base"\nHARNESS="codex"\nAGENT_MODEL="gpt-5.6-sol"\n',
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit):
                build_plan(parse_env_file(bad_joint), run_root=root / "runs")

    def test_budget_override_and_init_env_stripping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            (run_dir / "task_config.json").write_text(
                json.dumps({"resource_policy": {"max_gpu_hours": 100.0}}),
                encoding="utf-8",
            )
            _apply_budget_override(run_dir, 12.5)
            updated = json.loads((run_dir / "task_config.json").read_text(encoding="utf-8"))
            self.assertEqual(updated["resource_policy"]["max_gpu_hours"], 12.5)
            self.assertTrue(updated["resource_policy"]["budget_override"])

        merged = _build_init_subprocess_env(
            {
                "PHYSICAL_GPU_NODE": "old-node",
                "PHYSICAL_CUDA_VISIBLE_DEVICES": "7",
                "DEFAULT_BASE_MODEL": "OldModel",
                "KEEP_ME": "1",
            },
            {"PT_MODEL": "Qwen3-4B-Base", "PT_GPU": "local:0"},
        )
        self.assertNotIn("PHYSICAL_GPU_NODE", merged)
        self.assertNotIn("PHYSICAL_CUDA_VISIBLE_DEVICES", merged)
        self.assertNotIn("DEFAULT_BASE_MODEL", merged)
        self.assertEqual(merged["PT_GPU"], "local:0")
        self.assertEqual(merged["PT_MODEL"], "Qwen3-4B-Base")
        self.assertEqual(merged["KEEP_ME"], "1")

    def test_resume_only_starts_selected_agent(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, RUN_ROOT=tmp), \
                patch("lib.launch_run.subprocess.run") as call:
            root = Path(tmp)
            config = root / "run.env"
            run = root / "prepared"
            (run / "provenance").mkdir(parents=True)
            (run / "workspace").mkdir()
            (run / "provenance/run_config.json").write_text(json.dumps({"run_id": run.name}))
            prompt = run / "workspace/task_prompt.md"
            prompt.write_text("reviewed prompt")
            for domain, folder in (("math", "math_5bench_eval"), ("code", "code_multibench_eval"),
                                   ("tooluse", "eval_tooluse"), ("joint", "joint_eval")):
                task = {"run_id": run.name, "base_model": {"id": "Qwen3-4B-Base"},
                        "evaluation": {"script": f"/run/references/{folder}/eval.sh"},
                        "resource_policy": {"max_gpu_hours": 32}}
                (run / "task_config.json").write_text(json.dumps(task))
                text = f"DOMAIN={domain}\nBASE_MODEL=Qwen3-4B-Base\nHARNESS=codex\nAGENT_MODEL=model\n"
                config.write_text(text)
                args = [str(config), "--resume", run.name]
                self.assertEqual(main([*args, "--dry-run"]), 0)
                call.assert_not_called()
                self.assertEqual(main(args), 0)
                call.assert_called_once_with([str(REPO / "bin/posttrainctl"), "codex-run", run.name,
                                              "--model", "model", "--detach"], check=True)
                call.reset_mock()
                self.assertEqual(prompt.read_text(), "reviewed prompt")
                self.assertEqual(json.loads((run / "task_config.json").read_text()), task)
            for key in ("RUN_ID=other", "GPU_BUDGET_HOURS=1", "GPU=local:0", "DOMAIN=math",
                        "BASE_MODEL=SmolLM3-3B-Base"):
                config.write_text(text + key + "\n")
                with self.subTest(key=key), self.assertRaises(SystemExit):
                    main(args)
            config.write_text(text)
            for flags in (["--init-only", "--resume", run.name], ["--resume", ".."],
                          ["--resume", "absent"], ["--resume", "../prepared"]):
                with self.assertRaises(SystemExit):
                    main([str(config), *flags])
            archive = run / "provenance/codex_prompts"
            archive.mkdir()
            (archive / "first.md").write_text("started")
            with self.assertRaisesRegex(SystemExit, "already started"):
                main(args)
            prompt.unlink()
            with self.assertRaisesRegex(SystemExit, "incomplete initialization"):
                main(args)
            call.assert_not_called()

    def test_posttrainctl_launch_run_dry_run_works(self) -> None:
        env = dict(os.environ)
        env["PT_CONFIG"] = "/dev/null"
        env["PT_SITE"] = ""
        env["POSTTRAIN_SITE"] = ""
        proc = subprocess.run(
            ["bash", str(REPO / "bin/posttrainctl"), "launch-run", str(REPO / "examples/runs/run.env.example"), "--dry-run"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("codex-run", proc.stdout)
        self.assertIn("gpt-5.6-sol", proc.stdout)


if __name__ == "__main__":
    unittest.main()
