"""The tool-use family shares a single evaluator directory under _shared/."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SHARED = REPO / "task_profiles/_shared/references/eval_tooluse_four_gpu"
PREFLIGHT = SHARED / "preflight_task69_strict.sh"


def _task_config(hours: int) -> dict:
    return {
        "resource_policy": {"max_gpu_hours": hours, "max_gpus": 1},
        "evaluation": {
            "require_preflight_before_training": True,
            "fixed_assets": [{"expected_scored_rows": 4906}],
            "tool_call_parser": "hermes",
        },
        "experiment_memory": {"require_intent_before_training": True},
        "tau_evaluation": {
            "expected_task_counts": {"airline": 20, "retail": 40},
            "proxy_url": "http://127.0.0.1:8080",
            "user_model": "openai/qwen/qwen3.5-flash-02-23",
            "judge_model": "openai/qwen/qwen3.5-flash-02-23",
            "tool_call_parser": "hermes",
        },
    }


class ToolFamilySharedTest(unittest.TestCase):
    def test_repository_has_one_shared_tooluse_evaluator(self) -> None:
        self.assertTrue(SHARED.is_dir(), SHARED)
        variants = sorted(
            p for p in (REPO / "task_profiles").rglob("eval_tooluse_four_gpu")
            if p.is_dir()
        )
        self.assertEqual(variants, [SHARED])

    def test_merged_preflight_accepts_both_legitimate_budgets(self) -> None:
        self.assertTrue(PREFLIGHT.is_file(), PREFLIGHT)
        source = PREFLIGHT.read_text(encoding="utf-8")
        source = source.replace('bash "$asset_dir/preflight.sh"', "true")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "run/references/eval_tooluse/preflight_task69_strict.sh"
            script.parent.mkdir(parents=True)
            script.write_text(source, encoding="utf-8")
            (script.parent / "tau_external_protocol.json").write_bytes(
                (SHARED / "tau_external_protocol.json").read_bytes()
            )
            config = root / "run/task_config.json"
            env = {**os.environ, "POSTTRAIN_EVALUATION_SCRIPT": str(script)}
            for hours, expected in ((32, 0), (100, 0), (64, 1)):
                with self.subTest(max_gpu_hours=hours):
                    config.write_text(json.dumps(_task_config(hours)), encoding="utf-8")
                    result = subprocess.run(
                        ["bash", str(script)], env=env, capture_output=True, text=True
                    )
                    self.assertEqual(
                        result.returncode, expected, result.stdout + result.stderr
                    )


if __name__ == "__main__":
    unittest.main()
