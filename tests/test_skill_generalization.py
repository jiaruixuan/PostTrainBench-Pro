import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SkillGeneralizationTest(unittest.TestCase):
    def test_strategy_skills_are_not_agent_packages(self):
        removed = (
            "research-nearest-recipe",
            "adapt-training-exposure",
            "plan-expensive-evaluation",
            "eval-gpu-efficiency",
            "controlled-target-comparison",
            "external-gpu-eval-accounting",
        )
        for name in removed:
            with self.subTest(name=name):
                self.assertFalse((ROOT / ".agents/skills" / name).exists())

    def test_only_interface_skills_remain(self):
        self.assertFalse(
            (ROOT / ".agents/skills/proxy-calibration-memory").exists()
        )
        actual = {
            path.parent.name
            for path in (ROOT / ".agents/skills").glob("*/SKILL.md")
        }
        self.assertEqual(
            actual,
            {
                "evaluation-evidence-contract",
                "evaluation-readiness-preflight",
                "llamafactory-train-preflight",
            },
        )
        path = ROOT / ".agents/skills/evaluation-evidence-contract/SKILL.md"
        self.assertTrue(path.is_file())
        text = path.read_text(encoding="utf-8")
        required = (
            '"schema_version": 1',
            '"model_path"',
            '"summary_path"',
            '"protocol"',
            '"role"',
            '"predicts"',
            '"metric"',
            '"json_pointer"',
            '"direction"',
            '"implementation_files"',
            "health",
            "proxy",
            "target",
            "1 through 16",
            "/run/references/",
            "/run/workspace/",
            "/run/outputs/debug/",
            "RFC 6901",
        )
        for value in required:
            with self.subTest(value=value):
                self.assertIn(value, text)
        for task_specific in (
            "Qwen",
            "code_multibench",
            "LIMIT_PER_BENCH",
            "TP=4",
        ):
            with self.subTest(task_specific=task_specific):
                self.assertNotIn(task_specific, text)

    def test_llamafactory_skill_keeps_usage_example_without_campaign_coaching(self):
        text = (
            ROOT / ".agents/skills/llamafactory-train-preflight/SKILL.md"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "python .agents/skills/llamafactory-train-preflight/scripts/preflight.py",
            text,
        )
        self.assertIn("--config train.yaml", text)
        for coaching in (
            "bounded runtime smoke test",
            "Validate the experiment intent",
            "hypothesis",
            "if_supported",
            "max_total_gpu_hours",
        ):
            with self.subTest(coaching=coaching):
                self.assertNotIn(coaching, text)


if __name__ == "__main__":
    unittest.main()
