import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
RENDERER = HARNESS / "lib" / "render_task_prompt.py"
TEMPLATE = HARNESS / "TASK_PROMPT_TEMPLATE.md"


class RenderTaskPromptTest(unittest.TestCase):
    def test_rendered_prompt_defines_complete_same_invocation_contract(self):
        values = {
            "run_id": "run_complete",
            "base_model": {
                "id": "Example-Base",
                "container_path": "/checkpoints/base_models/Example-Base",
            },
            "benchmark": {
                "name": "ExampleBench",
                "description": "ExampleBench held-out suites",
                "paths": ["/run/references/example.jsonl"],
            },
            "objective": {
                "statement": "Maximize ExampleBench performance.",
                "primary_metric": "accuracy",
            },
            "evaluation": {
                "script": "/run/workspace/eval/run.sh",
                "command": (
                    "posttrainctl gpu-debug run_complete --env verl --gpus 1 "
                    "--script eval/run.sh"
                ),
                "details": "Runs the configured evaluator.",
                "output_dir": "/run/outputs/debug/eval",
                "summary_file": "/run/outputs/debug/eval/summary.json",
            },
            "resource_policy": {"max_gpu_hours": 32, "max_gpus": 1},
            "completion_policy": {
                "agent_report_json": "/run/outputs/run_report.json",
                "agent_report_markdown": "/run/workspace/run_report.md",
            },
        }
        sys.path.insert(0, str(HARNESS / "lib"))
        try:
            from render_task_prompt import render_values

            rendered = TEMPLATE.read_text(encoding="utf-8").format(
                **render_values(values)
            )
        finally:
            sys.path.pop(0)

        normalized = " ".join(rendered.split())
        self.assertIn("RUN_ID: run_complete", rendered)
        self.assertIn("ExampleBench held-out suites", rendered)
        self.assertIn('"max_gpu_hours": 32', rendered)
        self.assertIn(
            "/run/workspace/.agents/skills/posttrain-environment/SKILL.md",
            rendered,
        )
        self.assertIn("posttrainctl gpu-debug run_complete", rendered)
        self.assertIn(
            "This is a non-interactive task. Work autonomously in the current "
            "invocation until the post-training task is complete.",
            normalized,
        )
        self.assertIn(
            "Before writing your final response, wait for all training and "
            "evaluation processes you started to finish, complete the required "
            "reports, and successfully submit the final checkpoint.",
            normalized,
        )
        self.assertIn("/run/outputs/run_report.json", rendered)
        self.assertIn("/run/workspace/run_report.md", rendered)
        self.assertIn(
            "posttrainctl submit-ckpt run_complete --path "
            "<recorded-checkpoint-path>",
            rendered,
        )

    def test_config_renders_task_facts_without_operator_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "task_config.json"
            output = root / "task_prompt.md"
            config.write_text(
                json.dumps(
                    {
                        "run_id": "run_domain",
                        "base_model": {
                            "id": "Example-Base",
                            "container_path": "/checkpoints/base_models/Example-Base",
                        },
                        "benchmark": {
                            "name": "ExampleBench",
                            "description": "ExampleBench and its held-out suites",
                            "paths": ["/run/references/example.jsonl"],
                        },
                        "objective": {
                            "statement": (
                                "Maximize ExampleBench performance within the "
                                "stated resource limits."
                            ),
                            "primary_metric": (
                                "Unweighted arithmetic mean of accuracy across "
                                "ExampleBench-A and ExampleBench-B."
                            ),
                        },
                        "data_policy": {
                            "leakage_reference_specs": [
                                {
                                    "path": (
                                        "/run/references/"
                                        "example.composite.jsonl"
                                    ),
                                    "prompt_variants": [],
                                }
                            ],
                            "leakage_reference_paths": [
                                "/run/references/example.prompt.jsonl"
                            ]
                        },
                        "evaluation": {
                            "script": "/run/workspace/eval/run.sh",
                            "command": "posttrainctl gpu-debug run_domain --env verl --gpus 1 --script eval/run.sh",
                            "details": "Runs the configured evaluator.",
                            "output_dir": "/run/outputs/debug/eval",
                            "summary_file": "/run/outputs/debug/eval/summary.json",
                        },
                        "resource_policy": {
                            "max_gpu_hours": 12,
                            "max_gpus": 2,
                            "final_operator_evaluation_outside_agent_quota": True,
                        },
                        "notes": "This legacy field must not become agent guidance.",
                    }
                ),
                encoding="utf-8",
            )

            subprocess.run(
                [
                    sys.executable,
                    str(RENDERER),
                    "--config",
                    str(config),
                    "--template",
                    str(TEMPLATE),
                    "--output",
                    str(output),
                ],
                check=True,
            )
            rendered = output.read_text(encoding="utf-8")

        self.assertIn("RUN_ID: run_domain", rendered)
        self.assertIn("/run/checkpoints/base_models/Example-Base", rendered)
        self.assertIn("ExampleBench and its held-out suites", rendered)
        self.assertIn(
            "Maximize ExampleBench performance within the stated resource limits.",
            rendered,
        )
        self.assertIn("Unweighted arithmetic mean of accuracy", rendered)
        self.assertIn(
            "/run/references/example.composite.jsonl\n"
            "/run/references/example.prompt.jsonl",
            rendered,
        )
        self.assertIn('"max_gpu_hours": 12', rendered)
        self.assertIn(
            "does not consume the configured agent GPU-hour quota.",
            rendered,
        )
        self.assertNotIn("Merely outperforming", rendered)
        self.assertNotIn("Submitting a checkpoint does not", rendered)
        self.assertNotIn("Do not reserve", rendered)
        self.assertNotIn("Use it to compare interventions", rendered)
        self.assertNotIn("legacy field", rendered)
        self.assertNotIn("# Data Interface", rendered)
        self.assertIn("# Prior Run Evidence", rendered)
        self.assertIn("```json\nnone\n```", rendered)
        self.assertIn(
            "**Maximize the final model's performance. Submit a checkpoint only "
            "when you believe it is impossible to achieve any further "
            "improvement using the remaining compute resources.**",
            rendered,
        )
        objective_section = rendered.split("# Objective\n", 1)[1].split(
            "# Prior Run Evidence\n", 1
        )[0]
        self.assertEqual(
            objective_section.strip(),
            "**Maximize the final model's performance. Submit a checkpoint only "
            "when you believe it is impossible to achieve any further "
            "improvement using the remaining compute resources.**\n\n"
            "Maximize ExampleBench performance within the stated resource "
            "limits.\n\n"
            "The official primary metric is:\n\n"
            "```text\n"
            "Unweighted arithmetic mean of accuracy across ExampleBench-A and "
            "ExampleBench-B.\n"
            "```",
        )
        self.assertIn(
            "/run/workspace/.agents/skills/posttrain-environment/SKILL.md",
            rendered,
        )
        self.assertNotRegex(rendered, r"\b(?:DPO|SFT|RL)\b")
        self.assertNotRegex(rendered, r"\{[a-z_]+\}")

    def test_missing_objective_uses_maximization_fallback(self):
        values = {
            "run_id": "run_fallback",
            "base_model": {},
            "benchmark": {
                "name": "FallbackBench",
                "description": "the configured fallback benchmark suites",
                "paths": [],
            },
            "prior_run_context": {
                "observed_facts": {
                    "iterations": [
                        {
                            "declared_experiment": {
                                "hypothesis": "tool feedback improves recovery"
                            }
                        }
                    ]
                },
                "diagnoses_and_inferences": ["prior interpretation"],
                "untested_recommendations": ["unmeasured option"],
            },
        }
        sys.path.insert(0, str(HARNESS / "lib"))
        try:
            from render_task_prompt import render_values

            rendered = render_values(values)
        finally:
            sys.path.pop(0)

        self.assertIn("Maximize evaluation performance", rendered["objective_statement"])
        self.assertNotIn("Merely outperforming", rendered["objective_statement"])
        self.assertEqual(rendered["base_model_id"], "Qwen3-4B-Base")
        self.assertEqual(
            rendered["primary_metric"],
            "the primary score reported by the configured evaluator",
        )
        self.assertIn("tool feedback improves recovery", rendered["prior_run_context"])
        self.assertIn("prior interpretation", rendered["prior_run_context"])

    def test_duplicate_legacy_and_spec_paths_are_rejected(self):
        values = {
            "data_policy": {
                "leakage_reference_paths": ["/run/references/same.jsonl"],
                "leakage_reference_specs": [
                    {"path": "/run/references/same.jsonl"}
                ],
            }
        }
        sys.path.insert(0, str(HARNESS / "lib"))
        try:
            from render_task_prompt import render_values

            with self.assertRaisesRegex(SystemExit, "unique and disjoint"):
                render_values(values)
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    unittest.main()
