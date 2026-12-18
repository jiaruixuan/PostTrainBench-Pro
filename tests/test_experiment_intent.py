#!/usr/bin/env python3
import json
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "lib/experiment_intent.py"


class ExperimentIntentTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="experiment-intent-")
        self.run = Path(self.temporary.name) / "run"
        (self.run / "workspace").mkdir(parents=True)
        self.write_json(
            self.run / "task_config.json",
            {
                "experiment_memory": {
                    "require_intent_before_training": True
                }
            },
        )

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_json(path: Path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def command(self, action="validate"):
        return subprocess.run(
            [
                "python3",
                str(TOOL),
                action,
                "--run-dir",
                str(self.run),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    @staticmethod
    def interpolation_intent():
        return {
            "schema_version": 1,
            "hypothesis": (
                "Two epochs may retain the one-epoch termination improvement "
                "while recovering target reward lost at three epochs."
            ),
            "intervention": {
                "parent": "base",
                "material_change": "two epochs at the lower learning rate",
                "comparison": ["three_epoch_candidate", "one_epoch_candidate"],
            },
            "decision_use": {
                "uncertainty": (
                    "whether the exposure-response curve has a useful interior point"
                ),
                "if_supported": "promote the two-epoch candidate for confirmation",
                "if_refuted": "retain the one-epoch incumbent and stop this sweep",
                "if_inconclusive": "retain the incumbent; do not spend another full eval",
            },
            "budget": {
                "max_total_gpu_hours": 16.0,
                "includes": [
                    "training",
                    "checkpoint-selection proxy",
                    "target confirmation",
                ],
            },
            "task_specific_fields_remain_free": {
                "capability_slices": ["tool choice", "termination"],
            },
        }

    def test_template_is_complete_and_valid(self):
        result = self.command("template")
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["schema_version"], 1)
        self.assertEqual(
            set(value["decision_use"]),
            {"uncertainty", "if_supported", "if_refuted", "if_inconclusive"},
        )
        self.assertGreater(value["budget"]["max_total_gpu_hours"], 0)
        self.assertTrue(value["budget"]["includes"])

    def test_reasonable_interpolation_is_not_blocked(self):
        self.write_json(
            self.run / "workspace/experiment_intent.json",
            self.interpolation_intent(),
        )
        result = self.command()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ready", result.stdout)

    def test_missing_intent_is_rejected_when_memory_is_required(self):
        result = self.command()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is missing", result.stderr)

    def test_remaining_budget_with_identical_actions_is_not_an_experiment(self):
        value = self.interpolation_intent()
        value["hypothesis"] = "There are many GPU-hours remaining."
        value["decision_use"].update(
            {
                "if_supported": "train another candidate",
                "if_refuted": "train another candidate",
                "if_inconclusive": "train another candidate",
            }
        )
        self.write_json(self.run / "workspace/experiment_intent.json", value)
        result = self.command()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not decision-relevant", result.stderr)

    def test_total_cost_and_covered_operations_are_required(self):
        value = self.interpolation_intent()
        value["budget"] = {
            "max_total_gpu_hours": 0,
            "includes": [],
        }
        self.write_json(self.run / "workspace/experiment_intent.json", value)
        result = self.command()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("max_total_gpu_hours", result.stderr)

    def test_existing_runs_remain_compatible_when_policy_is_absent(self):
        self.write_json(self.run / "task_config.json", {})
        result = self.command()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("disabled", result.stdout)

    def test_gate_is_wired_before_data_snapshot_and_gpu_accounting(self):
        text = (ROOT / "bin/posttrainctl").read_text(encoding="utf-8")
        segment = text.split("cmd_train_run() {", 1)[1].split(
            "\ncmd_eval_preflight()", 1
        )[0]
        gate = segment.index('lib/experiment_intent.py" validate')
        snapshot = segment.index("approve_data_snapshot")
        quota = min(
            segment.index(marker)
            for marker in (
                'lib/gpu_quota.py" reserve',
                'lib/gpu_quota.py" check',
            )
            if marker in segment
        )
        self.assertLess(gate, snapshot)
        self.assertLess(gate, quota)

    def test_cli_exposes_standalone_intent_validation(self):
        text = (ROOT / "bin/posttrainctl").read_text(encoding="utf-8")
        self.assertIn("posttrainctl intent-template RUN_ID", text)
        self.assertIn("posttrainctl validate-intent RUN_ID", text)
        self.assertIn("cmd_intent_template() {", text)
        self.assertIn("cmd_validate_intent() {", text)
        self.assertIn("intent-template)", text)
        self.assertIn("validate-intent)", text)
        function = text.split("cmd_validate_intent() {", 1)[1].split(
            "\ncmd_evidence()", 1
        )[0]
        self.assertIn('lib/experiment_intent.py" validate', function)


if __name__ == "__main__":
    unittest.main()
