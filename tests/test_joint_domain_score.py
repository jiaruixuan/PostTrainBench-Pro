import importlib.util
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/references/joint_eval/aggregate.py"

class JointScoreTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("joint_score", SOURCE)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def records(self):
        return {domain: {"domain": domain, "checkpoint_sha256": "a"*64,
                         "protocol_complete": True, "primary_score": score}
                for domain, score in [("math", .6), ("code", .3), ("tooluse", .6)]}

    def test_domains_have_equal_weight(self):
        result = self.module.aggregate(self.records(), {"math": .5, "code": .2, "tooluse": .4})
        self.assertAlmostEqual(result["primary_score"], .5)
        self.assertTrue(result["all_domains_improved"])

    def test_average_gain_does_not_hide_regression(self):
        result = self.module.aggregate(self.records(), {"math": .7, "code": .1, "tooluse": .1})
        self.assertFalse(result["all_domains_improved"])

    def test_incomplete_or_mixed_checkpoints_are_rejected(self):
        for field, value in [("protocol_complete", False), ("checkpoint_sha256", "b"*64),
                             ("primary_score", float("nan")), ("primary_score", 1.1)]:
            with self.subTest(field=field):
                records = self.records()
                records["code"][field] = value
                with self.assertRaises(ValueError):
                    self.module.aggregate(records)

    def test_missing_domain_is_rejected(self):
        records = self.records()
        del records["code"]
        with self.assertRaises(ValueError):
            self.module.aggregate(records)

if __name__ == "__main__":
    unittest.main()
