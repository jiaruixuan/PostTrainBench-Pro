import importlib.util
import unittest
from pathlib import Path
SCRIPT=Path(__file__).resolve().parents[1]/"task_profiles/_shared/references/eval_tooluse_four_gpu/summarize_tau_full.py"
spec=importlib.util.spec_from_file_location("tau_summary",SCRIPT)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
class DiagnosticsTests(unittest.TestCase):
    def test_empty_error_fields_do_not_create_infrastructure_failure(self):
        for termination in ("user_stop", "too_many_errors"):
            for info in (None, {}, {"error": "", "error_type": None},
                         {"error": "  ", "error_type": "\t"}):
                with self.subTest(termination=termination, info=info):
                    self.assertIsNone(module.classify_failure(
                        {"termination_reason": termination, "info": info}))
    def test_explicit_infrastructure_termination_is_never_silenced(self):
        self.assertEqual(module.classify_failure(
            {"termination_reason": "infrastructure_error", "info": None}),
            "infrastructure_error")
    def test_normal_user_stop_has_no_infrastructure_error(self):
        self.assertIsNone(module.classify_failure({"termination_reason":"user_stop","info":None}))
    def test_explicit_transport_failure_remains_an_error(self):
        self.assertEqual(module.classify_failure({"termination_reason":"user_stop","info":{"error_type":"ConnectionError"}}),"infrastructure_error")
    def test_model_step_limit_remains_visible(self):
        self.assertEqual(module.classify_failure({"termination_reason":"max_steps","info":None}),"max_steps")
