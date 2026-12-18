import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/references/joint_eval"
sys.path.insert(0, str(ROOT))
import evaluate

class ValidationTests(unittest.TestCase):
    def test_math_incomplete_rejected(self):
        with self.assertRaises(ValueError):
            evaluate.validate_raw("math", {"primary_score": 0.9, "protocol_complete": False})

    def test_code_missing_family_rejected(self):
        with self.assertRaises(ValueError):
            evaluate.validate_raw("code", {"primary_score": 0.9, "evaluation_protocol": {"scope": "full"}, "families": {}})

    def test_code_family_names_without_full_coverage_rejected(self):
        raw={"primary_score":0.9,"evaluation_protocol":{"scope":"full"},
             "families":{name:{} for name in ("cruxeval","humaneval_plus","mbpp_plus","bigcodebench","livecodebench")}}
        with self.assertRaises(ValueError):
            evaluate.validate_raw("code",raw)

    def test_bfcl_partial_rejected(self):
        with self.assertRaises(ValueError):
            evaluate.validate_raw("bfcl", {"rows": 4905, "acc": 0.9})

    def test_tau_failed_response_rejected_even_with_complete_summary(self):
        with self.assertRaises(ValueError):
            evaluate.validate_tau({"status": "failed", "summary": {"complete": True, "total_tasks": 60, "micro_average_reward": 1}})

    def test_tau_backend_protocol_mismatch_rejected(self):
        response={"status":"completed","summary":{"complete":True,"total_tasks":60,"micro_average_reward":0.3},"external_protocol":{"user_model":"old-model"}}
        with self.assertRaises(ValueError):
            evaluate.validate_tau(response, {"user_model":"openai/qwen/qwen3.5-flash-02-23"})

    def test_invalid_component_score_rejected(self):
        for value in (float("nan"), float("inf"), True, -1, 1.1):
            with self.assertRaises(ValueError):
                evaluate.validate_raw("bfcl", {"rows": 4906, "acc": value})

    def test_full_results(self):
        self.assertEqual(evaluate.validate_raw("math", {"protocol_complete": True, "primary_score": 0.5}), 0.5)
        self.assertEqual(evaluate.validate_raw("bfcl", {"rows": 4906, "acc": 0.4}), 0.4)
        self.assertEqual(evaluate.validate_tau({"status": "completed", "summary": {"complete": True, "total_tasks": 60, "micro_average_reward": 0.3}}), 0.3)


from unittest.mock import patch
import tempfile
import json
import io
import contextlib

class OrchestrationTests(unittest.TestCase):
    def test_math_schedules_one_gpu_and_writes_normalized_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            actual_path=Path
            def mapped(value):
                value=str(value)
                return root/value.removeprefix("/run/") if value.startswith("/run/") else actual_path(value)
            calls=[]
            def runner(args, **kwargs):
                calls.append(args)
                out=root/"outputs/debug/joint_eval/try1/math/try1_math"
                out.mkdir(parents=True)
                (out/"try1_math.summary.json").write_text(json.dumps({"protocol_complete":True,"primary_score":0.5}))
            identity={"checkpoint_sha256":"a"*64,"files":{"config.json":"b"*64}}
            with patch.object(evaluate,"Path",side_effect=mapped), patch.object(evaluate.subprocess,"run",side_effect=runner), patch.object(evaluate,"checkpoint_identity",return_value=identity), patch.dict(evaluate.os.environ,{"RUN_ID":"joint-test"}), patch.object(sys,"argv",["evaluate","--domain","math","--model","/run/checkpoints/train_run_0001/model","--label","try1"]), contextlib.redirect_stdout(io.StringIO()):
                evaluate.main()
            result=json.loads((root/"outputs/joint_eval/try1/math/summary.json").read_text())
            self.assertEqual(result["checkpoint_sha256"],"a"*64)
            self.assertEqual(result["primary_score"],0.5)
            self.assertEqual(calls[0][calls[0].index("--gpus")+1],"1")
            contract=json.loads((root/"workspace/.joint_eval/try1_math.math.contract.json").read_text())
            self.assertIn("/outputs/debug/",contract["summary_path"])
            self.assertEqual(contract["model_path"],"/run/checkpoints/train_run_0001/model")
            self.assertEqual(contract["protocol"]["parameters"],{"scope":"full","gpus":1})

    def test_checkpoint_mutation_prevents_success_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            actual_path=Path
            def mapped(value):
                value=str(value)
                return root/value.removeprefix("/run/") if value.startswith("/run/") else actual_path(value)
            def runner(*args,**kwargs):
                return {"protocol_complete":True,"primary_score":0.5},root/"raw.json"
            identities=[{"checkpoint_sha256":"a"*64},{"checkpoint_sha256":"b"*64}]
            with patch.object(evaluate,"Path",side_effect=mapped), patch.object(evaluate,"run_gpu",side_effect=runner), patch.object(evaluate,"checkpoint_identity",side_effect=identities), patch.dict(evaluate.os.environ,{"RUN_ID":"joint-test"}), patch.object(sys,"argv",["evaluate","--domain","math","--model","/run/checkpoints/train_run_0001/model","--label","try1"]):
                with self.assertRaisesRegex(RuntimeError,"changed"):
                    evaluate.main()
            self.assertFalse((root/"outputs/joint_eval/try1/math/summary.json").exists())

if __name__ == "__main__":
    unittest.main()
