"""Smoke coverage for formal Math 32k eval CLI, Code v6 materializer, and Joint v2 code validator."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FormalTrackSmokeTest(unittest.TestCase):
    def test_math_eval_cli_help_and_preflight_on_fixture(self) -> None:
        eval_math = REPO / "task_profiles/_shared/references/math_5bench_eval/eval_math.py"
        help_res = subprocess.run(
            [sys.executable, str(eval_math), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--preflight", help_res.stdout)
        self.assertIn("--summarize", help_res.stdout)

    def test_code_v6_materializer_builds_formal_config(self) -> None:
        profile = REPO / "task_profiles/code_dual_base_5bench_v6_single_gpu"
        mod = _load("code_v6_materialize", profile / "materialize.py")
        protocol = json.loads((profile / "protocol/protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(protocol["id"], "code_multibench_posttrain_aligned_v6_dual_single_gpu")
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp)
            (assets / "code_multibench_eval").mkdir(parents=True)
            (assets / "operator_baselines").mkdir(parents=True)
            (assets / "code_multibench_eval/prompt_contract.json").write_text("{}", encoding="utf-8")
            (assets / "operator_baselines/qwen3_4b_base_posttrain_code.json").write_text(
                json.dumps({"primary_score": 0.25, "protocol_complete": True, "same_protocol_control": True}),
                encoding="utf-8",
            )
            proto_hash = hashlib.sha256(
                (profile / "protocol/protocol.json").read_bytes()
            ).hexdigest()
            cfg = mod.build_task_config("code_smoke_run", "Qwen3-4B-Base", proto_hash, asset_source=assets)
            self.assertEqual(cfg["run_id"], "code_smoke_run")
            self.assertEqual(cfg["evaluation"]["protocol_id"], protocol["id"])

    def test_joint_v2_code_validator_requires_all_seven_v6_components(self) -> None:
        joint_dir = REPO / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/references/joint_eval"
        sys.path.insert(0, str(joint_dir))
        try:
            mod = _load("joint_v2_evaluate", joint_dir / "evaluate.py")
        finally:
            sys.path.remove(str(joint_dir))
        counts = {
            "cruxeval_i": 800,
            "cruxeval_o": 800,
            "humaneval_plus": 164,
            "mbpp_plus": 378,
            "bigcodebench_complete": 1140,
            "bigcodebench_instruct": 1140,
            "livecodebench_release_latest": 1055,
        }
        payload = {
            "primary_score": 0.42,
            "evaluation_protocol": {"scope": "full"},
            "families": {k: {} for k in ("cruxeval", "humaneval_plus", "mbpp_plus", "bigcodebench", "livecodebench")},
            "per_benchmark": {k: {"total": n, "generation": {"rows": n}} for k, n in counts.items()},
            "output_diagnostics": {"overall": {"complete": True, "rows": sum(counts.values()), "timed_out_components": []}},
            "scorer": {"fallback_used": False},
        }
        self.assertEqual(mod.validate_raw("code", payload), 0.42)
        del payload["per_benchmark"]["bigcodebench_instruct"]
        with self.assertRaises(ValueError):
            mod.validate_raw("code", payload)


if __name__ == "__main__":
    unittest.main()
