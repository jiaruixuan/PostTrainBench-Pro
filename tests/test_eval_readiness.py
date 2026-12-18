#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
READINESS = ROOT / "lib/eval_readiness.py"
POSTTRAINCTL = ROOT / "bin/posttrainctl"


class EvaluationReadinessTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="eval-readiness-")
        self.run = Path(self.temporary.name) / "run"
        self.assets = self.run / "references/evaluator"
        self.assets.mkdir(parents=True)
        (self.run / "provenance").mkdir()
        self.eval_script = self.assets / "eval.sh"
        self.preflight_script = self.assets / "preflight.sh"
        self.eval_script.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nexit 0\n",
            encoding="utf-8",
        )
        self.preflight_script.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
printf 'SUPER_SECRET must not enter evidence\\n'
printf '{"runner":true,"credential":true}\\n' >"$POSTTRAIN_EVAL_PREFLIGHT_REPORT"
""",
            encoding="utf-8",
        )
        self.write_config()

    def tearDown(self):
        self.temporary.cleanup()

    def write_config(self, **overrides):
        evaluation = {
            "script": "/run/references/evaluator/eval.sh",
            "preflight_script": "/run/references/evaluator/preflight.sh",
            "preflight_timeout_seconds": 5,
            "require_preflight_before_training": True,
            "details": "fixture",
        }
        evaluation.update(overrides)
        (self.run / "task_config.json").write_text(
            json.dumps({"run_id": "fixture", "evaluation": evaluation}) + "\n",
            encoding="utf-8",
        )

    def invoke(self, mode):
        return subprocess.run(
            [
                sys.executable,
                str(READINESS),
                mode,
                "--run-dir",
                str(self.run),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    def marker(self):
        return json.loads(
            (self.run / "provenance/evaluation_preflight.json").read_text(
                encoding="utf-8"
            )
        )

    def test_success_and_generic_posttrainctl_command(self):
        result = self.invoke("run")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        marker = self.marker()
        self.assertEqual(marker["status"], "ready")
        self.assertEqual(marker["report"], {"runner": True, "credential": True})
        self.assertNotIn("SUPER_SECRET", json.dumps(marker))
        self.assertEqual(self.invoke("verify").returncode, 0)

        marker_path = self.run / "provenance/evaluation_preflight.json"
        marker_path.unlink()
        result = subprocess.run(
            [str(POSTTRAINCTL), "eval-preflight", self.run.name],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env={
                **os.environ,
                "RUN_ROOT": str(self.run.parent),
                "POSTTRAIN_ROOT": str(self.run.parent / "system"),
                "POSTTRAIN_CONFIG": str(self.run.parent / "missing-config.sh"),
            },
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        evidence = json.loads(
            (self.run / "provenance/run_evidence.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            evidence["observed_facts"]["evaluation_readiness"]["status"], "ready"
        )

    def test_nonzero_preflight_records_public_failure(self):
        self.preflight_script.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
printf '{"runner":false,"missing":["fixed_runner.py"]}\\n' >"$POSTTRAIN_EVAL_PREFLIGHT_REPORT"
exit 7
""",
            encoding="utf-8",
        )
        result = self.invoke("run")
        self.assertEqual(result.returncode, 2)
        marker = self.marker()
        self.assertEqual(marker["status"], "failed")
        self.assertEqual(marker["exit_code"], 7)
        self.assertEqual(marker["report"]["missing"], ["fixed_runner.py"])
        self.assertIn("attestation_not_ready", self.invoke("verify").stdout)

    def test_changed_evaluator_or_config_is_stale(self):
        self.assertEqual(self.invoke("run").returncode, 0)
        self.eval_script.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        self.assertIn("attestation_stale", self.invoke("verify").stdout)
        self.assertEqual(self.invoke("run").returncode, 0)
        self.write_config(details="changed protocol")
        self.assertIn("attestation_stale", self.invoke("verify").stdout)

    def test_protocol_contract_and_declared_assets_are_attested(self):
        declared = []
        for name in ("protocol.json", "prompt_contract.json", "eval_math.py"):
            path = self.assets / name
            path.write_text(f"fixture {name}\n", encoding="utf-8")
            declared.append(f"/run/references/evaluator/{name}")
        self.write_config(attested_assets=declared)
        config_path = self.run / "task_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["candidate_policy"] = {
            "protocol_id": "fixture_v1",
            "protocol_hash": "a" * 64,
        }
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")

        for name in ("protocol.json", "prompt_contract.json", "eval_math.py"):
            with self.subTest(name=name):
                path = self.assets / name
                original = path.read_bytes()
                self.assertEqual(self.invoke("run").returncode, 0)
                path.write_bytes(original + b"changed\n")
                self.assertIn("attestation_stale", self.invoke("verify").stdout)
                path.write_bytes(original)

        self.assertEqual(self.invoke("run").returncode, 0)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["candidate_policy"]["protocol_hash"] = "b" * 64
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")
        self.assertIn("attestation_stale", self.invoke("verify").stdout)

    def test_mutable_and_symlinked_assets_are_rejected(self):
        self.write_config(script="/run/workspace/eval.sh")
        self.assertIn("script_mutable", self.invoke("run").stdout)
        self.write_config()
        self.eval_script.unlink()
        outside = self.run / "outside.sh"
        outside.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        self.eval_script.symlink_to(outside)
        self.assertIn("script_symlink", self.invoke("run").stdout)

    def test_missing_report_cannot_pass(self):
        self.preflight_script.write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        result = self.invoke("run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("preflight_report_missing", result.stdout)
        self.assertEqual(self.marker()["status"], "failed")


if __name__ == "__main__":
    unittest.main()
