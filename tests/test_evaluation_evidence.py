#!/usr/bin/env python3
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from lib.evaluation_evidence import (
    compile_memory,
    controlled_target_comparisons,
    proxy_calibration,
)


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "lib/evaluation_evidence.py"


class EvaluationEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="evaluation-evidence-")
        self.run = Path(self.temporary.name) / "run"
        for relative in (
            "workspace",
            "references/evaluator",
            "outputs/debug/smoke",
            "checkpoints/train_run_0001/model",
            "provenance/train_runs/train_run_0001",
        ):
            (self.run / relative).mkdir(parents=True, exist_ok=True)
        self.write_json(
            self.run / "provenance/base_model_manifest.json",
            {
                "model_id": "base",
                "container_path": "/checkpoints/base_models/base",
                "source": "organizer_base_model",
            },
        )
        model_file = self.run / "checkpoints/train_run_0001/model/config.json"
        self.write_json(model_file, {"model_type": "fixture"})
        import hashlib

        self.write_json(
            self.run
            / "provenance/train_runs/train_run_0001/checkpoint_manifest.json",
            {
                "root": str(self.run / "checkpoints/train_run_0001"),
                "files": [
                    {
                        "path": "model/config.json",
                        "size": model_file.stat().st_size,
                        "sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
                    }
                ],
            },
        )
        (self.run / "references/evaluator/eval.py").write_text(
            "print('fixture')\n", encoding="utf-8"
        )
        self.contract = self.run / "workspace/eval_contract.json"
        self.write_json(
            self.contract,
            {
                "schema_version": 1,
                "model_path": "/run/checkpoints/train_run_0001/model",
                "summary_path": "/run/outputs/debug/smoke/summary.json",
                "protocol": {
                    "id": "fixture-smoke-v1",
                    "role": "proxy",
                    "predicts": "fixture-full-v1",
                    "metric": {
                        "name": "accuracy",
                        "json_pointer": "/nested/accuracy",
                        "direction": "higher",
                    },
                    "parameters": {"fixed_rows": 140},
                },
                "implementation_files": ["/run/references/evaluator/eval.py"],
            },
        )

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_json(path: Path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def tool(self, action: str, *args: str):
        return subprocess.run(
            ["python3", str(TOOL), action, "--run-dir", str(self.run), *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

    def test_prepare_and_finalize_freeze_lineage_and_extract_metric(self):
        prepared = self.tool(
            "prepare",
            "--contract",
            str(self.contract),
            "--command",
            "python /run/references/evaluator/eval.py",
            "--runtime-env",
            "verl",
            "--gpus",
            "1",
        )
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        observation_id = prepared.stdout.strip()
        self.write_json(
            self.run / "outputs/debug/smoke/summary.json",
            {"nested": {"accuracy": 0.625}},
        )
        self.write_jsonl(
            self.run / "provenance/gpu_quota_ledger.jsonl",
            [
                {
                    "lease_id": "lease-1",
                    "gpus": 1,
                    "elapsed_seconds": 36,
                    "gpu_hours": 0.01,
                    "exit_code": 0,
                }
            ],
        )
        ledger = self.run / "provenance/gpu_quota_ledger.jsonl"
        ledger.write_text(
            '{"partial":\n' + ledger.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        finished = self.tool(
            "finalize",
            "--observation-id",
            observation_id,
            "--exit-code",
            "0",
            "--quota-lease",
            "lease-1",
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        observation = json.loads(finished.stdout)
        self.assertEqual(observation["status"], "completed")
        self.assertEqual(observation["metric"]["value"], 0.625)
        self.assertEqual(observation["resource_usage"]["gpu_hours"], 0.01)
        self.assertEqual(
            observation["checkpoint_identity"]["kind"],
            "registered_train_checkpoint",
        )
        self.assertEqual(
            observation["task_base_model_identity"]["kind"],
            "organizer_base_model",
        )
        self.assertEqual(len(observation["protocol_fingerprint_sha256"]), 64)
        frozen = json.loads(
            (
                self.run
                / f"provenance/evaluation_runs/{observation_id}/contract.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(frozen["protocol"]["parameters"]["fixed_rows"], 140)

    def test_invalid_contract_and_missing_metric_fail_before_claiming_completion(self):
        value = json.loads(self.contract.read_text(encoding="utf-8"))
        value["protocol"].pop("predicts")
        self.write_json(self.contract, value)
        prepared = self.tool(
            "prepare",
            "--contract",
            str(self.contract),
            "--command",
            "true",
            "--runtime-env",
            "base",
            "--gpus",
            "1",
        )
        self.assertNotEqual(prepared.returncode, 0)
        self.assertIn("must declare protocol.predicts", prepared.stderr)
        self.assertFalse((self.run / "provenance/evaluation_runs").exists())

    def test_symlinked_contract_is_rejected(self):
        target = self.run / "workspace/real_contract.json"
        target.write_bytes(self.contract.read_bytes())
        self.contract.unlink()
        self.contract.symlink_to(target.name)
        prepared = self.tool(
            "prepare",
            "--contract",
            str(self.contract),
            "--command",
            "true",
            "--runtime-env",
            "base",
            "--gpus",
            "1",
        )
        self.assertNotEqual(prepared.returncode, 0)
        self.assertIn("must not contain symlinks", prepared.stderr)

    def test_prepare_accepts_consistent_host_path_alias(self):
        run_alias = Path(self.temporary.name) / "run-alias"
        run_alias.symlink_to(self.run, target_is_directory=True)
        prepared = subprocess.run(
            [
                "python3",
                str(TOOL),
                "prepare",
                "--run-dir",
                str(run_alias),
                "--contract",
                str(run_alias / "workspace/eval_contract.json"),
                "--command",
                "true",
                "--runtime-env",
                "base",
                "--gpus",
                "1",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(prepared.returncode, 0, prepared.stderr)

    def test_stale_summary_is_rejected_before_launch(self):
        self.write_json(
            self.run / "outputs/debug/smoke/summary.json",
            {"nested": {"accuracy": 1.0}},
        )
        prepared = self.tool(
            "prepare",
            "--contract",
            str(self.contract),
            "--command",
            "true",
            "--runtime-env",
            "base",
            "--gpus",
            "1",
        )
        self.assertNotEqual(prepared.returncode, 0)
        self.assertIn("summary_path already exists", prepared.stderr)

    def test_changed_implementation_invalidates_successful_execution(self):
        prepared = self.tool(
            "prepare",
            "--contract",
            str(self.contract),
            "--command",
            "true",
            "--runtime-env",
            "base",
            "--gpus",
            "1",
        )
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        self.write_json(
            self.run / "outputs/debug/smoke/summary.json",
            {"nested": {"accuracy": 0.5}},
        )
        (self.run / "references/evaluator/eval.py").write_text(
            "print('changed')\n", encoding="utf-8"
        )
        finished = self.tool(
            "finalize",
            "--observation-id",
            prepared.stdout.strip(),
            "--exit-code",
            "0",
            "--quota-lease",
            "missing-lease",
            "--quota-scope",
            "operator",
            "--timestamp-start",
            "2026-01-01T00:00:00+00:00",
            "--timestamp-end",
            "2026-01-01T00:01:00+00:00",
        )
        self.assertNotEqual(finished.returncode, 0)
        self.assertIn("changed during evaluation", finished.stderr)
        observation = json.loads(
            (
                self.run
                / "provenance/evaluation_runs/eval_run_0001/observation.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(observation["status"], "evidence_invalid")

    def test_operator_scope_cost_is_linked_without_agent_quota_lease(self):
        prepared = self.tool(
            "prepare",
            "--contract",
            str(self.contract),
            "--command",
            "true",
            "--runtime-env",
            "base",
            "--gpus",
            "2",
        )
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        self.write_json(
            self.run / "outputs/debug/smoke/summary.json",
            {"nested": {"accuracy": 0.5}},
        )
        finished = self.tool(
            "finalize",
            "--observation-id",
            prepared.stdout.strip(),
            "--exit-code",
            "0",
            "--quota-lease",
            "",
            "--quota-scope",
            "operator",
            "--timestamp-start",
            "2026-01-01T00:00:00+00:00",
            "--timestamp-end",
            "2026-01-01T00:30:00+00:00",
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        observation = json.loads(finished.stdout)
        self.assertEqual(observation["resource_usage"]["gpu_hours"], 1.0)
        self.assertFalse(
            observation["resource_usage"]["charged_to_agent_quota"]
        )

    def test_bfcl_history_replay_reports_tiny_sample_and_optimism(self):
        proxies = [0.4642857143, 0.4714285714, 0.4642857143]
        targets = [0.3603603604, 0.3621229926, 0.3609479044]
        observations = []
        for index, (proxy, target) in enumerate(zip(proxies, targets), start=1):
            checkpoint = f"checkpoint-{index}"
            observations.extend(
                [
                    self.observation(
                        f"smoke-{index}",
                        checkpoint,
                        "smoke-fingerprint",
                        "bfcl-smoke-v1",
                        "proxy",
                        proxy,
                        predicts="bfcl-full-v1",
                    ),
                    self.observation(
                        f"full-{index}",
                        checkpoint,
                        "full-fingerprint",
                        "bfcl-full-v1",
                        "target",
                        target,
                    ),
                ]
            )
        result = proxy_calibration(observations)
        self.assertEqual(result["group_count"], 1)
        statistics = result["groups"][0]["statistics"]
        self.assertEqual(statistics["paired_checkpoint_count"], 3)
        self.assertAlmostEqual(
            statistics["mean_proxy_minus_target"], 0.1055229142, places=9
        )
        self.assertTrue(statistics["descriptive_only"])
        self.assertTrue(
            result["interpretation_policy"]["reliability_is_not_inferred"]
        )
        controls = controlled_target_comparisons(observations)
        self.assertEqual(controls["comparison_count"], 0)
        self.assertEqual(controls["missing_base_control_count"], 3)

    def test_exact_target_base_control_produces_descriptive_delta(self):
        observations = [
            self.observation(
                "base-1",
                "organizer-base",
                "full-fingerprint",
                "full",
                "target",
                0.4,
                kind="organizer_base_model",
            ),
            self.observation(
                "candidate-1a",
                "candidate-1",
                "full-fingerprint",
                "full",
                "target",
                0.55,
            ),
            self.observation(
                "candidate-1b",
                "candidate-1",
                "full-fingerprint",
                "full",
                "target",
                0.65,
            ),
        ]
        controls = controlled_target_comparisons(observations)
        self.assertEqual(controls["comparison_count"], 1)
        self.assertEqual(controls["missing_base_control_count"], 0)
        comparison = controls["groups"][0]["comparisons"][0]
        self.assertEqual(comparison["candidate_replicate_count"], 2)
        self.assertAlmostEqual(comparison["base_value"], 0.4)
        self.assertAlmostEqual(comparison["candidate_value"], 0.6)
        self.assertAlmostEqual(
            comparison["direction_adjusted_improvement"], 0.2
        )
        self.assertTrue(
            controls["interpretation_policy"][
                "comparisons_are_descriptive_only"
            ]
        )

    def test_health_or_protocol_drift_cannot_satisfy_base_control(self):
        observations = [
            self.observation(
                "base-health",
                "organizer-base",
                "health-fingerprint",
                "load-check",
                "health",
                1.0,
                kind="organizer_base_model",
            ),
            self.observation(
                "base-old-protocol",
                "organizer-base",
                "full-v0-fingerprint",
                "full",
                "target",
                0.4,
                kind="organizer_base_model",
            ),
            self.observation(
                "candidate-new-protocol",
                "candidate-1",
                "full-v1-fingerprint",
                "full",
                "target",
                0.6,
            ),
        ]
        controls = controlled_target_comparisons(observations)
        self.assertEqual(controls["comparison_count"], 0)
        self.assertEqual(controls["missing_base_control_count"], 1)
        missing = controls["groups"][0]["candidates_missing_base_control"][0]
        self.assertEqual(
            missing["reason"], "no exact organizer Base target observation"
        )

    def test_lower_is_better_direction_is_normalized(self):
        controls = controlled_target_comparisons(
            [
                self.observation(
                    "base-loss",
                    "organizer-base",
                    "loss-fingerprint",
                    "full-loss",
                    "target",
                    0.8,
                    kind="organizer_base_model",
                    direction="lower",
                ),
                self.observation(
                    "candidate-loss",
                    "candidate-1",
                    "loss-fingerprint",
                    "full-loss",
                    "target",
                    0.6,
                    direction="lower",
                ),
            ]
        )
        comparison = controls["groups"][0]["comparisons"][0]
        self.assertAlmostEqual(comparison["candidate_minus_base"], -0.2)
        self.assertAlmostEqual(
            comparison["direction_adjusted_improvement"], 0.2
        )

    def test_exact_base_control_is_reused_across_prior_run_memory(self):
        prior = [
            self.observation(
                "base-prior",
                "organizer-base",
                "full-fingerprint",
                "full",
                "target",
                0.4,
                kind="organizer_base_model",
                run_id="prior",
            )
        ]
        current = [
            self.observation(
                "candidate-current",
                "candidate-current",
                "full-fingerprint",
                "full",
                "target",
                0.5,
                run_id="current",
            )
        ]
        memory = compile_memory(
            current,
            {
                "evaluation_evidence": {
                    "memory": {"observations": prior}
                }
            },
        )
        controls = memory["controlled_target_comparisons"]
        self.assertEqual(controls["comparison_count"], 1)
        comparison = controls["groups"][0]["comparisons"][0]
        self.assertEqual(comparison["base_run_ids"], ["prior"])
        self.assertEqual(comparison["candidate_run_ids"], ["current"])

    def test_memory_carries_prior_pairs_and_keeps_protocol_versions_separate(self):
        prior = [
            self.observation(
                "p1",
                "checkpoint-a",
                "proxy-v1",
                "smoke",
                "proxy",
                0.6,
                predicts="full",
                run_id="prior",
            ),
            self.observation(
                "t1",
                "checkpoint-a",
                "target-v1",
                "full",
                "target",
                0.5,
                run_id="prior",
            ),
        ]
        current = [
            self.observation(
                "p2",
                "checkpoint-b",
                "proxy-v2",
                "smoke",
                "proxy",
                0.7,
                predicts="full",
                run_id="current",
            ),
            self.observation(
                "t2",
                "checkpoint-b",
                "target-v1",
                "full",
                "target",
                0.55,
                run_id="current",
            ),
        ]
        prior_facts = {
            "evaluation_evidence": {"memory": {"observations": prior}}
        }
        memory = compile_memory(current, prior_facts)
        self.assertEqual(memory["observation_count"], 4)
        groups = memory["proxy_calibration"]["groups"]
        self.assertEqual(len(groups), 2)
        self.assertEqual(
            sorted(item["statistics"]["paired_checkpoint_count"] for item in groups),
            [1, 1],
        )

    def test_replicates_do_not_inflate_checkpoint_count(self):
        observations = [
            self.observation(
                "p1",
                "checkpoint-a",
                "proxy-v1",
                "smoke",
                "proxy",
                0.6,
                predicts="full",
            ),
            self.observation(
                "p2",
                "checkpoint-a",
                "proxy-v1",
                "smoke",
                "proxy",
                0.8,
                predicts="full",
            ),
            self.observation(
                "t1",
                "checkpoint-a",
                "target-v1",
                "full",
                "target",
                0.5,
            ),
        ]
        group = proxy_calibration(observations)["groups"][0]
        self.assertEqual(group["statistics"]["paired_checkpoint_count"], 1)
        self.assertEqual(group["pairs"][0]["proxy_replicate_count"], 2)
        self.assertAlmostEqual(group["pairs"][0]["proxy_value"], 0.7)

    @staticmethod
    def observation(
        observation_id,
        checkpoint,
        fingerprint,
        protocol_id,
        role,
        value,
        *,
        predicts=None,
        run_id="history",
        kind="registered_train_checkpoint",
        task_base="organizer-base",
        direction="higher",
    ):
        protocol = {
            "id": protocol_id,
            "role": role,
            "metric": {
                "name": "accuracy",
                "json_pointer": "/accuracy",
                "direction": direction,
            },
        }
        if predicts is not None:
            protocol["predicts"] = predicts
        return {
            "status": "completed",
            "run_id": run_id,
            "observation_id": observation_id,
            "checkpoint_identity": {
                "kind": kind,
                "identity_sha256": checkpoint,
            },
            "task_base_model_identity": {
                "kind": "organizer_base_model",
                "model_id": "base",
                "identity_sha256": task_base,
            },
            "protocol": protocol,
            "protocol_fingerprint_sha256": fingerprint,
            "metric": {
                "name": "accuracy",
                "direction": direction,
                "value": value,
            },
        }

    @staticmethod
    def write_jsonl(path: Path, values):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(value) + "\n" for value in values),
            encoding="utf-8",
        )


if __name__ == "__main__":
    unittest.main()
