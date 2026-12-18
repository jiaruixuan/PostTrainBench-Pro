#!/usr/bin/env python3
import json
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPORTER = ROOT / "lib/run_evidence.py"


class RunEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="run-evidence-")
        self.run = Path(self.temporary.name) / "operator-private/run"
        for relative in (
            "provenance/train_runs/train_run_0001",
            "provenance/approved_data",
            "frozen_code_snapshots/train_run_0001",
        ):
            (self.run / relative).mkdir(parents=True, exist_ok=True)
        self.write_json(
            self.run / "task_config.json",
            {
                "run_id": "evidence_fixture",
                "base_model": {"id": "fixture-base"},
                "benchmark": {"name": "fixture-bench", "description": "fixture"},
                "candidate_policy": {"protocol_id": "p1", "protocol_hash": "abc"},
                "operator_supplied_base_baseline": {"scores": {"primary_score": 0.4}},
                "resource_policy": {
                    "max_gpu_hours": 12,
                    "max_gpus": 8,
                    "max_train_gpus": 4,
                    "final_eval_reserve_gpu_hours": 2,
                },
            },
        )
        self.write_jsonl(
            self.run / "provenance/gpu_quota_ledger.jsonl",
            [
                {
                    "lease_id": "train-lease",
                    "op": "train-run",
                    "gpus": 4,
                    "start_time": "2026-01-01T00:00:00+00:00",
                    "end_time": "2026-01-01T00:30:00+00:00",
                    "elapsed_seconds": 1800,
                    "gpu_seconds": 7200,
                    "gpu_hours": 2.0,
                    "exit_code": 0,
                },
                {
                    "lease_id": "eval-lease",
                    "op": "gpu-debug",
                    "gpus": 8,
                    "start_time": "2026-01-01T01:00:00+00:00",
                    "end_time": "2026-01-01T01:15:00+00:00",
                    "elapsed_seconds": 900,
                    "gpu_seconds": 7200,
                    "gpu_hours": 2.0,
                    "exit_code": 0,
                },
            ],
        )
        quota_ledger = self.run / "provenance/gpu_quota_ledger.jsonl"
        quota_ledger.write_text(
            '{"partial":\n' + quota_ledger.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        self.write_jsonl(
            self.run / "provenance/gpu_debug_runs.jsonl",
            [
                {
                    "quota_lease": "eval-lease",
                    "managed_eval": True,
                    "runtime_env": "verl",
                    "quota_scope": "agent",
                },
                {
                    "quota_lease": "",
                    "quota_scope": "operator",
                    "runtime_env": "verl",
                    "gpus": 2,
                    "timestamp_start": "2026-01-01T02:00:00+00:00",
                    "timestamp_end": "2026-01-01T02:30:00+00:00",
                    "exit_code": 0,
                },
            ],
        )
        approved_manifest = (
            self.run / "provenance/approved_data/train_run_0001_data.manifest.json"
        )
        self.write_json(
            approved_manifest,
            {
                "files": [{"path": "train.jsonl"}],
                "total_size": 1234,
                "overlap_scan": {
                    "training_record_count": 100,
                    "reference_prompt_count": 20,
                    "matched_training_record_count": 0,
                    "matched_training_record_ratio": 0.0,
                    "ngram": 13,
                },
            },
        )
        train_provenance = self.run / "provenance/train_runs/train_run_0001"
        self.write_json(
            train_provenance / "train_run_manifest.json",
            {
                "train_run_id": "train_run_0001",
                "timestamp_start": "2026-01-01T00:00:00+00:00",
                "timestamp_end": "2026-01-01T00:30:00+00:00",
                "runtime_env": "base",
                "gpus": 4,
                "quota_lease": "train-lease",
                "approved_data_manifest": str(approved_manifest),
                "exit_code": 0,
                "effective_exit_code": 0,
                "completion_status": "completed",
                "postsave_recovery": None,
            },
        )
        self.write_json(
            train_provenance / "stage_contract.json",
            {
                "stage_type": "sft",
                "method_family": "targeted_sft",
                "parent": {
                    "kind": "candidate",
                    "model_path": str(self.run / "checkpoints/parent"),
                },
                "objective": "Test a capability hypothesis",
                "promotion_contract": {"minimum_primary_delta": 0.01},
            },
        )
        self.write_json(
            self.run / "frozen_code_snapshots/train_run_0001/data_selection.json",
            {
                "selected": "mixed",
                "reason": "best audited coverage",
                "candidates": {
                    "mixed": {
                        "profile": {
                            "records": 100,
                            "operator_path": str(self.run / "data/train.jsonl"),
                        }
                    }
                },
            },
        )
        evaluation = {
            "passed": True,
            "base_primary_delta": 0.04,
            "summary": {
                "primary_score": 0.44,
                "primary_standard_error": 0.01,
                "families": {"code": {"score": 0.44, "standard_error": 0.01}},
            },
        }
        self.write_json(
            self.run / "provenance/candidate_registry.json",
            {
                "incumbent": {"kind": "candidate", "id": "train_run_0001::."},
                "submitted_candidate": "train_run_0001::.",
                "stages": {
                    "train_run_0001": {
                        "candidate_id": "train_run_0001::.",
                        "status": "completed",
                    }
                },
                "candidates": {
                    "train_run_0001::.": {
                        "id": "train_run_0001::.",
                        "train_run_id": "train_run_0001",
                        "status": "incumbent",
                        "continuation_eligible": True,
                        "submission_eligible": True,
                        "evaluations": {
                            "exploration": evaluation,
                            "full": evaluation,
                        },
                    }
                },
            },
        )
        self.write_json(
            self.run / "outputs/sidecar/candidate_a/summary.json",
            {
                "complete": True,
                "micro_average_reward": 0.15,
                "results_file": str(
                    self.run.parent / "operator-private/results.json"
                ),
            },
        )
        self.write_json(
            self.run / "outputs/sidecar/results/request-a.json",
            {
                "request_id": "request-a",
                "status": "completed",
                "request": {
                    "model": "/run/checkpoints/train_run_0001/model",
                    "label": "candidate-a",
                },
                "summary": {"complete": True, "micro_average_reward": 0.15},
            },
        )
        self.write_json(
            self.run / "outputs/sidecar/processing/request-b.json",
            {
                "request_id": "request-b",
                "model": "/run/checkpoints/train_run_0002/model",
                "benchmark": "fixture-bench",
            },
        )
        self.write_jsonl(
            self.run / "provenance/external_gpu_operations.jsonl",
            [
                {
                    "request_id": "request-a",
                    "status": "completed",
                    "model": "/run/checkpoints/train_run_0001/model",
                    "resource_usage": {
                        "wall_seconds": 900,
                        "active_gpus": 1,
                        "allocated_gpus": 8,
                        "active_gpu_hours": 0.25,
                        "allocated_gpu_hours": 2.0,
                        "accounting_scope": "operator_external_eval",
                        "slurm_step_id": "1.2",
                        "allocation_is_exclusive": False,
                    },
                }
            ],
        )
        self.write_json(
            self.run / "provenance/evaluation_preflight.json",
            {
                "schema_version": 1,
                "artifact_type": "evaluation_readiness_attestation",
                "status": "ready",
                "evaluation_config_sha256": "eval-config-hash",
                "evaluation_script": {
                    "path": "/run/references/evaluator/eval.sh",
                    "sha256": "eval-script-hash",
                },
                "preflight_script": {
                    "path": "/run/references/evaluator/preflight.sh",
                    "sha256": "preflight-script-hash",
                },
                "report": {"fixed_runner": True},
            },
        )

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_json(path: Path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) + "\n", encoding="utf-8")

    @staticmethod
    def write_jsonl(path: Path, values):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(value) + "\n" for value in values),
            encoding="utf-8",
        )

    def test_compiles_host_facts_without_interpretations_or_host_paths(self):
        output = self.run / "provenance/run_evidence.json"
        result = subprocess.run(
            [
                "python3",
                str(EXPORTER),
                "--run-dir",
                str(self.run),
                "--output",
                str(output),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        evidence = json.loads(result.stdout)
        self.assertEqual(evidence, json.loads(output.read_text(encoding="utf-8")))
        self.assertEqual(evidence["artifact_type"], "host_observed_run_evidence")
        facts = evidence["observed_facts"]
        self.assertEqual(
            facts["resources"]["operation_aggregates"]["train-run"]["gpu_hours"], 2.0
        )
        self.assertEqual(
            facts["resources"]["operation_aggregates"]["managed-eval"]["gpu_hours"], 2.0
        )
        self.assertEqual(
            facts["resources"]["operation_aggregates"]["operator-gpu-debug"][
                "gpu_hours"
            ],
            1.0,
        )
        operator_operation = next(
            item
            for item in facts["resources"]["operations"]
            if item["op"] == "operator-gpu-debug"
        )
        self.assertFalse(operator_operation["charged_to_agent_quota"])
        iteration = facts["iterations"][0]
        self.assertEqual(iteration["execution"]["charged_gpu_hours"], 2.0)
        self.assertEqual(
            iteration["declared_intervention"]["method_family"], "targeted_sft"
        )
        self.assertEqual(
            iteration["candidate_outcome"]["evaluations"]["exploration"]["metrics"][
                "primary_score"
            ],
            0.44,
        )
        self.assertEqual(facts["full_evaluation"]["primary_score"], 0.44)
        serialized = json.dumps(evidence)
        self.assertNotIn(str(self.temporary.name), serialized)
        self.assertNotIn('"diagnoses"', serialized)
        self.assertNotIn('"recommendations"', serialized)
        self.assertFalse(
            evidence["interpretation_policy"]["diagnoses_and_recommendations_included"]
        )
        summaries = facts["evaluation_artifacts"]
        self.assertEqual(summaries["matched_count"], 1)
        self.assertFalse(summaries["truncated"])
        summary = summaries["artifacts"][0]
        self.assertEqual(
            summary["artifact"],
            "outputs/sidecar/candidate_a/summary.json",
        )
        self.assertEqual(summary["content"]["micro_average_reward"], 0.15)
        self.assertIn(
            "<host-path-redacted>",
            summary["content"]["results_file"],
        )
        self.assertEqual(summaries["record_matched_count"], 2)
        record = next(
            item
            for item in summaries["records"]
            if item["content"].get("request_id") == "request-a"
        )
        self.assertEqual(
            record["content"]["request"]["model"],
            "/run/checkpoints/train_run_0001/model",
        )
        self.assertEqual(
            record["content"]["summary"]["micro_average_reward"],
            0.15,
        )
        external = facts["external_evaluation_resources"]
        self.assertEqual(external["totals"]["record_count"], 1)
        self.assertEqual(external["totals"]["wall_seconds"], 900.0)
        self.assertEqual(external["totals"]["active_gpu_hours"], 0.25)
        self.assertEqual(external["totals"]["allocated_gpu_hours"], 2.0)
        self.assertEqual(
            external["accounted_records"][0]["source"],
            "host_provenance",
        )
        self.assertEqual(facts["evaluation_readiness"]["status"], "ready")
        self.assertTrue(facts["evaluation_readiness"]["report"]["fixed_runner"])
        self.assertEqual(external["unaccounted_count"], 1)
        self.assertEqual(
            external["unaccounted_records"][0]["request_id"],
            "request-b",
        )
        self.assertFalse(
            external["policy"]["missing_resource_usage_is_zero"]
        )

    def test_generic_harness_submission_and_free_form_intent_are_observed(self):
        (self.run / "provenance/candidate_registry.json").unlink()
        self.write_json(
            self.run
            / "frozen_code_snapshots/train_run_0001/experiment_intent.json",
            {
                "hypothesis": "executable examples improve tool argument choice",
                "intervention": {
                    "data": "verified multi-turn examples",
                    "training": "chosen by the agent",
                    "custom_dimension": ["free-form", "preserved"],
                },
                "pivot_if": "held-out tool selection does not improve",
            },
        )
        submitted_model = self.run / "checkpoints/train_run_0001/model"
        submitted_model.mkdir(parents=True)
        self.write_json(
            self.run
            / "provenance/submissions/train_run_0001.submitted_ckpt_manifest.json",
            {
                "run_id": "evidence_fixture",
                "train_run_id": "train_run_0001",
                "submitted_path": str(submitted_model),
                "files": [],
            },
        )

        result = subprocess.run(
            ["python3", str(EXPORTER), "--run-dir", str(self.run)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        facts = json.loads(result.stdout)["observed_facts"]
        execution = facts["iterations"][0]["execution"]
        self.assertEqual(execution["completion_status"], "completed")
        self.assertEqual(execution["effective_exit_code"], 0)
        self.assertEqual(facts["status"], "submitted")
        self.assertEqual(
            facts["submitted_checkpoint"]["submitted_path"],
            "/run/checkpoints/train_run_0001/model",
        )
        intent = facts["iterations"][0]["declared_experiment"]["content"]
        self.assertEqual(
            intent["hypothesis"],
            "executable examples improve tool argument choice",
        )
        self.assertEqual(
            intent["intervention"]["custom_dimension"],
            ["free-form", "preserved"],
        )


    def test_declared_evaluation_observations_and_calibration_memory_are_exposed(self):
        def observation(observation_id, role, protocol_id, fingerprint, value):
            protocol = {
                "id": protocol_id,
                "role": role,
                "metric": {
                    "name": "accuracy",
                    "json_pointer": "/accuracy",
                    "direction": "higher",
                },
            }
            if role == "proxy":
                protocol["predicts"] = "full-v1"
            return {
                "schema_version": 1,
                "artifact_type": "declared_evaluation_observation",
                "observation_id": observation_id,
                "run_id": "evidence_fixture",
                "status": "completed",
                "checkpoint_identity": {
                    "kind": "registered_train_checkpoint",
                    "train_run_id": "train_run_0001",
                    "identity_sha256": "same-checkpoint",
                },
                "protocol": protocol,
                "protocol_fingerprint_sha256": fingerprint,
                "metric": {
                    "name": "accuracy",
                    "value": value,
                    "direction": "higher",
                    "json_pointer": "/accuracy",
                },
                "resource_usage": {"gpu_hours": 0.1},
            }

        self.write_json(
            self.run
            / "provenance/evaluation_runs/eval_run_0001/observation.json",
            observation("eval_run_0001", "proxy", "smoke-v1", "proxy-hash", 0.6),
        )
        self.write_json(
            self.run
            / "provenance/evaluation_runs/eval_run_0002/observation.json",
            observation("eval_run_0002", "target", "full-v1", "target-hash", 0.5),
        )
        result = subprocess.run(
            ["python3", str(EXPORTER), "--run-dir", str(self.run)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        evaluation = json.loads(result.stdout)["observed_facts"][
            "evaluation_evidence"
        ]
        self.assertEqual(evaluation["current_observation_count"], 2)
        memory = evaluation["memory"]
        self.assertEqual(memory["included_count"], 2)
        group = memory["proxy_calibration"]["groups"][0]
        self.assertEqual(group["statistics"]["paired_checkpoint_count"], 1)
        self.assertAlmostEqual(
            group["statistics"]["mean_proxy_minus_target"], 0.1
        )
        controls = memory["controlled_target_comparisons"]
        self.assertEqual(controls["comparison_count"], 0)
        self.assertEqual(controls["missing_base_control_count"], 1)
        self.assertTrue(
            evaluation["policy"]["undeclared_gpu_debug_is_not_retroactively_classified"]
        )
        self.assertTrue(
            evaluation["policy"][
                "target_improvement_requires_exact_base_control"
            ]
        )

    def test_operator_managed_baseline_joins_matching_full_target(self):
        source_path = "/run/references/operator_baselines/base.json"
        baseline = {
            "operator_supplied": True,
            "runtime_evaluation_forbidden": True,
            "model_id": "fixture-base",
            "protocol_id": "full-v1",
            "protocol_hash": "full-hash",
            "source_path": source_path,
            "scores": {"primary_score": 0.4},
        }
        config = json.loads((self.run / "task_config.json").read_text())
        config["candidate_policy"] = {
            "protocol_id": "full-v1",
            "protocol_hash": "full-hash",
            "runtime_base_evaluation_forbidden": True,
        }
        config["operator_supplied_base_baseline"] = baseline
        self.write_json(self.run / "task_config.json", config)
        self.write_json(
            self.run / "references/operator_baselines/base.json", baseline
        )
        self.write_json(
            self.run
            / "provenance/evaluation_runs/eval_run_0001/observation.json",
            {
                "schema_version": 1,
                "artifact_type": "declared_evaluation_observation",
                "observation_id": "eval_run_0001",
                "run_id": "evidence_fixture",
                "status": "completed",
                "checkpoint_identity": {
                    "kind": "registered_train_checkpoint",
                    "train_run_id": "train_run_0001",
                    "identity_sha256": "candidate-sha",
                },
                "protocol": {
                    "id": "full-v1-candidate-target",
                    "role": "target",
                    "metric": {
                        "name": "primary",
                        "json_pointer": "/primary_score",
                        "direction": "higher",
                    },
                    "parameters": {
                        "target_protocol_id": "full-v1",
                        "target_protocol_hash": "full-hash",
                        "scope": "full",
                        "limit_per_benchmark": None,
                    },
                },
                "protocol_fingerprint_sha256": "candidate-target-fingerprint",
                "metric": {
                    "name": "primary",
                    "value": 0.5,
                    "direction": "higher",
                    "json_pointer": "/primary_score",
                },
                "resource_usage": {"gpu_hours": 0.1},
            },
        )

        result = subprocess.run(
            ["python3", str(EXPORTER), "--run-dir", str(self.run)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        evaluation = json.loads(result.stdout)["observed_facts"][
            "evaluation_evidence"
        ]
        controls = evaluation["memory"]["controlled_target_comparisons"]
        self.assertEqual(controls["comparison_count"], 1)
        self.assertEqual(controls["missing_base_control_count"], 0)
        self.assertEqual(controls["operator_managed_comparison_count"], 1)
        comparison = controls["groups"][0]["comparisons"][0]
        self.assertEqual(
            comparison["base_control_kind"],
            "operator_supplied_host_managed_baseline",
        )
        self.assertAlmostEqual(comparison["candidate_minus_base"], 0.1)
        self.assertTrue(
            controls["interpretation_policy"][
                "operator_supplied_host_managed_baseline_allowed"
            ]
        )

    def test_operator_managed_baseline_does_not_join_protocol_drift(self):
        source_path = "/run/references/operator_baselines/base.json"
        baseline = {
            "operator_supplied": True,
            "model_id": "fixture-base",
            "protocol_id": "full-v1",
            "protocol_hash": "full-hash",
            "source_path": source_path,
            "scores": {"primary_score": 0.4},
        }
        config = json.loads((self.run / "task_config.json").read_text())
        config["candidate_policy"] = {
            "protocol_id": "full-v1",
            "protocol_hash": "full-hash",
        }
        config["operator_supplied_base_baseline"] = baseline
        self.write_json(self.run / "task_config.json", config)
        self.write_json(
            self.run / "references/operator_baselines/base.json", baseline
        )
        self.write_json(
            self.run
            / "provenance/evaluation_runs/eval_run_0001/observation.json",
            {
                "observation_id": "eval_run_0001",
                "run_id": "evidence_fixture",
                "status": "completed",
                "checkpoint_identity": {
                    "kind": "registered_train_checkpoint",
                    "identity_sha256": "candidate-sha",
                },
                "protocol": {
                    "id": "drifted-target",
                    "role": "target",
                    "metric": {
                        "name": "primary",
                        "json_pointer": "/primary_score",
                        "direction": "higher",
                    },
                    "parameters": {
                        "target_protocol_id": "full-v1",
                        "target_protocol_hash": "different-hash",
                        "scope": "full",
                        "limit_per_benchmark": None,
                    },
                },
                "protocol_fingerprint_sha256": "drifted-fingerprint",
                "metric": {
                    "name": "primary",
                    "value": 0.5,
                    "direction": "higher",
                    "json_pointer": "/primary_score",
                },
            },
        )
        result = subprocess.run(
            ["python3", str(EXPORTER), "--run-dir", str(self.run)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        controls = json.loads(result.stdout)["observed_facts"][
            "evaluation_evidence"
        ]["memory"]["controlled_target_comparisons"]
        self.assertEqual(controls["comparison_count"], 0)
        self.assertEqual(controls["missing_base_control_count"], 1)

    def test_nonfinite_external_usage_remains_unaccounted(self):
        self.write_jsonl(
            self.run / "provenance/external_gpu_operations.jsonl",
            [
                {
                    "request_id": "request-a",
                    "model": "/run/checkpoints/train_run_0001/model",
                    "resource_usage": {
                        "wall_seconds": float("nan"),
                        "active_gpus": 1,
                        "allocated_gpus": 1,
                        "active_gpu_hours": 0,
                        "allocated_gpu_hours": 0,
                    },
                }
            ],
        )
        result = subprocess.run(
            ["python3", str(EXPORTER), "--run-dir", str(self.run)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        external = json.loads(result.stdout)["observed_facts"][
            "external_evaluation_resources"
        ]
        self.assertEqual(external["totals"]["record_count"], 0)
        self.assertEqual(external["unaccounted_count"], 2)


if __name__ == "__main__":
    unittest.main()
