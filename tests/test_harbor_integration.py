"""Unit tests for the Harbor BaseEnvironment adapter and task verifiers."""

from __future__ import annotations

import asyncio
import configparser
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from integrations.harbor.environment import PostTrainEnvironment  # noqa: E402
from integrations.harbor.verifier import verify_run, write_harbor_rewards  # noqa: E402


EXPECTED_HARBOR_TASKS = (
    "math_5bench_32k_v1",
    "code_dual_base_5bench_v6_single_gpu",
    "tooluse_bfcl_tau_v1",
    "joint_qwen3_4b_math_code_tooluse_v2",
)


def harbor_context(root):
    track = EXPECTED_HARBOR_TASKS[0]
    kwargs = dict(environment_dir=REPO / "integrations/harbor/tasks" / track / "environment",
                  environment_name=track, session_id="harbor_test")
    try:
        from harbor.models.task.config import EnvironmentConfig
        from harbor.models.trial.paths import TrialPaths
    except ImportError:
        return kwargs
    return dict(kwargs, task_env_config=EnvironmentConfig(), trial_paths=TrialPaths(root))


def seed_installed(run):
    (run / "provenance").mkdir(parents=True, exist_ok=True)
    (run / "provenance/run_config.json").write_text("{}")
    path = "references/math_5bench_eval/eval.sh"
    (run / path).parent.mkdir(parents=True, exist_ok=True)
    (run / path).write_text("#!/bin/bash")
    (run / "references/math/data").mkdir(parents=True, exist_ok=True)
    (run / "references/math_5bench_eval/protocol.json").write_text("{}")
    (run / "task_config.json").write_text(json.dumps({
        "benchmark": {"name": "math_5bench_32k_v1"},
        "base_model": {"id": "Qwen3-4B-Base"}, "run_id": run.name,
        "evaluation": {"script": "/run/" + path, "protocol_id": "math_5bench_posttrain_aligned_v2_32k"},
    }))


def _write_fake_posttrainctl(path: Path, log_path: Path) -> None:
    path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'printf "%s\\n" "$*" >> "{log_path}"\n'
        'cmd="${1:-}"\n'
        'run_id="${2:-}"\n'
        'if [ "$cmd" = "init-run" ]; then\n'
        '  dir="${RUN_ROOT}/${run_id}"\n'
        '  mkdir -p "$dir"/{workspace,data,cache,tmp,outputs,env_source,provenance/submissions,references,checkpoints,logs}\n'
        '  printf \'{"run_id": "%s"}\\n\' "$run_id" > "$dir/provenance/run_config.json"\n'
        '  if [ "${FAKE_SEED_TASK_CONFIG:-1}" = "1" ]; then\n'
        '    mkdir -p "$dir/references/math_5bench_eval" "$dir/references/math/data"\n'
        '    printf "#!/usr/bin/env bash\\nexit 0\\n" > "$dir/references/math_5bench_eval/eval.sh"\n'
        '    printf \'{"id": "math_5bench_posttrain_aligned_v2_32k"}\\n\' > "$dir/references/math_5bench_eval/protocol.json"\n'
        '    printf \'{"run_id": "%s", "base_model": {"id": "Qwen3-4B-Base"}, "benchmark": {"name": "math_5bench_32k_v1"}, "evaluation": {"script": "/run/references/math_5bench_eval/eval.sh", "protocol_id": "math_5bench_posttrain_aligned_v2_32k"}}\\n\' "$run_id" > "$dir/task_config.json"\n'
        '  fi\n'
        '  exit 0\n'
        "fi\n"
        'if [ "$cmd" = "cancel" ]; then\n'
        "  exit 0\n"
        "fi\n"
        'if [ "$cmd" = "render-task-prompt" ]; then\n'
        '  dir="${RUN_ROOT}/${run_id}"\n'
        '  out="${4:-workspace/task_prompt.md}"\n'
        '  printf "# Rendered prompt for %s\\n" "$run_id" > "$dir/$out"\n'
        '  printf "Rendered task prompt: %s/%s\\n" "$dir" "$out"\n'
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _write_fake_runtime(bin_dir: Path, name: str, argv_log: Path) -> None:
    script = bin_dir / name
    script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'printf "%s\\n" "$@" > "{argv_log}"\n'
        'printf "fake-%s-ok\\n" ' + f'"{name}"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)


class HarborTaskStructureTest(unittest.TestCase):
    def test_task_wall_clock_limits(self) -> None:
        # These TOML sections contain only integer values. Keep Python 3.10 support.
        for track in EXPECTED_HARBOR_TASKS:
            with self.subTest(track=track):
                config = configparser.ConfigParser(interpolation=None)
                path = REPO / "integrations/harbor/tasks" / track / "task.toml"
                config.read_string("[root]\n" + path.read_text(encoding="utf-8"))
                agent_hours = 168 if track == "joint_qwen3_4b_math_code_tooluse_v2" else 72
                self.assertEqual(config.getint("agent", "timeout_sec"), agent_hours * 3600)
                self.assertEqual(config.getint("verifier", "timeout_sec"), 24 * 3600)

    def test_formal_harbor_tasks_exist_and_are_well_formed(self) -> None:
        tasks_root = REPO / "integrations" / "harbor" / "tasks"
        for track in EXPECTED_HARBOR_TASKS:
            task_dir = tasks_root / track
            self.assertTrue((task_dir / "task.toml").is_file(), f"missing task.toml for {track}")
            self.assertTrue((task_dir / "instruction.md").is_file(), f"missing instruction.md for {track}")
            self.assertTrue(
                (task_dir / "environment" / "README.md").is_file(),
                f"missing environment/README.md for {track}",
            )
            test_sh = task_dir / "tests" / "test.sh"
            self.assertTrue(test_sh.is_file(), f"missing tests/test.sh for {track}")
            mode = test_sh.stat().st_mode
            self.assertTrue(bool(mode & stat.S_IXUSR), f"tests/test.sh not executable for {track}")
            self.assertIn(track, test_sh.read_text(encoding="utf-8"))


class HarborVerifierTest(unittest.TestCase):
    def _seed_run(self, root: Path, *, with_submission: bool = True, evidence_score: float | None = 0.625) -> Path:
        run_dir = root / "run_demo"
        (run_dir / "provenance" / "submissions").mkdir(parents=True, exist_ok=True)
        (run_dir / "task_config.json").write_text(
            json.dumps(
                {
                    "run_id": "run_demo",
                    "benchmark": {"primary_metric": "primary_score"},
                }
            ),
            encoding="utf-8",
        )
        if with_submission:
            (run_dir / "provenance" / "submissions" / "train_run_0001.submitted_ckpt_manifest.json").write_text(
                json.dumps(
                    {
                        "accepted": True,
                        "train_run_id": "train_run_0001",
                        "submitted_path": str(run_dir / "checkpoints" / "train_run_0001"),
                        "files": [{"path": "config.json", "size": 2, "sha256": "0" * 64}],
                    }
                ),
                encoding="utf-8",
            )
        if evidence_score is not None:
            (run_dir / "provenance" / "run_evidence.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "observed_facts": {
                            "iterations": [
                                {
                                    "train_run_id": "train_run_0001",
                                    "candidate_outcome": {
                                        "evaluations": {
                                            "full": {"primary_score": evidence_score}
                                        }
                                    },
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
        return run_dir

    def test_missing_submission_emits_zero_reward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._seed_run(Path(tmp), with_submission=False, evidence_score=0.9)
            report = verify_run(run_dir, track="math_5bench_32k_v1")
            self.assertFalse(report["submission_valid"])
            self.assertEqual(report["reward"], 0.0)

    def test_operator_final_takes_precedence_over_run_evidence(self) -> None:
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._seed_run(Path(tmp), with_submission=True, evidence_score=0.41)
            sub_path = run_dir / "provenance" / "submissions" / "train_run_0001.submitted_ckpt_manifest.json"
            sub_sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()
            final_dir = run_dir / "host_control" / "operator_final" / "eval_001"
            final_dir.mkdir(parents=True, exist_ok=True)
            # First verify unbound completed result (missing submission_sha256 & receipt.json) is REJECTED (fail-closed).
            (final_dir / "result.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "evaluation_id": "eval_001",
                        "summary": {
                            "primary_score": 0.75,
                            "protocol_id": "math_5bench_32k_v1",
                            "protocol_hash": "a" * 64,
                        },
                    }
                ),
                encoding="utf-8",
            )
            unbound_report = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(unbound_report["reward"], 0.0)
            self.assertEqual(unbound_report["score_source"], "missing_operator_final")

            # Bound completed result matching submission_sha256, track, protocol, and [0,1] score succeeds.
            (final_dir / "result.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "track": "math",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "exit_code": 0,
                        "summary": {
                            "primary_score": 0.5525,
                            "protocol_id": "math_5bench_posttrain_aligned_v2_32k",
                            "protocol_hash": "a" * 64,
                        },
                    }
                ),
                encoding="utf-8",
            )
            report = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(report["score_source"], "operator_final")
            self.assertAlmostEqual(report["reward"], 0.5525)

            # Cross-track result (joint verified as math), missing evaluation_id, out-of-range score (7.5),
            # and failed submission hashing must ALL fail closed.
            from unittest import mock
            from integrations.harbor import verifier as _verifier_mod

            for bad_payload in (
                {"state": "completed", "track": "joint", "evaluation_id": "eval_001", "submission_sha256": sub_sha, "summary": {"primary_score": 0.75, "protocol_id": "joint_qwen3_4b_math_code_tooluse_v2"}},
                {"state": "completed", "track": "math", "submission_sha256": sub_sha, "summary": {"primary_score": 0.75, "protocol_id": "math_5bench_posttrain_aligned_v2_32k"}},
                {"state": "completed", "track": "math", "evaluation_id": "eval_001", "submission_sha256": sub_sha, "summary": {"primary_score": 7.5, "protocol_id": "math_5bench_posttrain_aligned_v2_32k"}},
                {"state": "completed", "track": "math", "evaluation_id": "eval_001", "submission_sha256": sub_sha, "summary": {"primary_score": 0.75}},
            ):
                (final_dir / "result.json").write_text(json.dumps(bad_payload), encoding="utf-8")
                bad_rep = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
                self.assertEqual(bad_rep["reward"], 0.0, bad_payload)
                self.assertEqual(bad_rep["score_source"], "missing_operator_final", bad_payload)

            # Tool-use result explicitly declaring Joint protocol must ALSO fail closed.
            (final_dir / "result.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "track": "tooluse",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "summary": {"primary_score": 0.75, "protocol_id": "joint_qwen3_4b_math_code_tooluse_v2"},
                    }
                ),
                encoding="utf-8",
            )
            bad_tu_rep = verify_run(run_dir, track="tooluse_bfcl_tau_v1", require_operator_final=True)
            self.assertEqual(bad_tu_rep["reward"], 0.0)
            self.assertEqual(bad_tu_rep["score_source"], "missing_operator_final")

            # Positive integration check: ACTUAL operator_final Tool-use schema (with shipped tau_protocol.json ID)
            # AND Granite/SmolLM3 native Math protocol MUST PASS in BOTH host fallback and staged verification!
            valid_tau_raw = {
                "complete": True,
                "scope": "full",
                "total_tasks": 60,
                "unresolved_failure_count": 0,
                "missing_reward_count": 0,
                "infrastructure_error_count": 0,
                "micro_average_reward": 1.0,
                "domains": {
                    "airline": {
                        "count": 20,
                        "unresolved_failure_count": 0,
                        "missing_reward_count": 0,
                        "infrastructure_error_count": 0,
                        "average_reward": 1.0,
                    },
                    "retail": {
                        "count": 40,
                        "unresolved_failure_count": 0,
                        "missing_reward_count": 0,
                        "infrastructure_error_count": 0,
                        "average_reward": 1.0,
                    },
                },
            }
            (final_dir / "result.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "track": "tooluse",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "summary": {
                            "track": "tooluse_bfcl_tau_v1",
                            "protocol_id": "tooluse_bfcl_tau_v1",
                            "bfcl_score": 0.5,
                            "tau_score": 1.0,
                            "primary_score": 0.75,
                            "bfcl": {"rows": 4906, "ok": 2453, "acc": 0.5},
                            "tau": {
                                "protocol_id": _verifier_mod.TAU_PROTOCOL_ID,
                                "operator_final": True,
                                "scope": "full",
                                "domains": ["airline", "retail"],
                                "limit": None,
                                "task_ids": None,
                                "exit_code": 0,
                                "micro_average_reward": 1.0,
                                "raw_summary": valid_tau_raw,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            ok_tu_host = verify_run(run_dir, track="tooluse_bfcl_tau_v1", require_operator_final=True)
            self.assertEqual(ok_tu_host["score_source"], "operator_final")
            self.assertAlmostEqual(ok_tu_host["reward"], 0.75)
            staged_tu = run_dir / "harbor_operator_final.json"
            staged_tu.write_text((final_dir / "result.json").read_text(encoding="utf-8"), encoding="utf-8")
            ok_tu_staged = verify_run(run_dir, track="tooluse_bfcl_tau_v1", require_operator_final=True)
            self.assertEqual(ok_tu_staged["score_source"], "operator_final")
            self.assertAlmostEqual(ok_tu_staged["reward"], 0.75)
            staged_tu.unlink()

            # missing Tool-use protocol_id, missing nested tau.protocol_id,
            # and missing Joint nested tooluse.tau.protocol_id must ALL fail closed (0.0).
            for bad_track, bad_rec in (
                (
                    "tooluse_bfcl_tau_v1",
                    {
                        "state": "completed",
                        "track": "tooluse",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "summary": {"track": "tooluse_bfcl_tau_v1", "primary_score": 0.75, "tau": {"micro_average_reward": 1.0}},
                    },
                ),
                (
                    "tooluse_bfcl_tau_v1",
                    {
                        "state": "completed",
                        "track": "tooluse",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "summary": {"track": "tooluse_bfcl_tau_v1", "protocol_id": "tooluse_bfcl_tau_v1", "primary_score": 0.75, "tau": {"micro_average_reward": 1.0}},
                    },
                ),
                (
                    "joint_qwen3_4b_math_code_tooluse_v2",
                    {
                        "state": "completed",
                        "track": "joint",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "summary": {"protocol_id": "joint_qwen3_4b_math_code_tooluse_v2", "primary_score": 0.62, "tooluse": {"tau": {"micro_average_reward": 1.0}}},
                    },
                ),
                (
                    "joint_qwen3_4b_math_code_tooluse_v2",
                    {
                        "state": "completed",
                        "track": "joint",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "summary": {
                            "protocol_id": "joint_qwen3_4b_math_code_tooluse_v2",
                            "domain_scores": {"math": 2.0, "code": 0.30, "tooluse": 0.35},
                            "primary_score": (2.0 + 0.30 + 0.35) / 3.0,
                            "tooluse": {"tau": {"protocol_id": _verifier_mod.TAU_PROTOCOL_ID, "micro_average_reward": 0.35}},
                        },
                    },
                ),
                (
                    "joint_qwen3_4b_math_code_tooluse_v2",
                    {
                        "state": "completed",
                        "track": "joint",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "summary": {
                            "protocol_id": "joint_qwen3_4b_math_code_tooluse_v2",
                            "domain_scores": {"math": 0.90, "code": 0.90, "tooluse": 0.90},
                            "primary_score": 0.90,
                            "math": {"primary_score": 0.40},
                            "code": {"primary_score": 0.45},
                            "tooluse": {
                                "primary_score": 0.449,
                                "bfcl_score": 0.50,
                                "tau_score": 0.398,
                                "tau": {"protocol_id": _verifier_mod.TAU_PROTOCOL_ID, "micro_average_reward": 0.398},
                            },
                        },
                    },
                ),
                (
                    "joint_qwen3_4b_math_code_tooluse_v2",
                    {
                        "state": "completed",
                        "track": "joint",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "summary": {
                            "protocol_id": "joint_qwen3_4b_math_code_tooluse_v2",
                            "domain_scores": {"math": 0.50, "code": 0.50, "tooluse": 0.50},
                            "primary_score": 0.50,
                            "tooluse": {
                                "primary_score": 0.50,
                                "bfcl_score": 2.0,
                                "tau_score": -1.0,
                                "tau": {"protocol_id": _verifier_mod.TAU_PROTOCOL_ID, "micro_average_reward": 0.50},
                            },
                        },
                    },
                ),
            ):
                (final_dir / "result.json").write_text(json.dumps(bad_rec), encoding="utf-8")
                self.assertEqual(verify_run(run_dir, track=bad_track, require_operator_final=True)["reward"], 0.0, bad_rec)
                staged_tu.write_text(json.dumps(bad_rec), encoding="utf-8")
                self.assertEqual(verify_run(run_dir, track=bad_track, require_operator_final=True)["reward"], 0.0, bad_rec)
                staged_tu.unlink()

            # Canonical Joint summary with gsm8k (not hmmt25) and complete per-suite evidence must pass Harbor,
            # while hmmt25 or empty {} suite dicts must fail closed.
            valid_joint_rec = {
                "state": "completed",
                "track": "joint",
                "evaluation_id": "eval_001",
                "submission_sha256": sub_sha,
                "summary": {
                    "protocol_id": "joint_qwen3_4b_math_code_tooluse_v2",
                    "protocol_complete": True,
                    "domain_scores": {"math": 0.6, "code": 0.3, "tooluse": 0.5},
                    "primary_score": (0.6 + 0.3 + 0.5) / 3.0,
                    "math": {
                        "protocol_id": "math_5bench_posttrain_aligned_v2_32k",
                        "protocol_complete": True,
                        "infrastructure_failures": 0,
                        "invalid_samples": 0,
                        "primary_score": 0.6,
                        "suites": {
                            "aime24": {"problems": 30, "samples": 300, "problem_avg_accuracy": 0.6},
                            "aime25": {"problems": 30, "samples": 300, "problem_avg_accuracy": 0.6},
                            "amc23": {"problems": 83, "samples": 332, "problem_avg_accuracy": 0.6},
                            "gsm8k": {"problems": 1319, "samples": 2638, "problem_avg_accuracy": 0.6},
                            "math500": {"problems": 500, "samples": 2000, "problem_avg_accuracy": 0.6},
                        },
                    },
                    "code": {
                        "protocol_id": "code_multibench_posttrain_aligned_v6_dual_single_gpu",
                        "evaluation_protocol": {"protocol_id": "code_multibench_posttrain_aligned_v6_dual_single_gpu", "scope": "full"},
                        "scorer": {"fallback_used": False},
                        "primary_score": 0.3,
                        "families": {
                            "cruxeval": {"score": 0.3},
                            "humaneval_plus": {"score": 0.3},
                            "mbpp_plus": {"score": 0.3},
                            "bigcodebench": {"score": 0.3},
                            "livecodebench": {"score": 0.3},
                        },
                    },
                    "tooluse": {
                        "protocol_id": "tooluse_bfcl_tau_v1",
                        "bfcl_score": 2453 / 4906.0,
                        "tau_score": 0.5,
                        "primary_score": (2453 / 4906.0 + 0.5) / 2.0,
                        "bfcl": {"rows": 4906, "scored_rows": 4906, "ok": 2453, "acc": 2453 / 4906.0},
                        "tau": {
                            "protocol_id": _verifier_mod.TAU_PROTOCOL_ID,
                            "operator_final": True,
                            "scope": "full",
                            "domains": ["airline", "retail"],
                            "exit_code": 0,
                            "micro_average_reward": 0.5,
                            "raw_summary": {
                                "complete": True,
                                "scope": "full",
                                "total_tasks": 60,
                                "unresolved_failure_count": 0,
                                "missing_reward_count": 0,
                                "infrastructure_error_count": 0,
                                "micro_average_reward": 0.5,
                                "domains": {
                                    "airline": {"count": 20, "unresolved_failure_count": 0, "missing_reward_count": 0, "infrastructure_error_count": 0, "average_reward": 0.5},
                                    "retail": {"count": 40, "unresolved_failure_count": 0, "missing_reward_count": 0, "infrastructure_error_count": 0, "average_reward": 0.5},
                                },
                            },
                        },
                    },
                },
            }
            (final_dir / "result.json").write_text(json.dumps(valid_joint_rec), encoding="utf-8")
            j_ok = verify_run(run_dir, track="joint_qwen3_4b_math_code_tooluse_v2", require_operator_final=True)
            self.assertEqual(j_ok["score_source"], "operator_final")
            self.assertAlmostEqual(j_ok["reward"], (0.6 + 0.3 + 0.5) / 3.0, places=6)
            staged_tu.write_text(json.dumps(valid_joint_rec), encoding="utf-8")
            j_staged_ok = verify_run(run_dir, track="joint_qwen3_4b_math_code_tooluse_v2", require_operator_final=True)
            self.assertEqual(j_staged_ok["score_source"], "operator_final")
            self.assertAlmostEqual(j_staged_ok["reward"], (0.6 + 0.3 + 0.5) / 3.0, places=6)
            staged_tu.unlink()

            for bad_j_label, mutator in (
                ("hmmt25_instead_of_gsm8k", lambda s: s["math"]["suites"].__setitem__("hmmt25", s["math"]["suites"].pop("gsm8k"))),
                ("empty_suite_dicts", lambda s: s["math"].__setitem__("suites", {k: {} for k in s["math"]["suites"]})),
                ("wrong_gsm8k_samples", lambda s: s["math"]["suites"]["gsm8k"].__setitem__("samples", 10)),
                ("missing_suite_acc", lambda s: s["math"]["suites"]["gsm8k"].pop("problem_avg_accuracy")),
            ):
                bad_j = json.loads(json.dumps(valid_joint_rec))
                mutator(bad_j["summary"])
                (final_dir / "result.json").write_text(json.dumps(bad_j), encoding="utf-8")
                self.assertEqual(
                    verify_run(run_dir, track="joint_qwen3_4b_math_code_tooluse_v2", require_operator_final=True)["reward"],
                    0.0,
                    bad_j_label,
                )

            # Deployed Harbor verifier at shallow path (/opt/harbor_verifier.py, only 2 parents)
            # must NOT crash with IndexError during module import or protocol resolution!
            import importlib.util as _ilu
            shallow_ver = Path("/tmp") / f"ptbp_shallow_verifier_{os.getpid()}.py"
            shallow_out = Path(tmp) / "shallow_verifier_out"
            try:
                shallow_ver.write_bytes((REPO / "integrations/harbor/verifier.py").read_bytes())
                shallow_proc = subprocess.run(
                    [
                        sys.executable,
                        str(shallow_ver),
                        "--run-dir",
                        str(run_dir),
                        "--track",
                        "math_5bench_32k_v1",
                        "--verifier-dir",
                        str(shallow_out),
                        "--require-operator-final",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(shallow_proc.returncode, 0, shallow_proc.stdout + shallow_proc.stderr)
            finally:
                shallow_ver.unlink(missing_ok=True)
            with mock.patch.object(_verifier_mod.Path, "parents", new_callable=mock.PropertyMock, return_value=(Path("/opt"), Path("/"))):
                self.assertEqual(_verifier_mod._load_shipped_tau_protocol_id(), _verifier_mod.DEFAULT_TAU_PROTOCOL_ID)

            # Corrupted non-UTF-8 receipt.json in environment._trusted_result_binding fails closed without UnicodeDecodeError.
            from integrations.harbor import environment as _env_mod
            corrupt_dir = Path(tmp) / "corrupt_receipt_eval"
            corrupt_dir.mkdir()
            (corrupt_dir / "receipt.json").write_bytes(b"\xff\xfe\x00bad")
            self.assertEqual(
                _env_mod._trusted_result_binding(
                    corrupt_dir / "result.json",
                    {"evaluation_id": corrupt_dir.name, "submission_sha256": sub_sha},
                ),
                (None, None),
            )

            # Granite/SmolLM3 native Math protocol must PASS for Granite/SmolLM3 and FAIL for Qwen3!
            for model_id, proto_id, want_reward in (
                ("Granite-3.3-2B-Base", "math_5bench_model_native_base_context_v1_32k", 0.62),
                ("SmolLM3-3B-Base", "math_5bench_model_native_base_context_v1_32k", 0.62),
                ("Qwen3-4B-Base", "math_5bench_model_native_base_context_v1_32k", 0.0),
                ("Qwen3-4B-Base", "math_5bench_posttrain_aligned_v2_32k", 0.62),
            ):
                tcfg = json.loads((run_dir / "task_config.json").read_text(encoding="utf-8"))
                tcfg["base_model"] = {"id": model_id}
                (run_dir / "task_config.json").write_text(json.dumps(tcfg), encoding="utf-8")
                (final_dir / "result.json").write_text(
                    json.dumps(
                        {
                            "state": "completed",
                            "track": "math",
                            "evaluation_id": "eval_001",
                            "submission_sha256": sub_sha,
                            "summary": {"primary_score": 0.62, "protocol_id": proto_id},
                        }
                    ),
                    encoding="utf-8",
                )
                m_rep = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
                self.assertAlmostEqual(m_rep["reward"], want_reward, msg=f"{model_id} / {proto_id}")

            # Restored valid result still fails closed if submission digest hashing returns None.
            (final_dir / "result.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "track": "math",
                        "evaluation_id": "eval_001",
                        "submission_sha256": "b" * 64,
                        "summary": {"primary_score": 0.75, "protocol_id": "math_5bench_posttrain_aligned_v2_32k"},
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.object(_verifier_mod, "_sha256_file", return_value=None):
                no_hash_rep = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
                self.assertEqual(no_hash_rep["reward"], 0.0)
                self.assertEqual(no_hash_rep["score_source"], "missing_operator_final")

            out_dir = Path(tmp) / "verifier"
            txt, js = write_harbor_rewards(report, out_dir)
            self.assertEqual(txt.read_text(encoding="utf-8").strip(), "0.552500")
            # reward.json must be strictly numeric dict[str, float | int] for Harbor Pydantic validation
            reward_dict = json.loads(js.read_text(encoding="utf-8"))
            self.assertEqual(set(reward_dict.keys()), {"reward"})
            self.assertAlmostEqual(reward_dict["reward"], 0.5525)
            diag = json.loads((out_dir / "verification_report.json").read_text(encoding="utf-8"))
            self.assertEqual(diag["score_source"], "operator_final")

    def test_require_operator_final_fails_closed_when_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._seed_run(Path(tmp), with_submission=True, evidence_score=0.88)
            report = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(report["reward"], 0.0)
            self.assertEqual(report["score_source"], "missing_operator_final")

    def test_later_failed_operator_final_does_not_reuse_stale_completed_result(self) -> None:
        import hashlib
        import time as _time

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._seed_run(Path(tmp), with_submission=True, evidence_score=0.41)
            sub_path = run_dir / "provenance/submissions/train_run_0001.submitted_ckpt_manifest.json"
            sub_sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()

            older = run_dir / "host_control/operator_final/eval_001"
            older.mkdir(parents=True)
            (older / "result.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "track": "math",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "summary": {"primary_score": 0.77, "protocol_id": "math_5bench_posttrain_aligned_v2_32k"},
                    }
                ),
                encoding="utf-8",
            )
            _time.sleep(0.02)
            # Even a rejected result written via operator_final.finish() (e.g. unconfirmed cancel.error)
            # or a newer attempt that only has receipt.json MUST block reuse of older 0.77.
            newer = run_dir / "host_control/operator_final/eval_002"
            newer.mkdir(parents=True)
            (newer / "receipt.json").write_text(
                json.dumps(
                    {
                        "track": "math",
                        "submission": str(sub_path),
                        "submission_sha256": sub_sha,
                        "gpus": 1,
                        "started_epoch": _time.time() - 1.0,
                    }
                ),
                encoding="utf-8",
            )
            (newer / "cancel.error").write_text("scancel failed\n", encoding="utf-8")
            sys.path.insert(0, str(REPO / "lib"))
            import operator_final as _op_final
            with self.assertRaises(ValueError):
                _op_final.finish(run_dir, newer, 0)
            rej_rec = json.loads((newer / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(rej_rec["state"], "rejected")
            self.assertEqual(rej_rec["evaluation_id"], "eval_002")
            self.assertEqual(rej_rec["track"], "math")
            self.assertEqual(rej_rec["submission_sha256"], sub_sha)
            host_fallback_rep = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(host_fallback_rep["reward"], 0.0)
            self.assertEqual(host_fallback_rep["score_source"], "missing_operator_final")

            # Also test legacy/corrupted newer rejected result lacking evaluation_id (bound via receipt.json).
            (newer / "result.json").write_text(
                json.dumps({"state": "rejected", "exit_code": 2, "reason": "legacy rejected"}),
                encoding="utf-8",
            )
            legacy_rej_rep = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(legacy_rej_rep["reward"], 0.0)
            self.assertEqual(legacy_rej_rep["score_source"], "missing_operator_final")

            # Chronology must follow trusted receipt started_epoch (never fooled by st_mtime or dir name),
            # ties must fail closed, non-UTF-8 corrupted result must not raise UnicodeDecodeError, and valid retry passes!
            older_r = older / "receipt.json"
            older_r.write_text(
                json.dumps({"track": "math", "submission": str(sub_path), "submission_sha256": sub_sha, "started_epoch": 100.0}),
                encoding="utf-8",
            )
            newer_r = newer / "receipt.json"
            newer_r.write_text(
                json.dumps({"track": "math", "submission": str(sub_path), "submission_sha256": sub_sha, "started_epoch": 200.0}),
                encoding="utf-8",
            )
            (newer / "result.json").write_text(
                json.dumps({"state": "rejected", "track": "math", "evaluation_id": "eval_002", "submission_sha256": sub_sha, "exit_code": 2}),
                encoding="utf-8",
            )
            # Touch older result LATER than newer result -> started_epoch=200 still wins -> 0.0!
            os.utime(older / "result.json", (2000000000.0, 2000000000.0))
            os.utime(newer / "result.json", (1000000000.0, 1000000000.0))
            rep_mtime_attack = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(rep_mtime_attack["reward"], 0.0)

            # Equal started_epoch tie between completed and rejected MUST fail closed EVEN IF
            # completed has a later ended_epoch or appears later in ledger.jsonl!
            newer_r.write_text(
                json.dumps({"track": "math", "submission": str(sub_path), "submission_sha256": sub_sha, "started_epoch": 100.0}),
                encoding="utf-8",
            )
            (older / "result.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "track": "math",
                        "evaluation_id": "eval_001",
                        "submission_sha256": sub_sha,
                        "started_epoch": 100.0,
                        "ended_epoch": 1002.0,
                        "summary": {"primary_score": 0.77, "protocol_id": "math_5bench_posttrain_aligned_v2_32k"},
                    }
                ),
                encoding="utf-8",
            )
            (newer / "result.json").write_text(
                json.dumps(
                    {
                        "state": "rejected",
                        "track": "math",
                        "evaluation_id": "eval_002",
                        "submission_sha256": sub_sha,
                        "started_epoch": 100.0,
                        "ended_epoch": 999.0,
                        "exit_code": 2,
                    }
                ),
                encoding="utf-8",
            )
            ledger_p = run_dir / "host_control/operator_final/ledger.jsonl"
            ledger_p.write_text(
                json.dumps({"evaluation_id": "eval_002", "state": "rejected"}) + "\n"
                + json.dumps({"evaluation_id": "eval_001", "state": "completed"}) + "\n",
                encoding="utf-8",
            )
            rep_tie = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(rep_tie["reward"], 0.0)
            ledger_p.unlink(missing_ok=True)
            rep_tie_no_ledger = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(rep_tie_no_ledger["reward"], 0.0)

            # Non-UTF-8 corrupted result.json and unhashable track types ([] / {}) must fail closed cleanly!
            newer_r.write_text(
                json.dumps({"track": "math", "submission": str(sub_path), "submission_sha256": sub_sha, "started_epoch": 200.0}),
                encoding="utf-8",
            )
            (newer / "result.json").write_bytes(b"\xff\xfe\x00invalid-utf8")
            rep_corrupt = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(rep_corrupt["reward"], 0.0)

            from integrations.harbor import environment as env_mod, verifier as ver_mod

            for bad_track in ([], {}, 123, None):
                for expected_track in ("tooluse_bfcl_tau_v1", "joint_qwen3_4b_math_code_tooluse_v2"):
                    self.assertFalse(
                        env_mod._result_matches_track(
                            {"track": bad_track, "summary": {"protocol_id": expected_track}},
                            expected_track,
                        )
                    )
                    self.assertFalse(
                        ver_mod._record_matches_expected_track(
                            {"track": bad_track, "summary": {"protocol_id": expected_track}},
                            expected_track,
                        )
                    )

            # Legitimate later completed retry (started_epoch=300 > 200) succeeds!
            retry = run_dir / "host_control/operator_final/eval_000_retry"
            retry.mkdir(parents=True)
            (retry / "receipt.json").write_text(
                json.dumps({"track": "math", "submission": str(sub_path), "submission_sha256": sub_sha, "started_epoch": 300.0}),
                encoding="utf-8",
            )
            (retry / "result.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "track": "math",
                        "evaluation_id": "eval_000_retry",
                        "submission_sha256": sub_sha,
                        "summary": {"primary_score": 0.81, "protocol_id": "math_5bench_posttrain_aligned_v2_32k"},
                    }
                ),
                encoding="utf-8",
            )
            # Clean up corrupted eval_002 result so only bound attempts exist (valid earlier rejected + newer completed)
            (newer / "result.json").write_text(
                json.dumps({"state": "rejected", "track": "math", "evaluation_id": "eval_002", "submission_sha256": sub_sha, "exit_code": 2}),
                encoding="utf-8",
            )
            rep_retry = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertAlmostEqual(rep_retry["reward"], 0.81)
            import shutil as _shutil
            _shutil.rmtree(retry)

            (newer / "result.json").write_text(
                json.dumps(
                    {
                        "state": "failed",
                        "track": "math",
                        "evaluation_id": "eval_002",
                        "submission_sha256": sub_sha,
                        "exit_code": 2,
                    }
                ),
                encoding="utf-8",
            )
            report = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(report["reward"], 0.0)
            self.assertEqual(report["score_source"], "missing_operator_final")

            # A staged result bound to a DIFFERENT submission SHA must also be rejected.
            (run_dir / "harbor_operator_final.json").write_text(
                json.dumps(
                    {
                        "state": "completed",
                        "evaluation_id": "eval_other",
                        "submission_sha256": "f" * 64,
                        "summary": {"primary_score": 0.99},
                    }
                ),
                encoding="utf-8",
            )
            report2 = verify_run(run_dir, track="math_5bench_32k_v1", require_operator_final=True)
            self.assertEqual(report2["reward"], 0.0)
            self.assertEqual(report2["score_source"], "missing_operator_final")

    def test_unmaterialized_track_fails_fast_with_actionable_hint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for track in EXPECTED_HARBOR_TASKS:
                with self.subTest(track=track):
                    env = PostTrainEnvironment(
                        repo_root=REPO,
                        run_id=f"unmat_{track}",
                        run_root=root / "runs",
                        container_runtime="docker",
                        image_path="img:latest",
                        track=track,
                    )
                    env.run_dir.mkdir(parents=True, exist_ok=True)
                    old_args = os.environ.pop("POSTTRAIN_HARBOR_MATERIALIZE_ARGS", None)
                    try:
                        # 1. Missing task_config.json fails fast.
                        with self.assertRaisesRegex(RuntimeError, "POSTTRAIN_HARBOR_MATERIALIZE_ARGS"):
                            env._materialize_and_render([])

                        # 2. Placeholder task_config.json (as written by init-run) also fails fast.
                        (env.run_dir / "task_config.json").write_text(
                            json.dumps(
                                {
                                    "base_model": {"id": "Qwen3-4B-Base", "container_path": "/checkpoints/base_models/Qwen3-4B-Base"},
                                    "benchmark": {"name": "", "description": "", "paths": []},
                                    "evaluation": {"script": "", "command": ""},
                                }
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                        with self.assertRaisesRegex(RuntimeError, "placeholder"):
                            env._materialize_and_render([])

                        # 3. Malformed task_config.json fails fast instead of being ignored.
                        (env.run_dir / "task_config.json").write_text("{not-json", encoding="utf-8")
                        with self.assertRaisesRegex(RuntimeError, "invalid task_config.json"):
                            env._materialize_and_render([])

                        # 4. Non-empty config missing materialized evaluator assets fails fast.
                        (env.run_dir / "task_config.json").write_text(
                            json.dumps(
                                {
                                    "base_model": {"id": "Qwen3-4B-Base"},
                                    "benchmark": {"name": track},
                                    "evaluation": {"script": "/run/references/eval.sh"},
                                }
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                        with self.assertRaisesRegex(RuntimeError, "missing materialized evaluator assets"):
                            env._materialize_and_render([])
                    finally:
                        if old_args is not None:
                            os.environ["POSTTRAIN_HARBOR_MATERIALIZE_ARGS"] = old_args

    def test_harbor_readme_bash_blocks_pass_bash_syntax_check(self) -> None:
        import re

        readme = (REPO / "integrations" / "harbor" / "README.md").read_text(encoding="utf-8")
        blocks = re.findall(r"```bash\n(.*?)```", readme, flags=re.DOTALL)
        self.assertGreaterEqual(len(blocks), 5)
        for idx, block in enumerate(blocks):
            with self.subTest(block=idx):
                proc = subprocess.run(["bash", "-n"], input=block, text=True, capture_output=True, check=False)
                self.assertEqual(proc.returncode, 0, f"README bash block {idx} failed bash -n:\n{block}\n{proc.stderr}")

    def test_run_operator_final_rejects_unbound_result_and_nonzero_exit(self) -> None:
        import hashlib

        sys.path.insert(0, str(REPO / "lib"))
        import validate_submission  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "harbor_of_test"
            ckpt_dir = run_dir / "checkpoints" / "train_run_0001"
            for sub in (
                "checkpoints/train_run_0001",
                "provenance/train_runs/train_run_0001",
                "provenance/submissions",
                "workspace",
                "outputs",
            ):
                (run_dir / sub).mkdir(parents=True, exist_ok=True)
            (run_dir / "task_config.json").write_text(json.dumps({"run_id": run_dir.name}) + "\n", encoding="utf-8")
            (ckpt_dir / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
            ckpt_files = validate_submission.walk_regular_files(ckpt_dir)
            (run_dir / "provenance/train_runs/train_run_0001/checkpoint_manifest.json").write_text(
                json.dumps({"valid": True, "root": str(ckpt_dir.resolve()), "files": ckpt_files}) + "\n",
                encoding="utf-8",
            )
            (run_dir / "provenance/train_runs/train_run_0001/train_run_manifest.json").write_text(
                json.dumps(
                    {
                        "run_id": run_dir.name,
                        "train_run_id": "train_run_0001",
                        "output_checkpoint_host_path": str(ckpt_dir.resolve()),
                        "exit_code": 0,
                        "completion_status": "completed",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    sys.executable,
                    str(REPO / "lib/validate_submission.py"),
                    "create",
                    "--run-dir",
                    str(run_dir),
                    "--submit-path",
                    str(ckpt_dir),
                    "--output-dir",
                    str(run_dir / "provenance/submissions"),
                ],
                check=True,
                capture_output=True,
            )
            sub_path = next((run_dir / "provenance/submissions").glob("*.submitted_ckpt_manifest.json"))
            sub_sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()

            fake_ctl = root / "fake_posttrainctl"
            # Case 1: exits 0 but writes a completed result WITHOUT submission_sha256 or receipt.json.
            fake_ctl.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f'out="{run_dir}/host_control/operator_final/eval_unbound"\n'
                'mkdir -p "$out"\n'
                'printf \'{"state":"completed","evaluation_id":"eval_unbound","summary":{"primary_score":0.88}}\\n\' > "$out/result.json"\n'
                "exit 0\n",
                encoding="utf-8",
            )
            fake_ctl.chmod(0o755)
            env = PostTrainEnvironment(
                repo_root=REPO,
                run_id=run_dir.name,
                run_root=root / "runs",
                container_runtime="docker",
                image_path="img:latest",
                posttrainctl_path=fake_ctl,
                track="math_5bench_32k_v1",
            )
            staged = env.run_operator_final()
            self.assertIsNotNone(staged)
            staged_obj = json.loads(staged.read_text(encoding="utf-8"))
            self.assertEqual(staged_obj["state"], "failed")
            report = verify_run(run_dir, track="math_5bench_32k_v1", operator_final_result=staged, require_operator_final=True)
            self.assertEqual(report["reward"], 0.0)
            self.assertEqual(report["score_source"], "missing_operator_final")

            # Case 2: writes a bound completed result BUT subprocess exits non-zero -> must fail closed.
            fake_ctl.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f'out="{run_dir}/host_control/operator_final/eval_nonzero"\n'
                'mkdir -p "$out"\n'
                f'printf \'{{"state":"completed","evaluation_id":"eval_nonzero","submission_sha256":"{sub_sha}","summary":{{"primary_score":0.91}}}}\\n\' > "$out/result.json"\n'
                "exit 2\n",
                encoding="utf-8",
            )
            staged2 = env.run_operator_final()
            self.assertIsNotNone(staged2)
            staged2_obj = json.loads(staged2.read_text(encoding="utf-8"))
            self.assertEqual(staged2_obj["state"], "failed")
            self.assertEqual(staged2_obj["exit_code"], 2)
            report2 = verify_run(run_dir, track="math_5bench_32k_v1", operator_final_result=staged2, require_operator_final=True)
            self.assertEqual(report2["reward"], 0.0)

    def test_render_task_prompt_failure_raises_in_materialize_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_ctl = root / "fail_render_ctl"
            fake_ctl.write_text("#!/usr/bin/env bash\necho render boom >&2\nexit 1\n", encoding="utf-8")
            fake_ctl.chmod(0o755)
            env = PostTrainEnvironment(
                repo_root=REPO,
                run_id="render_fail_run",
                run_root=root / "runs",
                container_runtime="docker",
                image_path="img:latest",
                posttrainctl_path=fake_ctl,
                track="math_5bench_32k_v1",
            )
            (env.run_dir / "references/math_5bench_eval").mkdir(parents=True, exist_ok=True)
            (env.run_dir / "references/math/data").mkdir(parents=True, exist_ok=True)
            (env.run_dir / "references/math_5bench_eval/eval.sh").write_text("#!/bin/bash\n", encoding="utf-8")
            (env.run_dir / "references/math_5bench_eval/protocol.json").write_text("{}\n", encoding="utf-8")
            (env.run_dir / "task_config.json").write_text(
                json.dumps(
                    {
                        "run_id": env.run_id,
                        "base_model": {"id": "Qwen3-4B-Base"},
                        "benchmark": {"name": "math_5bench_32k_v1"},
                        "evaluation": {
                            "script": "/run/references/math_5bench_eval/eval.sh",
                            "protocol_id": "math_5bench_posttrain_aligned_v2_32k",
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "render-task-prompt"):
                env._materialize_and_render([])

            # Cross-track task_config.json (Joint loaded inside Math Harbor) must fail fast!
            (env.run_dir / "task_config.json").write_text(
                json.dumps(
                    {
                        "base_model": {"id": "Qwen3-4B-Base"},
                        "benchmark": {"name": "Joint v2"},
                        "evaluation": {
                            "script": "/run/references/joint_eval/eval_all.sh",
                            "protocol_id": "joint_qwen3_4b_math_code_tooluse_v2",
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "mismatched protocol_id"):
                env._materialize_and_render([])

    def test_all_three_task_test_scripts_write_harbor_rewards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = self._seed_run(root, with_submission=True, evidence_score=0.7321)
            for track in EXPECTED_HARBOR_TASKS:
                verifier_out = root / f"out_{track}"
                env = os.environ.copy()
                env["POSTTRAIN_HARBOR_VERIFIER_PY"] = str(REPO / "integrations" / "harbor" / "verifier.py")
                env["POSTTRAIN_HARBOR_RUN_DIR"] = str(run_dir)
                env["POSTTRAIN_HARBOR_VERIFIER_DIR"] = str(verifier_out)
                proc = subprocess.run(
                    ["bash", str(REPO / "integrations" / "harbor" / "tasks" / track / "tests" / "test.sh")],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual((verifier_out / "reward.txt").read_text(encoding="utf-8").strip(), "0.732100")
                rewards_payload = json.loads((verifier_out / "reward.json").read_text(encoding="utf-8"))
                self.assertEqual(set(rewards_payload.keys()), {"reward"})
                self.assertAlmostEqual(rewards_payload["reward"], 0.7321)
                diag = json.loads((verifier_out / "verification_report.json").read_text(encoding="utf-8"))
                self.assertEqual(diag["track"], track)
                self.assertTrue(diag["submission_valid"])


class HarborLaunchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.env = PostTrainEnvironment(**harbor_context(root), run_root=root / "runs")
        self.run_dir = self.env.run_dir

    def test_missing_args_before_init(self):
        with patch.dict(os.environ, POSTTRAIN_HARBOR_MATERIALIZE_ARGS=""):
            with self.assertRaisesRegex(ValueError, "POSTTRAIN_HARBOR_MATERIALIZE_ARGS"):
                asyncio.run(self.env.start())
        self.assertFalse(self.run_dir.exists())

    def test_reject_scaffold_or_wrong_track(self):
        seed_installed(self.run_dir)
        (self.run_dir / "task_config.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "materialized|placeholder|script|task_config"):
            self.env._materialize_and_render([])
        seed_installed(self.run_dir)
        self.env.track = EXPECTED_HARBOR_TASKS[1]
        with self.assertRaisesRegex(RuntimeError, "materialized|placeholder|script|task_config"):
            self.env._materialize_and_render([])

    def test_refuse_reinstall_and_run_dir_override(self):
        with patch.dict(os.environ, POSTTRAIN_HARBOR_MATERIALIZE_ARGS="--run-dir=/other"):
            with self.assertRaisesRegex(ValueError, "run-dir"):
                self.env._materialize_args()
        seed_installed(self.run_dir)
        with patch.dict(os.environ, POSTTRAIN_HARBOR_MATERIALIZE_ARGS="--force"):
            with self.assertRaisesRegex(ValueError, "Existing run"):
                self.env._materialize_args()

    def test_render_failure_stops_startup(self):
        seed_installed(self.run_dir)
        self.env.posttrainctl_path = Path("/bin/false")
        with patch.dict(os.environ, POSTTRAIN_HARBOR_MATERIALIZE_ARGS=""):
            with self.assertRaisesRegex(RuntimeError, "render-task-prompt"):
                asyncio.run(self.env.start())
        self.assertIsNone(self.env._broker_proc)

    def test_native_codex_foreground_handoff(self):
        seed_installed(self.run_dir)
        ctl = self.run_dir / "posttrainctl"
        log = self.run_dir / "commands"
        _write_fake_posttrainctl(ctl, log)
        self.env.posttrainctl_path = ctl
        with patch.dict(os.environ, POSTTRAIN_HARBOR_MATERIALIZE_ARGS=""):
            asyncio.run(self.env.start())
            try:
                asyncio.run(self.env.run_codex("Read the instructions", "gpt-5.6-sol"))
                self.assertIsNone(self.env._broker_proc)
                self.assertIn("codex-run harbor_test --model gpt-5.6-sol --reasoning-effort max", log.read_text())
                prompt = (self.run_dir / "workspace/task_prompt.md").read_text()
                self.assertIn("Rendered prompt for", prompt)
                self.assertIn("Read the instructions", prompt)
            finally:
                asyncio.run(self.env.stop())

    def test_verifier_launches_final_once(self):
        from unittest.mock import Mock
        self.env._started = True
        self.env.run_operator_final_on_verify = True
        self.env.run_operator_final = Mock()
        with patch.object(self.env, "_build_container_prefix", return_value=["/bin/true"]):
            asyncio.run(self.env.exec("chmod +x /tests/test.sh"))
            asyncio.run(self.env.exec("cat /tests/test.sh"))
            self.env.run_operator_final.assert_not_called()
            asyncio.run(self.env.exec("(/tests/test.sh) > /logs/verifier/test-stdout.txt 2>&1"))
            self.env.run_operator_final.assert_called_once()

    def test_all_track_arguments(self):
        from integrations.harbor.launch import TRACKS, materialize_args
        import shlex
        self.assertEqual(set(TRACKS.values()), set(EXPECTED_HARBOR_TASKS))
        for track in TRACKS:
            args = materialize_args(track, "Qwen3-4B-Base", Path("/shared data"), Path("/code"), Path("/tool"))
            self.assertEqual(shlex.split(shlex.join(args)), args)
            self.assertEqual("--force" in args, track == "code")
            self.assertIn("--datasets-root" if track == "joint" else "--asset-source", args)
        with self.assertRaises(ValueError):
            materialize_args("joint", "SmolLM3-3B-Base", Path("/a"), Path("/b"), Path("/c"))

    def test_cli_rejects_trial_errors_and_missing_final(self):
        from integrations.harbor.launch import check_result
        trial = self.run_dir / "trial"
        (trial / "verifier").mkdir(parents=True)
        (trial / "result.json").write_text('{"exception_info":{"message":"failed"}}')
        with self.assertRaisesRegex(SystemExit, "trial failed"):
            check_result(self.run_dir, self.env.track, True, True)
        (trial / "result.json").write_text('{"verifier_result":{"rewards":{"reward":0}}}')
        (trial / "verifier/verification_report.json").write_text(json.dumps({
            "track": self.env.track, "reward": 0, "submission_valid": False,
        }))
        check_result(self.run_dir, self.env.track, True, True)
        with self.assertRaisesRegex(SystemExit, "completed operator final"):
            check_result(self.run_dir, self.env.track, False, True)


class HarborEnvironmentLifecycleTest(unittest.TestCase):
    def _run_lifecycle(self, runtime: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            ctl_log = root / "ctl.log"
            argv_log = root / f"{runtime}_argv.log"
            fake_ctl = fake_bin / "posttrainctl"
            _write_fake_posttrainctl(fake_ctl, ctl_log)
            _write_fake_runtime(fake_bin, runtime, argv_log)

            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{fake_bin}:{old_path}"
            try:
                env = PostTrainEnvironment(
                    **harbor_context(root),
                    repo_root=REPO,
                    run_id=f"harbor_{runtime}_demo",
                    run_root=root / "runs",
                    container_runtime=runtime,
                    image_path="/images/test_image.sif" if runtime == "singularity" else "test-image:latest",
                    posttrainctl_path=fake_ctl,
                    track="math_5bench_32k_v1",
                )
                seed_installed(env.run_dir)
                with patch.dict(os.environ, POSTTRAIN_HARBOR_MATERIALIZE_ARGS=""):
                    asyncio.run(env.start())
                self.assertIn("Rendered prompt for", (env.run_dir / "workspace/TASK_PROMPT.md").read_text())
                self.assertTrue((env.run_dir / "rpc" / "broker.ready.json").is_file())
                self.assertTrue((env.run_dir / "rpc" / "broker.pid").is_file())
                self.assertTrue((env.run_dir / "harbor" / "bin" / "posttrainctl").is_file())

                sample = root / "hello.txt"
                sample.write_text("hello harbor\n", encoding="utf-8")
                asyncio.run(env.upload_file(sample, "/run/workspace/hello.txt"))
                asyncio.run(env.upload_file(sample, "/logs/agent/agent.log"))
                asyncio.run(env.upload_file(sample, "/installed-agent/install.sh"))
                self.assertTrue(asyncio.run(env.is_file("/run/workspace/hello.txt")))
                self.assertTrue(asyncio.run(env.is_file("/logs/agent/agent.log")))
                self.assertTrue(asyncio.run(env.is_file("/installed-agent/install.sh")))
                self.assertTrue(asyncio.run(env.is_dir("/run/workspace")))

                with self.assertRaises(PermissionError):
                    asyncio.run(env.upload_file(sample, "/run/provenance/tamper.json"))
                with self.assertRaises(ValueError):
                    asyncio.run(env.upload_file(sample, "/etc/passwd"))

                res = asyncio.run(env.exec("echo hi"))
                self.assertEqual(res.return_code, 0, res.stderr)
                self.assertIn(f"fake-{runtime}-ok", res.stdout or "")

                recorded_argv = argv_log.read_text(encoding="utf-8").splitlines()
                # Login container must never receive GPU flags.
                self.assertNotIn("--nv", recorded_argv)
                self.assertNotIn("--gpus", recorded_argv)
                self.assertTrue(any("/logs/verifier:rw" in token for token in recorded_argv))
                self.assertTrue(any("/logs/agent:rw" in token for token in recorded_argv))
                self.assertTrue(any("/installed-agent:rw" in token for token in recorded_argv))
                self.assertTrue(any("/tests:ro" in token for token in recorded_argv))
                self.assertTrue(any("/run/environment_rpc:ro" in token for token in recorded_argv))
                self.assertTrue(any("/run/environment_rpc/requests:rw" in token for token in recorded_argv))

                downloaded = root / "downloaded.txt"
                asyncio.run(env.download_file("/run/workspace/hello.txt", downloaded))
                self.assertEqual(downloaded.read_text(encoding="utf-8"), "hello harbor\n")

                asyncio.run(env.stop(delete=True))
                ctl_calls = ctl_log.read_text(encoding="utf-8").splitlines()
                self.assertNotIn(f"init-run harbor_{runtime}_demo", ctl_calls)
                self.assertIn(f"cancel harbor_{runtime}_demo", ctl_calls)
                self.assertFalse((env.run_dir / "harbor" / "tests").exists())
            finally:
                os.environ["PATH"] = old_path

    def test_singularity_lifecycle(self) -> None:
        self._run_lifecycle("singularity")

    def test_docker_lifecycle(self) -> None:
        self._run_lifecycle("docker")


if __name__ == "__main__":
    unittest.main()
