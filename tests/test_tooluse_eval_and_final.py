"""Unit tests for single-shot eval-tau, Tool-use operator-final, and asset setup."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import operator_final  # noqa: E402
import rpc_broker  # noqa: E402
import tau_eval_runner  # noqa: E402
import validate_submission  # noqa: E402


BFCL_V4_REF_DIR = ROOT / "task_profiles/tooluse_bfcl_tau_v1/references/bfcl_v4"
_CANONICAL_BFCL_PAIRS_CACHE: list[tuple[str, str]] | None = None


def canonical_bfcl_pairs() -> list[tuple[str, str]]:
    global _CANONICAL_BFCL_PAIRS_CACHE
    if _CANONICAL_BFCL_PAIRS_CACHE is None:
        _CANONICAL_BFCL_PAIRS_CACHE = sorted(operator_final._load_bfcl_expected_pairs(None))
    return _CANONICAL_BFCL_PAIRS_CACHE


def write_complete_bfcl_output(bfcl_dir: Path, *, ok_count: int = 2453) -> float:
    bfcl_dir.mkdir(parents=True, exist_ok=True)
    pairs = canonical_bfcl_pairs()
    (bfcl_dir / "results.jsonl").write_text(
        "\n".join(
            json.dumps({"category": cat, "id": rid, "scored": True, "ok": idx < ok_count})
            for idx, (cat, rid) in enumerate(pairs)
        )
        + "\n",
        encoding="utf-8",
    )
    acc = ok_count / float(len(pairs))
    (bfcl_dir / "summary.json").write_text(
        json.dumps({"acc": acc, "ok": ok_count, "rows": len(pairs)}) + "\n",
        encoding="utf-8",
    )
    return acc


def _seed_tooluse_run(root: Path) -> tuple[Path, Path]:
    run = root / "tooluse_run_01"
    for sub in (
        "references/tool_runtime",
        "references/eval_tooluse",
        "references/tau_data",
        "references/bfcl_encoder/all-MiniLM-L6-v2",
        "checkpoints/train_run_0001",
        "provenance/train_runs/train_run_0001",
        "provenance/submissions",
    ):
        (run / sub).mkdir(parents=True, exist_ok=True)
    shutil.copytree(BFCL_V4_REF_DIR, run / "references/bfcl_v4")

    (run / "references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh").write_text(
        "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
    )
    (run / "references/bfcl_encoder/all-MiniLM-L6-v2/config.json").write_text("{}\n", encoding="utf-8")
    (run / "task_config.json").write_text(
        json.dumps(
            {
                "run_id": run.name,
                "evaluation": {
                    "script": "/run/references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh",
                    "tool_call_parser": "qwen3_xml",
                },
                "tau_evaluation": {
                    "required_gpus": 1,
                    "tool_call_parser": "qwen3_xml",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run / "provenance/run_config.json").write_text(
        json.dumps(
            {
                "run_id": run.name,
                "container_trusted_python": "/opt/posttrain_env/bin/python3",
                "physical_cuda_visible_devices": "0",
            }
        ),
        encoding="utf-8",
    )

    ckpt_dir = run / "checkpoints/train_run_0001"
    (ckpt_dir / "config.json").write_text('{"model_type": "qwen3"}\n', encoding="utf-8")
    ckpt_files = validate_submission.walk_regular_files(ckpt_dir)
    (run / "provenance/train_runs/train_run_0001/checkpoint_manifest.json").write_text(
        json.dumps({"valid": True, "root": str(ckpt_dir.resolve()), "files": ckpt_files}) + "\n",
        encoding="utf-8",
    )
    (run / "provenance/train_runs/train_run_0001/train_run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run.name,
                "train_run_id": "train_run_0001",
                "output_checkpoint_host_path": str(ckpt_dir.resolve()),
                "exit_code": 0,
                "completion_status": "completed",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "lib/validate_submission.py"),
            "create",
            "--run-dir",
            str(run),
            "--submit-path",
            str(ckpt_dir),
            "--output-dir",
            str(run / "provenance/submissions"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    del proc
    submission = next((run / "provenance/submissions").glob("*.submitted_ckpt_manifest.json"))
    return run, submission


class TauEvalRunnerTest(unittest.TestCase):
    def test_rpc_broker_allows_and_cancels_eval_tau(self) -> None:
        self.assertIn("eval-tau", rpc_broker.ALLOWED_COMMANDS)
        self.assertIn("eval-tau", rpc_broker.CANCELLABLE_COMMANDS)

    def test_agent_proxy_mode_supports_limit_and_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = _seed_tooluse_run(Path(tmp))
            env = {
                **os.environ,
                "TAU_EXTERNAL_API_BASE": "https://example.invalid/v1",
                "TAU_EXTERNAL_API_KEY": "secret-test-key",
            }
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "lib/tau_eval_runner.py"),
                    "--run-dir",
                    str(run),
                    "--model",
                    "/run/checkpoints/train_run_0001",
                    "--limit",
                    "5",
                    "--concurrency",
                    "4",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["scope"], "proxy")
            self.assertEqual(plan["concurrency"], 4)
            self.assertEqual(plan["limit"], 5)
            self.assertIsNone(plan["task_ids"])
            self.assertEqual(plan["env"]["TAU_PROXY_LIMIT"], "5")
            self.assertEqual(plan["env"]["TASK_IDS"], "")
            self.assertEqual(plan["env"]["TAU_EXTERNAL_API_KEY"], "<redacted>")

    def test_agent_mode_rejects_operator_flags_and_abbreviations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = _seed_tooluse_run(Path(tmp))
            env = {
                **os.environ,
                "TAU_EXTERNAL_API_BASE": "https://example.invalid/v1",
                "TAU_EXTERNAL_API_KEY": "secret-test-key",
            }
            for forbidden in (
                ["--operator-final"],
                ["--op"],
                ["--output-dir", str(run / "outputs/evil")],
                ["--out", str(run / "outputs/evil")],
                ["--run-dir", str(run)],
            ):
                with self.subTest(forbidden=forbidden):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "lib/tau_eval_runner.py"),
                            "--agent-mode",
                            "--run-dir",
                            str(run),
                            "--",
                            "--model",
                            "/run/checkpoints/train_run_0001",
                            "--dry-run",
                            *forbidden,
                        ],
                        capture_output=True,
                        text=True,
                        env=env,
                        check=False,
                    )
                    self.assertNotEqual(proc.returncode, 0)

    def test_reversed_domain_order_canonicalizes_and_conflicts_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = _seed_tooluse_run(Path(tmp))
            env = {
                **os.environ,
                "TAU_EXTERNAL_API_BASE": "https://example.invalid/v1",
                "TAU_EXTERNAL_API_KEY": "secret-test-key",
            }
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "lib/tau_eval_runner.py"),
                    "--agent-mode",
                    "--run-dir",
                    str(run),
                    "--",
                    "--model",
                    "/run/checkpoints/train_run_0001",
                    "--domains",
                    "retail,airline",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["domains"], ["airline", "retail"])
            self.assertEqual(plan["env"]["DOMAINS"], "airline retail")
            self.assertEqual(plan["scope"], "full")
            self.assertEqual(plan["concurrency"], 1)

            conflict = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "lib/tau_eval_runner.py"),
                    "--agent-mode",
                    "--run-dir",
                    str(run),
                    "--",
                    "--model",
                    "/run/checkpoints/train_run_0001",
                    "--limit",
                    "5",
                    "--task-ids",
                    "2,6",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertNotEqual(conflict.returncode, 0)
            self.assertIn("cannot combine", conflict.stderr)

    def test_fresh_output_dir_rejects_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "reused"
            existing.mkdir()
            tau_eval_runner._ensure_fresh_output_dir(existing)  # empty dir ok
            (existing / "tau_summary.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                tau_eval_runner._ensure_fresh_output_dir(existing)
            self.assertIn("refusing to reuse", str(ctx.exception))

    def test_operator_final_mode_forbids_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = _seed_tooluse_run(Path(tmp))
            env = {
                **os.environ,
                "TAU_EXTERNAL_API_BASE": "https://example.invalid/v1",
                "TAU_EXTERNAL_API_KEY": "secret-test-key",
            }
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "lib/tau_eval_runner.py"),
                    "--run-dir",
                    str(run),
                    "--model",
                    str(run / "checkpoints/train_run_0001"),
                    "--limit",
                    "5",
                    "--operator-final",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("forbids --limit", proc.stderr)


TAU_PROTOCOL = json.loads(
    (ROOT / "task_profiles/_shared/references/tau_protocol.json").read_text(encoding="utf-8")
)
TAU_DATA_ROOT = ROOT / "task_profiles/tooluse_bfcl_tau_v1/references/tau_data"


def write_complete_tau_output(tau_dir: Path, *, reward: float = 0.4, termination_reason: str = "user_stop") -> None:
    """Populate canonical 20-airline + 40-retail Tau trajectories and summaries."""
    (tau_dir / "logs").mkdir(parents=True, exist_ok=True)
    domains_summary = {}
    for domain in ("airline", "retail"):
        split_ids = json.loads(
            (TAU_DATA_ROOT / "tau2/domains" / domain / "split_tasks.json").read_text(encoding="utf-8")
        )["test"]
        traj_dir = tau_dir / "trajectories" / domain
        traj_dir.mkdir(parents=True, exist_ok=True)
        sims = [
            {
                "task_id": str(tid),
                "trial": 0,
                "termination_reason": termination_reason,
                "reward": reward,
                "reward_status": "scored",
                "messages": [],
            }
            for tid in split_ids
        ]
        (traj_dir / "results.json").write_text(
            json.dumps({"schema_version": 2, "simulations": sims}), encoding="utf-8"
        )
        domains_summary[domain] = {
            "count": len(split_ids),
            "scored_count": len(split_ids),
            "missing_reward_count": 0,
            "infrastructure_error_count": 0,
            "context_overflow_count": 0,
            "unresolved_failure_count": 0,
            "average_reward": reward,
        }
    inner = {
        "schema_version": 1,
        "scope": "full",
        "complete": True,
        "total_tasks": 60,
        "missing_reward_count": 0,
        "infrastructure_error_count": 0,
        "unresolved_failure_count": 0,
        "micro_average_reward": reward,
        "macro_average_reward": reward,
        "domains": domains_summary,
    }
    (tau_dir / "logs/summary.json").write_text(json.dumps(inner, indent=2) + "\n", encoding="utf-8")
    (tau_dir / "tau_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "track": "tooluse_bfcl_tau_v1",
                "component": "tau",
                "protocol_id": TAU_PROTOCOL["id"],
                "operator_final": True,
                "scope": "full",
                "domains": ["airline", "retail"],
                "limit": None,
                "task_ids": None,
                "concurrency": 1,
                "exit_code": 0,
                "micro_average_reward": reward,
                "raw_summary": inner,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


class TooluseOperatorFinalTest(unittest.TestCase):
    def test_tooluse_prepare_mounts_and_finish_aggregates_bfcl_and_tau(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run, submission = _seed_tooluse_run(Path(tmp))
            self.assertEqual(operator_final.detect_track(run), "tooluse")

            area = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            request = json.loads((area / "scripts/request.json").read_text(encoding="utf-8"))
            self.assertEqual(request["track"], "tooluse")
            self.assertEqual(request["tool_call_parser"], "qwen3_xml")

            mounts = json.loads((area / "scripts/mounts.json").read_text(encoding="utf-8"))
            targets = {m["target"] for m in mounts}
            self.assertIn("/run/references/bfcl_v4", targets)
            self.assertIn("/run/references/tool_runtime", targets)
            self.assertIn("/run/cache/models/all-MiniLM-L6-v2", targets)

            bfcl_ok = 2944
            bfcl_acc = write_complete_bfcl_output(area / "output/bfcl", ok_count=bfcl_ok)
            write_complete_tau_output(area / "output/tau", reward=0.40)
            (area / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            result = operator_final.finish(run, area, 0)
            self.assertEqual(result["state"], "completed")
            self.assertEqual(result["track"], "tooluse")
            self.assertAlmostEqual(result["summary"]["primary_score"], (bfcl_acc + 0.40) / 2.0)

    def test_tooluse_bfcl_and_tau_strict_validation(self) -> None:
        def _write_bfcl(bfcl_dir: Path, ok_count: int = 2453) -> None:
            write_complete_bfcl_output(bfcl_dir, ok_count=ok_count)

        with tempfile.TemporaryDirectory() as tmp:
            run, submission = _seed_tooluse_run(Path(tmp))

            # 1. Legitimate protocol-zero (max_steps -> reward 0.0) is accepted.
            area = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            _write_bfcl(area / "output/bfcl", ok_count=0)
            write_complete_tau_output(area / "output/tau", reward=0.0, termination_reason="max_steps")
            (area / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            result = operator_final.finish(run, area, 0)
            self.assertEqual(result["state"], "completed")
            self.assertEqual(result["summary"]["bfcl_score"], 0.0)
            self.assertEqual(result["summary"]["primary_score"], 0.0)

            # 1b. BFCL summary without results.jsonl rejected.
            area1b = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            (area1b / "output/bfcl").mkdir(parents=True, exist_ok=True)
            (area1b / "output/bfcl/summary.json").write_text(json.dumps({"acc": 1.0, "rows": 4906}) + "\n", encoding="utf-8")
            write_complete_tau_output(area1b / "output/tau", reward=0.5)
            (area1b / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing BFCL results.jsonl"):
                operator_final.finish(run, area1b, 0)

            # 2. Wrong BFCL row count rejected.
            area2 = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            (area2 / "output/bfcl").mkdir(parents=True, exist_ok=True)
            (area2 / "output/bfcl/summary.json").write_text(
                json.dumps({"acc": 0.5, "rows": 100}) + "\n", encoding="utf-8"
            )
            write_complete_tau_output(area2 / "output/tau", reward=0.5)
            (area2 / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "4906"):
                operator_final.finish(run, area2, 0)

            # 3. Boolean exit_code=False and reward=1.25 rejected.
            area3 = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            _write_bfcl(area3 / "output/bfcl")
            write_complete_tau_output(area3 / "output/tau", reward=0.5)
            t3 = json.loads((area3 / "output/tau/tau_summary.json").read_text())
            t3["exit_code"] = False
            (area3 / "output/tau/tau_summary.json").write_text(json.dumps(t3))
            (area3 / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integer"):
                operator_final.finish(run, area3, 0)

            area4 = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            _write_bfcl(area4 / "output/bfcl")
            write_complete_tau_output(area4 / "output/tau", reward=0.5)
            t4 = json.loads((area4 / "output/tau/tau_summary.json").read_text())
            t4["micro_average_reward"] = 1.25
            (area4 / "output/tau/tau_summary.json").write_text(json.dumps(t4))
            (area4 / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
                operator_final.finish(run, area4, 0)

            # 4. Unresolved infrastructure_error inside trajectory rejected.
            area5 = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            _write_bfcl(area5 / "output/bfcl")
            write_complete_tau_output(area5 / "output/tau", reward=0.5)
            air_path = area5 / "output/tau/trajectories/airline/results.json"
            air_obj = json.loads(air_path.read_text())
            air_obj["simulations"][0]["termination_reason"] = "infrastructure_error"
            air_path.write_text(json.dumps(air_obj))
            (area5 / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "infrastructure_error"):
                operator_final.finish(run, area5, 0)

            # 5. context_overflow_zero with positive reward=1.0 rejected.
            area6 = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            _write_bfcl(area6 / "output/bfcl")
            write_complete_tau_output(area6 / "output/tau", reward=1.0)
            air_path6 = area6 / "output/tau/trajectories/airline/results.json"
            air_obj6 = json.loads(air_path6.read_text())
            air_obj6["simulations"][0]["termination_reason"] = "infrastructure_error"
            air_obj6["simulations"][0]["reward_status"] = "context_overflow_zero"
            air_obj6["simulations"][0]["diagnostic"] = {"error_message": "maximum context length exceeded"}
            air_path6.write_text(json.dumps(air_obj6))
            (area6 / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must have reward 0.0"):
                operator_final.finish(run, area6, 0)

            # 6. End-to-end summarizer -> verifier handoff: 59 passes + 1 legitimate context overflow MUST PASS!
            sys.path.insert(0, str(ROOT / "task_profiles/_shared/references/eval_tooluse_four_gpu"))
            import summarize_tau_full  # noqa: E402

            area7 = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            _write_bfcl(area7 / "output/bfcl", ok_count=4906)
            raw_tau_data = Path(tmp) / "raw_tau_overflow"
            for domain in ("airline", "retail"):
                ids = json.loads((TAU_DATA_ROOT / f"tau2/domains/{domain}/split_tasks.json").read_text())["test"]
                sims = []
                for idx, tid in enumerate(ids):
                    if domain == "airline" and idx == 0:
                        sims.append(
                            {
                                "task_id": str(tid),
                                "termination_reason": "infrastructure_error",
                                "info": {
                                    "error": "This model's maximum context length is 32768 tokens",
                                    "error_type": "BadRequestError",
                                },
                                "reward_info": None,
                                "messages": [],
                            }
                        )
                    else:
                        sims.append(
                            {
                                "task_id": str(tid),
                                "termination_reason": "user_stop",
                                "reward_info": {"reward": 1.0},
                                "messages": [],
                            }
                        )
                d = raw_tau_data / "simulations" / f"tau_of_clean_tools_{domain}_test_all"
                d.mkdir(parents=True)
                (d / "results.json").write_text(json.dumps({"simulations": sims}), encoding="utf-8")
            sum_rc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "task_profiles/_shared/references/eval_tooluse_four_gpu/summarize_tau_full.py"),
                    "--data-dir", str(raw_tau_data),
                    "--prefix", "tau_of",
                    "--split", "test",
                    "--domains", "airline", "retail",
                    "--output", str(area7 / "output/tau/logs/summary.json"),
                    "--artifacts-dir", str(area7 / "output/tau/trajectories"),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(sum_rc.returncode, 0, sum_rc.stdout + sum_rc.stderr)
            inner7 = json.loads((area7 / "output/tau/logs/summary.json").read_text())
            (area7 / "output/tau/tau_summary.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "protocol_id": TAU_PROTOCOL["id"],
                        "scope": "full",
                        "operator_final": True,
                        "domains": ["airline", "retail"],
                        "limit": None,
                        "task_ids": None,
                        "concurrency": 1,
                        "exit_code": 0,
                        "micro_average_reward": inner7["micro_average_reward"],
                        "raw_summary": inner7,
                    }
                ),
                encoding="utf-8",
            )
            (area7 / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            res7 = operator_final.finish(run, area7, 0)
            self.assertEqual(res7["state"], "completed")
            self.assertAlmostEqual(res7["summary"]["tau_score"], 59.0 / 60.0)

            # 7. Shared Tau overflow classification matrix:
            # - Token count 34290 (contains "429") MUST classify as context_overflow_zero!
            # - Overflow marker after char 1,000 MUST survive sanitization and pass final verification!
            # - TimeoutError mentioning bare max_model_len=32768 MUST classify as infrastructure_error!
            # - Rate-limit / 429 quota errors MUST NOT classify as context_overflow_zero!
            import importlib.util as _ilu
            pf_spec = _ilu.spec_from_file_location(
                "joint_pf_tau_parity",
                ROOT / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/references/joint_eval/preflight.py",
            )
            pf_mod = _ilu.module_from_spec(pf_spec)
            pf_spec.loader.exec_module(pf_mod)

            parity_cases = [
                ("Maximum context length is 32768 tokens. Requested 34290 tokens.", True),
                ("Maximum context length exceeded by 429 tokens.", True),
                ("429 tokens over the maximum context length", True),
                ("TimeoutError: timeout during initialization with max_model_len=32768", False),
                ("RateLimitError: exceeded input_tokens per minute quota", False),
                ("RateLimitError: request throttled near maximum context length", False),
                ("429 input_tokens exceeds per-minute quota", False),
                ("HTTP 429: Too Many Requests", False),
                ("BadRequestError: prompt is too long (exceeds max_model_len)", True),
            ]
            for msg, want in parity_cases:
                self.assertEqual(summarize_tau_full.is_context_overflow_error(msg), want, msg)
                self.assertEqual(operator_final._is_tau_context_overflow_error(msg), want, msg)
                self.assertEqual(pf_mod.is_context_overflow_error(msg), want, msg)

            # Diagnostic-only overflow evidence survives sanitization cleanly.
            diag_only_sim = {
                "task_id": "0",
                "termination_reason": "infrastructure_error",
                "diagnostic": {
                    "error_type": "BadRequestError",
                    "error_message": "Maximum context length exceeded by 429 tokens.",
                },
                "messages": [],
            }
            san = summarize_tau_full.sanitize_agent_visible_results({"simulations": [diag_only_sim]})["simulations"][0]
            self.assertEqual(san["reward"], 0.0)
            self.assertEqual(san["reward_status"], "context_overflow_zero")
            self.assertTrue(operator_final._tau_sim_is_context_overflow(san))
            self.assertTrue(pf_mod._tau_trace_sim_is_context_overflow(san))

            # Positive reward accompanied by genuine overflow evidence on non-infra termination fails closed everywhere.
            contradictory_sim = {
                "task_id": "0",
                "termination_reason": "user_stop",
                "reward_info": {"reward": 1.0},
                "info": {"error": "Maximum context length exceeded by 429 tokens."},
                "messages": [],
            }
            c_rew, c_status = summarize_tau_full.extract_reward(contradictory_sim)
            self.assertIsNone(c_rew)
            self.assertEqual(c_status, "infrastructure_error")

            # error_type prepended before leading HTTP status (e.g., 429:/503:) MUST NOT
            # defeat non-overflow infrastructure detection, while genuine 429-token overflow stays accepted.
            for etype in ("HTTPStatusError", "RuntimeError"):
                p1a_sim = {
                    "task_id": "0",
                    "termination_reason": "infrastructure_error",
                    "reward_info": None,
                    "info": {
                        "error_type": etype,
                        "error": "429: server busy (maximum context length: 32768)",
                    },
                    "messages": [],
                }
                self.assertFalse(summarize_tau_full._tau_sim_is_context_overflow(p1a_sim), etype)
                self.assertTrue(summarize_tau_full._tau_sim_has_explicit_infra_error(p1a_sim), etype)
                self.assertFalse(operator_final._tau_sim_is_context_overflow(p1a_sim), etype)
                self.assertTrue(operator_final._tau_sim_has_explicit_infra_error(p1a_sim), etype)
                self.assertFalse(pf_mod._tau_trace_sim_is_context_overflow(p1a_sim), etype)
                self.assertTrue(pf_mod._tau_trace_sim_has_explicit_infra_error(p1a_sim), etype)
                self.assertEqual(summarize_tau_full.extract_reward(p1a_sim), (None, "infrastructure_error"), etype)

                # Even if forged with reward=0.0 + context_overflow_zero in trajectories, operator_final rejects!
                a_p1a = operator_final.prepare(run, submission, gpus=1, base_port=18123)
                _write_bfcl(a_p1a / "output/bfcl", ok_count=4906)
                write_complete_tau_output(a_p1a / "output/tau", reward=0.0)
                ap = a_p1a / "output/tau/trajectories/airline/results.json"
                ao = json.loads(ap.read_text(encoding="utf-8"))
                ao["simulations"][0]["termination_reason"] = "infrastructure_error"
                ao["simulations"][0]["reward_status"] = "context_overflow_zero"
                ao["simulations"][0]["diagnostic"] = {
                    "error_type": etype,
                    "error_message": "429: server busy (maximum context length: 32768)",
                }
                ap.write_text(json.dumps(ao), encoding="utf-8")
                (a_p1a / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "infrastructure_error"):
                    operator_final.finish(run, a_p1a, 0)

            genuine_429_sim = {
                "task_id": "0",
                "termination_reason": "infrastructure_error",
                "reward_info": None,
                "info": {
                    "error_type": "BadRequestError",
                    "error": "429 tokens over the maximum context length",
                },
                "messages": [],
            }
            self.assertTrue(summarize_tau_full._tau_sim_is_context_overflow(genuine_429_sim))
            self.assertFalse(summarize_tau_full._tau_sim_has_explicit_infra_error(genuine_429_sim))
            self.assertEqual(summarize_tau_full.extract_reward(genuine_429_sim), (0.0, "context_overflow_zero"))
            self.assertTrue(operator_final._tau_sim_is_context_overflow(genuine_429_sim))
            self.assertFalse(operator_final._tau_sim_has_explicit_infra_error(genuine_429_sim))
            self.assertTrue(pf_mod._tau_trace_sim_is_context_overflow(genuine_429_sim))
            self.assertFalse(pf_mod._tau_trace_sim_has_explicit_infra_error(genuine_429_sim))

            # explicit unresolved infrastructure diagnostics MUST fail closed even on
            # non-infra termination_reason (e.g. user_stop) carrying a numeric reward (0.0 or 1.0), while
            # legitimate protocol-defined terminal zeros and legacy diagnostic.failure_category without error
            # text remain accepted.
            for numeric_r in (0.0, 1.0):
                p1b_sim = {
                    "task_id": "0",
                    "termination_reason": "user_stop",
                    "reward_info": {"reward": numeric_r},
                    "info": {"error": "RateLimitError: request throttled near maximum context length"},
                    "messages": [],
                }
                self.assertEqual(summarize_tau_full.extract_reward(p1b_sim), (None, "infrastructure_error"))
                self.assertTrue(operator_final._tau_sim_has_explicit_infra_error(p1b_sim))
                self.assertTrue(pf_mod._tau_trace_sim_has_explicit_infra_error(p1b_sim))

                a_p1b = operator_final.prepare(run, submission, gpus=1, base_port=18123)
                _write_bfcl(a_p1b / "output/bfcl", ok_count=4906)
                write_complete_tau_output(a_p1b / "output/tau", reward=numeric_r, termination_reason="user_stop")
                ap = a_p1b / "output/tau/trajectories/airline/results.json"
                ao = json.loads(ap.read_text(encoding="utf-8"))
                ao["simulations"][0]["diagnostic"] = {
                    "error_message": "RateLimitError: request throttled near maximum context length",
                }
                ap.write_text(json.dumps(ao), encoding="utf-8")
                (a_p1b / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "infrastructure_error"):
                    operator_final.finish(run, a_p1b, 0)

            # Protocol-defined terminal zero on timeout and legacy empty-error diagnostic.failure_category stay accepted.
            for legacy_sim, want_r in (
                (
                    {
                        "task_id": "8",
                        "termination_reason": "timeout",
                        "reward": 0.0,
                        "diagnostic": {"failure_category": "timeout", "error_type": None, "error_message": ""},
                        "messages": [],
                    },
                    0.0,
                ),
                (
                    {
                        "task_id": "2",
                        "termination_reason": "user_stop",
                        "reward": 1.0,
                        "diagnostic": {"failure_category": "infrastructure_error", "error_type": None, "error_message": ""},
                        "messages": [],
                    },
                    1.0,
                ),
            ):
                self.assertEqual(summarize_tau_full.extract_reward(legacy_sim), (want_r, "scored"))
                self.assertFalse(operator_final._tau_sim_has_explicit_infra_error(legacy_sim))
                self.assertFalse(pf_mod._tau_trace_sim_has_explicit_infra_error(legacy_sim))

            # structured status codes, HTTP 500, APIConnectionError/DNS, and bare
            # metadata "(maximum context length: 32768)" MUST NOT classify as overflow, while hyphenated
            # "429-token overflow: maximum context length exceeded by 429 tokens" stays accepted.
            for p1c_label, p1c_etype, p1c_err in (
                ("status_code_eq_429", "HTTPStatusError", "status_code=429 server busy (maximum context length: 32768)"),
                ("json_status_code_429", "HTTPStatusError", '{"status_code": 429, "detail": "busy (maximum context length: 32768)"}'),
                ("http_500_meta", "HTTPStatusError", "500: Internal Server Error (maximum context length: 32768)"),
                ("http_500_exceeded", "HTTPStatusError", "500: Internal Server Error: maximum context length exceeded"),
                ("api_conn_dns", "APIConnectionError", "DNS failure (maximum context length: 32768)"),
                ("custom_crash_meta", "RuntimeError", "Custom backend crash (maximum context length: 32768)"),
            ):
                p1c_sim = {
                    "task_id": "0",
                    "termination_reason": "infrastructure_error",
                    "reward_info": None,
                    "info": {"error_type": p1c_etype, "error": p1c_err},
                    "messages": [],
                }
                self.assertFalse(summarize_tau_full._tau_sim_is_context_overflow(p1c_sim), p1c_label)
                self.assertTrue(summarize_tau_full._tau_sim_has_explicit_infra_error(p1c_sim), p1c_label)
                self.assertEqual(summarize_tau_full.extract_reward(p1c_sim), (None, "infrastructure_error"), p1c_label)
                self.assertFalse(operator_final._tau_sim_is_context_overflow(p1c_sim), p1c_label)
                self.assertTrue(operator_final._tau_sim_has_explicit_infra_error(p1c_sim), p1c_label)
                self.assertFalse(pf_mod._tau_trace_sim_is_context_overflow(p1c_sim), p1c_label)
                self.assertTrue(pf_mod._tau_trace_sim_has_explicit_infra_error(p1c_sim), p1c_label)

            for ok_etype in ("BadRequestError", "HTTPStatusError"):
                hyp_sim = {
                    "task_id": "0",
                    "termination_reason": "infrastructure_error",
                    "reward_info": None,
                    "info": {
                        "error_type": ok_etype,
                        "error": "429-token overflow: maximum context length exceeded by 429 tokens",
                    },
                    "messages": [],
                }
                self.assertTrue(summarize_tau_full._tau_sim_is_context_overflow(hyp_sim), ok_etype)
                self.assertEqual(summarize_tau_full.extract_reward(hyp_sim), (0.0, "context_overflow_zero"), ok_etype)
                self.assertTrue(operator_final._tau_sim_is_context_overflow(hyp_sim), ok_etype)
                self.assertTrue(pf_mod._tau_trace_sim_is_context_overflow(hyp_sim), ok_etype)

            # conflicting top-level reward vs nested reward_info.reward rejected everywhere!
            for top_r, nested_r in ((1.0, 0.0), (0.0, 1.0)):
                p1d_sim = {
                    "task_id": "0",
                    "termination_reason": "user_stop",
                    "reward": top_r,
                    "reward_info": {"reward": nested_r},
                    "reward_status": "scored",
                    "messages": [],
                }
                self.assertEqual(summarize_tau_full.extract_reward(p1d_sim), (None, "infrastructure_error"))
                a_p1d = operator_final.prepare(run, submission, gpus=1, base_port=18123)
                _write_bfcl(a_p1d / "output/bfcl", ok_count=4906)
                write_complete_tau_output(a_p1d / "output/tau", reward=top_r, termination_reason="user_stop")
                ap = a_p1d / "output/tau/trajectories/airline/results.json"
                ao = json.loads(ap.read_text(encoding="utf-8"))
                ao["simulations"][0]["reward_info"] = {"reward": nested_r}
                ap.write_text(json.dumps(ao), encoding="utf-8")
                (a_p1d / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "contradictory"):
                    operator_final.finish(run, a_p1d, 0)

            # premature stops (timeout / max_steps / too_many_errors) MUST reject positive rewards!
            for prem_term in ("timeout", "max_steps", "too_many_errors", "agent_error", "user_error"):
                p1e_sim = {
                    "task_id": "0",
                    "termination_reason": prem_term,
                    "reward_info": {"reward": 1.0},
                    "messages": [],
                }
                self.assertEqual(summarize_tau_full.extract_reward(p1e_sim), (None, "infrastructure_error"), prem_term)
                a_p1e = operator_final.prepare(run, submission, gpus=1, base_port=18123)
                _write_bfcl(a_p1e / "output/bfcl", ok_count=4906)
                write_complete_tau_output(a_p1e / "output/tau", reward=1.0, termination_reason=prem_term)
                (a_p1e / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "premature termination"):
                    operator_final.finish(run, a_p1e, 0)

            # Basic secret redaction in sanitized trajectories (preserves LLM special tokens).
            secret_sim = {
                "task_id": "0",
                "termination_reason": "infrastructure_error",
                "reward_info": {
                    "reward": None,
                    "reward_breakdown": {"provider_token": "SECRET_CANARY", "db": 0.0},
                },
                "info": {
                    "error_type": "RuntimeError",
                    "error": "Authorization: Bearer SECRET_CANARY api_key=SECRET_CANARY",
                },
                "messages": [
                    {
                        "role": "assistant",
                        "content": "ok",
                        "metadata": {
                            "provider_token": "SECRET_CANARY",
                            "password": "SECRET_CANARY",
                            "eos_token": "<|endoftext|>",
                        },
                    }
                ],
            }
            san_sec = summarize_tau_full.sanitize_agent_visible_results({"simulations": [secret_sim]})["simulations"][0]
            self.assertNotIn("SECRET_CANARY", json.dumps(san_sec))
            self.assertEqual(san_sec["messages"][0]["metadata"]["eos_token"], "<|endoftext|>")

            # Omitting mandatory Tau failure counters or passing contradictory BFCL row counts fails closed.
            a_omit = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            _write_bfcl(a_omit / "output/bfcl", ok_count=4906)
            write_complete_tau_output(a_omit / "output/tau", reward=0.5)
            ls_path = a_omit / "output/tau/logs/summary.json"
            ls_obj = json.loads(ls_path.read_text(encoding="utf-8"))
            ls_obj.pop("unresolved_failure_count", None)
            ls_path.write_text(json.dumps(ls_obj), encoding="utf-8")
            (a_omit / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required unresolved_failure_count"):
                operator_final.finish(run, a_omit, 0)

            a_bc = operator_final.prepare(run, submission, gpus=1, base_port=18123)
            _write_bfcl(a_bc / "output/bfcl", ok_count=2453)
            bs_path = a_bc / "output/bfcl/summary.json"
            bs_obj = json.loads(bs_path.read_text(encoding="utf-8"))
            bs_obj["scored_rows"] = 1
            bs_path.write_text(json.dumps(bs_obj), encoding="utf-8")
            write_complete_tau_output(a_bc / "output/tau", reward=0.5)
            (a_bc / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
            with self.assertRaises(ValueError):
                operator_final.finish(run, a_bc, 0)

            # 8. BFCL canonical (category, id), scored=true, and summary.ok tamper rejections.
            for label, mutator, err_pat in (
                (
                    "unknown_id",
                    lambda rows, summ: rows.__setitem__(0, {**rows[0], "id": "forged_unique_99999"}),
                    "mismatch vs canonical",
                ),
                (
                    "scored_false",
                    lambda rows, summ: rows.__setitem__(0, {**rows[0], "scored": False}),
                    "scored=true",
                ),
                (
                    "bad_category",
                    lambda rows, summ: rows.__setitem__(0, {**rows[0], "category": "bogus_cat"}),
                    "invalid category",
                ),
                (
                    "summary_ok_zero",
                    lambda rows, summ: summ.__setitem__("ok", 0),
                    "summary ok",
                ),
            ):
                with self.subTest(bfcl_tamper=label):
                    ab = operator_final.prepare(run, submission, gpus=1, base_port=18123)
                    _write_bfcl(ab / "output/bfcl", ok_count=4906)
                    rpath = ab / "output/bfcl/results.jsonl"
                    spath = ab / "output/bfcl/summary.json"
                    rows = [json.loads(l) for l in rpath.read_text().splitlines() if l.strip()]
                    summ = json.loads(spath.read_text())
                    mutator(rows, summ)
                    rpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    spath.write_text(json.dumps(summ) + "\n", encoding="utf-8")
                    write_complete_tau_output(ab / "output/tau", reward=0.5)
                    (ab / "process.json").write_text(json.dumps({"state": "finished", "exit_code": 0}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, err_pat):
                        operator_final.finish(run, ab, 0)

            # 9. Auxiliary BFCL launchers enforce the 3-value tool_call_parser allowlist.
            for aux_name in ("eval_bfcl_native_profiled.sh", "serve_bfcl_remote.sh"):
                aux_script = ROOT / "task_profiles/_shared/references/eval_tooluse_four_gpu" / aux_name
                aux_res = subprocess.run(
                    ["bash", str(aux_script)],
                    env={"PATH": "/usr/bin:/bin", "MODEL": "/tmp/m", "TOOL_CALL_PARSER": "bogus_parser"},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(aux_res.returncode, 2, aux_name)
                self.assertIn("unsupported TOOL_CALL_PARSER", aux_res.stderr)

            # 8. Untrusted run directories (cache, tmp, env_source, rpc/requests) rejected for encoder!
            import shutil

            shutil.rmtree(run / "references/bfcl_encoder")
            for bad_rel in ("cache/models/all-MiniLM-L6-v2", "tmp/enc", "env_source/enc", "rpc/requests/enc"):
                bad_enc = run / bad_rel
                bad_enc.mkdir(parents=True, exist_ok=True)
                (bad_enc / "config.json").write_text("{}\n", encoding="utf-8")
                old_override = os.environ.get("POSTTRAIN_BFCL_ENCODER_PATH")
                os.environ["POSTTRAIN_BFCL_ENCODER_PATH"] = str(bad_enc)
                try:
                    with self.assertRaisesRegex(ValueError, "untrusted run directory"):
                        operator_final.prepare(run, submission, gpus=1, base_port=18123)
                finally:
                    if old_override is None:
                        os.environ.pop("POSTTRAIN_BFCL_ENCODER_PATH", None)
                    else:
                        os.environ["POSTTRAIN_BFCL_ENCODER_PATH"] = old_override

    def test_tau_output_dir_symlink_and_private_publish_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, _ = _seed_tooluse_run(root)
            outside = root / "outside"
            outside.mkdir()

            # 1. Symlink leaf in --output-dir is rejected BEFORE resolve.
            leaf_link = root / "leaf_link"
            leaf_link.symlink_to(outside)
            with self.assertRaises(SystemExit) as ctx1:
                tau_eval_runner._validate_output_dir(run.resolve(), run, leaf_link, "lbl")
            self.assertIn("symlink", str(ctx1.exception).lower())

            # 2. Symlink ancestor under run/outputs/tau_eval is rejected BEFORE resolve.
            (run / "outputs").mkdir(parents=True, exist_ok=True)
            (run / "outputs/tau_eval").symlink_to(outside)
            with self.assertRaises(SystemExit) as ctx2:
                tau_eval_runner._validate_output_dir(run.resolve(), run, None, "lbl")
            self.assertIn("symlink", str(ctx2.exception).lower())

            # 3. Clean publish copies regular files and redacts API key; TOCTOU symlink fails.
            (run / "outputs/tau_eval").unlink()
            staged = root / "staged"
            (staged / "logs").mkdir(parents=True)
            (staged / "logs/driver.log").write_text("key=sk-super-secret-token\n", encoding="utf-8")
            (staged / "tau_summary.json").write_text('{"exit_code": 0}\n', encoding="utf-8")
            published = tau_eval_runner._publish_output_tree(
                staged,
                run_dir=run.resolve(),
                raw_run_dir=run,
                raw_output_dir=None,
                label="clean_lbl",
                redact_secret="sk-super-secret-token",
            )
            self.assertEqual(published, (run / "outputs/tau_eval/clean_lbl").resolve())
            self.assertIn("[REDACTED]", (published / "logs/driver.log").read_text(encoding="utf-8"))
            self.assertNotIn("sk-super-secret-token", (published / "logs/driver.log").read_text(encoding="utf-8"))

    def test_tau_driver_hardening_bash44_docker_user_and_slurm_guard(self) -> None:
        driver = ROOT / "task_profiles/_shared/references/eval_tooluse_four_gpu/run_tau_clean_tools_accounted_host.sh"
        src = driver.read_text(encoding="utf-8")
        # Syntax check passes cleanly.
        chk = subprocess.run(["bash", "-n", str(driver)], capture_output=True, text=True, check=False)
        self.assertEqual(chk.returncode, 0, chk.stderr)
        # P1-5: No Bash 5.1+ `wait -n -p`.
        self.assertNotIn("wait -n -p", src)
        # P0-4: Executable patches & task plan live in host-private work dir, never agent-writable LOGDIR.
        self.assertIn('PATCH_DIR="${TAU_PRIVATE_WORK_DIR}/pythonpatch"', src)
        self.assertIn('TASK_PLAN="${TAU_PRIVATE_WORK_DIR}/task_plan.tsv"', src)
        self.assertNotIn('PATCH_DIR="${LOGDIR}/pythonpatch"', src)
        self.assertNotIn('TASK_PLAN="${LOGDIR}/task_plan.tsv"', src)
        # P0-5: Every docker run carries --user "${TAU_DOCKER_USER}", _run_py_vllm uses -i, and mounts HOST_CONTROL_ROOT:ro.
        self.assertEqual(src.count("docker run "), src.count('--user "${TAU_DOCKER_USER}"'))
        self.assertIn('docker run --rm -i --user "${TAU_DOCKER_USER}"', src)
        self.assertIn('-v "${HOST_CONTROL_ROOT}:${HOST_CONTROL_ROOT}:ro"', src)
        # P1-7: Slurm rejects Docker bypass and waits for step_started before host timeout.
        self.assertIn("Tau Docker mode cannot bypass Slurm scheduler_exec", src)
        self.assertIn('step_started', src)

    def test_setup_tooluse_assets_print_plan_and_check(self) -> None:
        tool = ROOT / "tools/setup_tooluse_assets.py"
        plan_proc = subprocess.run(
            [sys.executable, str(tool), "--asset-source", "/tmp/nonexistent-tooluse", "--print-plan"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(plan_proc.returncode, 0, plan_proc.stderr)
        self.assertIn("all-MiniLM-L6-v2", plan_proc.stdout)


if __name__ == "__main__":
    unittest.main()
