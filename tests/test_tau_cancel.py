"""Cancellation, base-model guard, and summarization tests for ``eval-tau``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lib"))
import container_posttrainctl_client  # noqa: E402
import rpc_broker  # noqa: E402
import tau_eval_runner  # noqa: E402


class TauEvalCancellationAndSummaryTest(unittest.TestCase):
    def test_rpc_broker_and_container_client_support_eval_tau_cancel(self) -> None:
        self.assertIn("eval-tau", rpc_broker.ALLOWED_COMMANDS)
        self.assertIn("eval-tau", rpc_broker.CANCELLABLE_COMMANDS)
        client_src = (REPO / "lib/container_posttrainctl_client.py").read_text(encoding="utf-8")
        self.assertIn('"eval-tau"', client_src)
        self.assertIn('{"gpu-debug", "train-run", "eval-tau"}', client_src)

    def test_terminate_process_group_stops_running_driver(self) -> None:
        proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
        try:
            tau_eval_runner._terminate_process_group(proc, grace_seconds=2.0)
            self.assertIsNotNone(proc.poll(), "driver process group survived termination")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def test_agent_eval_tau_forbids_base_model_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "tooluse_run"
            (run / "checkpoints/base_models/Qwen3-4B-Base").mkdir(parents=True)
            (run / "checkpoints/train_run_0001").mkdir(parents=True)
            (run / "task_config.json").write_text(
                json.dumps(
                    {
                        "base_model": {
                            "id": "Qwen3-4B-Base",
                            "runtime_evaluation_forbidden": True,
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                tau_eval_runner.resolve_model_path(
                    run, "/run/checkpoints/base_models/Qwen3-4B-Base", operator_final=False
                )
            self.assertIn("forbidden", str(ctx.exception).lower())

            # Candidate checkpoints under /run/checkpoints/ remain allowed.
            resolved = tau_eval_runner.resolve_model_path(
                run, "/run/checkpoints/train_run_0001", operator_final=False
            )
            self.assertEqual(resolved, (run / "checkpoints/train_run_0001").resolve())

    def test_summarize_tau_full_and_proxy_populates_micro_average_reward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "tau_data"
            sims = data_dir / "simulations"
            for domain, rewards in (("airline", [1.0, 0.0]), ("retail", [1.0, 1.0, 0.0])):
                d = sims / f"tau_demo_clean_tools_{domain}_test_all"
                d.mkdir(parents=True)
                payload = {
                    "simulations": [
                        {
                            "task_id": str(idx),
                            "termination_reason": "user_stop",
                            "reward_info": {"reward": r},
                            "messages": [
                                {"role": "assistant", "content": "done", "api_key": "sk-secret"}
                            ],
                        }
                        for idx, r in enumerate(rewards)
                    ]
                }
                (d / "results.json").write_text(json.dumps(payload), encoding="utf-8")

            out_dir = root / "out"
            plan = {
                "domains": ["airline", "retail"],
                "scope": "proxy",
                "operator_final": False,
                "env": {"RUN_PREFIX": "tau_demo", "TASK_SPLIT": "test"},
            }
            rc = tau_eval_runner._run_summarizer(
                run_dir=root,
                output_dir=out_dir,
                tau_data_dir=data_dir,
                plan=plan,
                label="demo",
            )
            self.assertEqual(rc, 0)
            reward, raw = tau_eval_runner._extract_tau_reward(out_dir)
            self.assertAlmostEqual(reward, 0.6)
            self.assertEqual(raw["scope"], "proxy")
            self.assertEqual(raw["total_tasks"], 5)
            # Verify secrets are redacted in agent-visible trajectories.
            traj = json.loads((out_dir / "trajectories/airline/results.json").read_text(encoding="utf-8"))
            self.assertEqual(traj["simulations"][0]["messages"][0]["api_key"], "[REDACTED]")

            # Strict full mode rejects partial 2+3 counts.
            strict_plan = dict(plan, scope="full", operator_final=True)
            rc_strict = tau_eval_runner._run_summarizer(
                run_dir=root,
                output_dir=root / "out_strict",
                tau_data_dir=data_dir,
                plan=strict_plan,
                label="demo",
            )
            self.assertNotEqual(rc_strict, 0)

    def test_summarizer_rejects_unresolved_infra_error_but_keeps_protocol_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "tau_data"
            sims = data_dir / "simulations" / "tau_demo_clean_tools_airline_test_all"
            sims.mkdir(parents=True)
            # Protocol premature stop (max_steps) with explicit reward=0.0 is valid.
            (sims / "results.json").write_text(
                json.dumps(
                    {
                        "simulations": [
                            {
                                "task_id": "2",
                                "termination_reason": "max_steps",
                                "reward_info": {"reward": 0.0},
                                "messages": [],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            plan = {
                "domains": ["airline"],
                "scope": "proxy",
                "operator_final": False,
                "env": {"RUN_PREFIX": "tau_demo", "TASK_SPLIT": "test"},
            }
            out_ok = root / "out_ok"
            rc_ok = tau_eval_runner._run_summarizer(
                run_dir=root, output_dir=out_ok, tau_data_dir=data_dir, plan=plan, label="ok"
            )
            self.assertEqual(rc_ok, 0)
            reward, raw = tau_eval_runner._extract_tau_reward(out_ok)
            self.assertEqual(reward, 0.0)
            self.assertEqual(raw["unresolved_failure_count"], 0)

            # Infrastructure error with missing reward_info must NOT silently score 0.0.
            (sims / "results.json").write_text(
                json.dumps(
                    {
                        "simulations": [
                            {
                                "task_id": "2",
                                "termination_reason": "infrastructure_error",
                                "info": {"error": "API disconnect", "error_type": "ConnectionError"},
                                "messages": [],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_bad = root / "out_bad"
            rc_bad = tau_eval_runner._run_summarizer(
                run_dir=root, output_dir=out_bad, tau_data_dir=data_dir, plan=plan, label="bad"
            )
            self.assertNotEqual(rc_bad, 0)
            reward_bad, raw_bad = tau_eval_runner._extract_tau_reward(out_bad)
            self.assertIsNone(reward_bad)
            self.assertEqual(raw_bad["infrastructure_error_count"], 1)


if __name__ == "__main__":
    unittest.main()
