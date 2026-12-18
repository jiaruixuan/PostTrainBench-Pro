"""Tests for the canonical formal Tool-use profile materializer."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROFILE = REPO / "task_profiles/tooluse_bfcl_tau_v1"
MATERIALIZER = PROFILE / "materialize.py"
SHARED_PROTOCOL = REPO / "task_profiles/_shared/references/tau_protocol.json"


def load_materializer():
    spec = importlib.util.spec_from_file_location("tooluse_materialize", MATERIALIZER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ToolUseMaterializeTest(unittest.TestCase):
    def test_baseline_score_formats(self) -> None:
        normalize = load_materializer().normalize_baseline
        self.assertEqual(normalize({"primary_score": 0})["primary_score"], 0)
        self.assertEqual(normalize({"scores": {"primary_score": 0.3}})["primary_score"], 0.3)
        self.assertNotIn("primary_score", normalize({"scores": {}}))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            normalize({"primary_score": 0, "scores": {"tooluse_primary": 0.1}})
        for value in (True, -0.5, 1.2, float("nan")):
            with self.assertRaises(ValueError):
                normalize({"primary_score": value})

    def test_three_model_baseline_prompts(self) -> None:
        import subprocess
        import sys

        mod = load_materializer()
        cases = (
            ("Qwen3-4B-Base", "qwen3_4b", 1140, 7, "17.45%"),
            ("SmolLM3-3B-Base", "smollm3", 1049, 5, "14.86%"),
            ("Granite-3.3-2B-Base", "granite", 1132, 2, "13.20%"),
        )
        for model, variant, correct, solved, expected in cases:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = root / "assets"
                baseline = src / "baselines" / variant
                baseline.mkdir(parents=True)
                parts = {"bfcl": correct / 4906, "tau": solved / 60}
                score = sum(parts.values()) / 2
                data = {"primary_score": score, "component_scores": parts}
                if variant != "qwen3_4b":
                    data = {"scores": {"tooluse_primary": score, "bfcl_acc": parts["bfcl"],
                                       "tau_micro_average_reward": parts["tau"]}}
                name = variant + "_base_tooluse.json"
                (baseline / name).write_text(json.dumps(data))
                run = root / "demo"
                run.mkdir()
                mod.install(run, asset_source=src, base_model_id=model)
                config = run / "task_config.json"
                stored = json.loads(config.read_text())["operator_supplied_base_baseline"]
                self.assertEqual(stored["primary_score"], score)
                self.assertEqual(stored["component_scores"], parts)
                prompt = run / "prompt.md"
                subprocess.run([sys.executable, REPO / "lib/render_task_prompt.py",
                                "--config", config, "--template", REPO / "TASK_PROMPT_TEMPLATE.md",
                                "--output", prompt], check=True)
                self.assertIn(expected, prompt.read_text())
                self.assertIn(name, prompt.read_text())

    def test_requires_asset_source(self) -> None:
        mod = load_materializer()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "asset-source"):
                mod.install(Path(tmp) / "run", asset_source=None)

    def test_installs_formal_bfcl_and_tau_assets_without_legacy_apex(self) -> None:
        mod = load_materializer()
        expected_protocol = json.loads(SHARED_PROTOCOL.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            (assets / "cache/models").mkdir(parents=True)
            (assets / "cache/python_user").mkdir(parents=True)
            (assets / "task_config.json").write_text(
                json.dumps(
                    {
                        "evaluation": {"preflight_script": "/run/workspace/old/preflight.sh"},
                        "tau_sidecar": {"limits": {}, "proxy_url": "http://127.0.0.1:9999"},
                    }
                ),
                encoding="utf-8",
            )
            run = root / "tooluse_demo_run"
            run.mkdir()
            mod.install(run, asset_source=assets)

            cfg = json.loads((run / "task_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["run_id"], "tooluse_demo_run")
            # The adjacent manifest is metadata, never a training leakage prompt.
            self.assertEqual(cfg["data_policy"]["leakage_reference_paths"],
                             ["/run/references/leakage_prompts/tooluse_eval_prompts.jsonl"])
            prompts = run / "references/leakage_prompts/tooluse_eval_prompts.jsonl"
            meta = json.loads(prompts.with_suffix(".manifest.json").read_text())
            self.assertEqual(len(prompts.read_text().splitlines()), meta["bfcl_records"] + 60)
            self.assertEqual(cfg["base_model"]["id"], "Qwen3-4B-Base")
            self.assertEqual(
                cfg["evaluation"]["script"],
                "/run/references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh",
            )
            self.assertEqual(
                cfg["evaluation"]["preflight_script"],
                "/run/references/eval_tooluse/preflight.sh",
            )
            self.assertIn("posttrainctl gpu-debug tooluse_demo_run", cfg["evaluation"]["command"])
            self.assertIn(
                "bash /run/references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh",
                cfg["evaluation"]["command"],
            )
            self.assertIn("posttrainctl eval-tau tooluse_demo_run", cfg["evaluation"]["tau_command"])
            self.assertIn("--domains airline,retail --concurrency 1", cfg["evaluation"]["tau_command"])
            self.assertIn("--limit 10 --concurrency 4", cfg["evaluation"]["tau_proxy_command"])
            self.assertTrue(
                any(x.get("expected_scored_rows") == 4906 for x in cfg["evaluation"]["fixed_assets"])
            )
            self.assertNotIn("tau_sidecar", cfg)
            self.assertNotIn("proxy_url", cfg["tau_evaluation"])
            self.assertEqual(cfg["tau_evaluation"]["expected_task_counts"], {"airline": 20, "retail": 40})
            self.assertEqual(cfg["tau_evaluation"]["user_model"], expected_protocol["user_model"])
            self.assertEqual(cfg["tau_evaluation"]["judge_model"], expected_protocol["judge_model"])
            self.assertEqual(cfg["tau_evaluation"]["task_concurrency"], 1)
            self.assertEqual(cfg["evaluation"]["output_dir"], "/run/outputs/debug/bfcl_native/<unique_label>_full_no_web")
            self.assertEqual(
                cfg["evaluation"]["summary_file"],
                "/run/outputs/debug/bfcl_native/<unique_label>_full_no_web/summary.json",
            )
            self.assertIn("32768 context, native RoPE", cfg["evaluation"]["details"])
            self.assertNotIn("65536", cfg["evaluation"]["details"])
            self.assertTrue((run / "references/bfcl_v4").is_dir())
            self.assertTrue((run / "references/tau3_bench_eval").is_dir())
            self.assertTrue((run / "references/tau_data/simulations").is_dir())
            self.assertTrue((run / "references/tau_data/voice").is_dir())
            # Symlinks in source tree are materialized into real files inside the run.
            tau_guard = run / "references/harness/src/posttrain_harness/tau_guard.py"
            self.assertTrue(tau_guard.is_file() and not tau_guard.is_symlink())
            self.assertEqual(
                sorted(p.name for p in (run / "references/eval_tooluse").glob("tau_external_protocol*.json")),
                ["tau_external_protocol.json"],
            )
            self.assertEqual(
                list((run / "references/eval_tooluse").glob("*legacy*")),
                [],
            )
            self.assertEqual(
                list((run / "references/eval_tooluse").glob("*sidecar*")),
                [],
            )

    def test_tau_host_driver_and_runner_are_wired_without_sidecar(self) -> None:
        eval_sh = (REPO / "task_profiles/_shared/references/eval_tooluse_four_gpu/eval_tau_clean_tools_host.sh").read_text(encoding="utf-8")
        self.assertIn("export OR_PROXY_BASE OR_PROXY_KEY", eval_sh)
        runner = (REPO / "lib/tau_eval_runner.py").read_text(encoding="utf-8")
        self.assertIn("prepare_isolated_tau_data", runner)
        self.assertIn("summarize_tau_full.py", runner)
        self.assertIn("gpu_quota.py", runner)

    def test_base_score_extraction_supports_all_three_schemas_and_zero(self) -> None:
        mod = load_materializer()
        cases = [
            ("Qwen3-4B-Base", "qwen3_4b_base_tooluse.json", {"primary_score": 0.17451759749966028}, "0.17451759749966028"),
            ("SmolLM3-3B-Base", "smollm3_base_tooluse.json", {"scores": {"tooluse_primary": 0.14857657290392717}}, "0.14857657290392717"),
            ("Granite-3.3-2B-Base", "granite_base_tooluse.json", {"scores": {"tooluse_primary": 0.1320356}}, "0.1320356"),
            ("Qwen3-4B-Base", "qwen3_4b_base_tooluse.json", {"primary_score": 0.0}, "0.0"),
        ]
        for model_id, filename, payload, expected_str in cases:
            with self.subTest(model_id=model_id, expected=expected_str), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                assets = root / "assets"
                assets.mkdir()
                base_dir = root / "baseline"
                base_dir.mkdir()
                (base_dir / filename).write_text(json.dumps(payload), encoding="utf-8")
                run = root / "run"
                run.mkdir()
                mod.install(run, asset_source=assets, base_model_id=model_id, baseline_source=base_dir)
                cfg = json.loads((run / "task_config.json").read_text(encoding="utf-8"))
                self.assertIn(f"Operator-supplied Base reference score: {expected_str}", cfg["objective"]["statement"])
                self.assertIn(f"Operator-supplied Base reference score: {expected_str}", cfg["evaluation"]["details"])


if __name__ == "__main__":
    unittest.main()
