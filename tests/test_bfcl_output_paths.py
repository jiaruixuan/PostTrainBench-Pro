"""Check full BFCL candidate paths with the shipped wrapper, merger and evidence reader."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
from run_evidence import evaluation_artifacts


class BfclOutputPathsTest(unittest.TestCase):
    def test_label_and_explicit_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "demo"
            run.mkdir()
            assets = root / "assets"
            assets.mkdir()
            subprocess.run([
                sys.executable, ROOT / "task_profiles/tooluse_bfcl_tau_v1/materialize.py",
                "--run-dir", run, "--asset-source", assets, "--baseline-source", assets,
            ], check=True)
            config = json.loads((run / "task_config.json").read_text())
            evaluation = config["evaluation"]
            subprocess.run([
                sys.executable, ROOT / "lib/render_task_prompt.py", "--config", run / "task_config.json",
                "--template", ROOT / "TASK_PROMPT_TEMPLATE.md", "--output", run / "prompt.md",
            ], check=True)
            prompt = (run / "prompt.md").read_text()
            self.assertIn("LABEL=<unique_label>", prompt)
            self.assertIn(evaluation["summary_file"], prompt)
            self.assertIn("$OUT/summary.json", prompt)

            refs = run / "references/eval_tooluse"
            wrapper = (refs / "eval_bfcl_full_no_web_single_gpu.sh").read_text()
            # Evaluate the real path assignment without starting vLLM.
            assignment, = [line for line in wrapper.splitlines() if line.startswith("OUT=")]
            self.assertIn('"$MERGER" --output-dir "$OUT"', wrapper)
            spec = importlib.util.spec_from_file_location("merger", refs / "merge_bfcl_four_shards.py")
            merger = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(merger)
            expected = {}
            for label, override in [("ckpt_a", ""), ("ckpt_b", ""), ("ckpt_a", "/run/outputs/debug/custom")]:
                actual = subprocess.check_output(
                    ["bash", "-c", assignment + '\n' + 'printf "%s" "$OUT"'],
                    env={"LABEL": label, "OUT": override}, text=True,
                )
                summary = (override + "/summary.json" if override else
                           evaluation["summary_file"].replace("<unique_label>", label))
                self.assertEqual(actual + "/summary.json", summary)
                output = run / actual.removeprefix("/run/")
                output.mkdir(parents=True)
                shards = []
                for i, categories in enumerate(merger.SHARD_CATEGORIES):
                    shard = output / f"shard{i}.jsonl"
                    with shard.open("w") as stream:
                        for category in categories:
                            for row in range(merger.CATEGORY_COUNTS[category]):
                                record = {"id": f"{category}_{row}", "category": category, "ok": True}
                                stream.write(json.dumps(record) + "\n")
                    shards.append(shard)
                merger.merge_shards(shards, output)
                expected[summary.removeprefix("/run/")] = 4906
            found = evaluation_artifacts(run, config)["artifacts"]
            self.assertEqual({a["artifact"]: a["content"]["rows"] for a in found}, expected)
