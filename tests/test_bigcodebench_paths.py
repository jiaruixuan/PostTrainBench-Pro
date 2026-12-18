"""Exercise Code and Joint's shared scoring script without a model or vendor installs."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

PROFILE = Path(__file__).resolve().parents[1] / "task_profiles/code_dual_base_5bench_v6_single_gpu"
REFS = PROFILE / "references"
BUNDLE = REFS / "code_multibench_eval"


class BigCodeBenchPaths(unittest.TestCase):
    def test_shipped_protocol_and_baselines(self):
        protocol = json.loads((PROFILE / "protocol/protocol.json").read_text())
        payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(payload).hexdigest()
        readiness = runpy.run_path(str(REFS / "baseline_code_readiness.py"))
        self.assertEqual(readiness["PROTOCOL_HASH"], digest)
        scorer = BUNDLE / "posttrain_aligned/score_posttrain_aligned.sh"
        self.assertEqual(protocol["implementation"][scorer.name],
                         hashlib.sha256(scorer.read_bytes()).hexdigest())
        baselines = list((REFS / "operator_baselines").glob("*_base_posttrain_code.json"))
        self.assertEqual(len(baselines), 3)
        for path in baselines:
            self.assertEqual(json.loads(path.read_text())["protocol_hash"], digest)

    @unittest.skipUnless(shutil.which("setsid") and sys.platform.startswith("linux"),
                         "the scoring launcher requires Linux and setsid")
    def test_clean_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "bundle"
            shutil.copytree(BUNDLE, bundle)
            out = root / "out"
            answers = out / "answers"
            answers.mkdir(parents=True)
            generator = (bundle / "posttrain_aligned/generate_posttrain_aligned.sh").read_text()
            protocol = json.loads((PROFILE / "protocol/protocol.json").read_text())
            for name in protocol["components"]:
                if name.startswith("bigcodebench_"):
                    self.assertIn(f'$OUT/answers/{name}.jsonl', generator)
                (answers / f"{name}.jsonl").write_text(json.dumps({"name": name}) + "\n")

            # Only external scoring dependencies are replaced. The shell launcher,
            # both split invocations and the Python aggregation run unmodified.
            runtime = bundle / "runtime/py310/bin"
            runtime.mkdir(parents=True)
            python = runtime / "python"
            python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
            python.chmod(0o755)
            (runtime / "sleep").write_text("#!/bin/sh\n/bin/sleep 0.05\n")
            (runtime / "sleep").chmod(0o755)
            vendor = bundle / "vendor"
            for rel in ("cruxeval/scripts/evaluate_cruxeval.py",
                        "evalplus/scripts/summarize_evalplus_results.py",
                        "bigcodebench/scripts/evaluate_bigcodebench_local.py",
                        "livecodebench/scripts/evaluate_livecodebench_local.py"):
                path = vendor / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(STUB)
            module = vendor / "evalplus/_vendor/evalplus"
            module.mkdir(parents=True, exist_ok=True)
            (module / "__init__.py").touch()
            (module / "evaluate.py").write_text("# Results supplied by the summary fixture.\n")
            result = subprocess.run(
                ["bash", str(bundle / "posttrain_aligned/score_posttrain_aligned.sh")],
                env=dict(os.environ, OUT=str(out), REFS=str(root), LIMIT=""),
                capture_output=True, text=True, timeout=45,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((out / "summary.json").read_text())
            for split, expected in (("complete", 1), ("instruct", 0)):
                name = f"bigcodebench_{split}"
                self.assertTrue((out / "evals" / f"{name}.eval.json").is_file())
                self.assertEqual(summary["per_benchmark"][name]["score"], expected)
                self.assertFalse((answers / f"{split}.jsonl").exists())
                self.assertFalse((out / "evals" / f"{split}.eval.json").exists())
            self.assertEqual(summary["families"]["bigcodebench"]["score"], 0.5)
            self.assertEqual(summary["primary_score"], 0.1)


STUB = '''
import json, sys
from pathlib import Path

def arg(name):
    return Path(sys.argv[sys.argv.index(name) + 1])

score = {"pass_at_1": 0, "pass@1": 0, "total": 1, "correct": 0}
if "bigcodebench" in __file__:
    name = json.loads(arg("--answers").read_text())["name"]
    assert name in ("bigcodebench_complete", "bigcodebench_instruct")
    assert arg("--output").name == name + ".eval.json"
    if name == "bigcodebench_complete":
        score.update({"pass@1": 100, "correct": 1})
elif "evalplus" in __file__:
    score = {k: {"plus_accuracy": 0, "plus_correct": 0, "total": 1}
             for k in ("humaneval_plus", "mbpp_plus")}
arg("--output").write_text(json.dumps(score))
print(json.dumps({"event": "evaluated"}))
'''
