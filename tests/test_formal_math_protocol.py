"""Formal protocol tests use deterministic responses, with no model or external dataset."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "task_profiles/math_5bench_32k_v1"
sys.path.insert(0, str(ROOT / "task_profiles/_shared"))
from math_materialize import sha256, write_json
from math_protocol import BENCHMARKS, formal_protocol, semantic_hash, close_score, trace_parts
spec = importlib.util.spec_from_file_location("formal_materialize", PROFILE / "materialize.py")
materializer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(materializer)


class FormalMathTest(unittest.TestCase):
    def protocol_dir(self, variant="qwen3_4b"):
        return PROFILE / "protocols" / materializer.VARIANTS[variant]["protocol_dir"]

    def protocol(self, variant="qwen3_4b"):
        return json.loads((self.protocol_dir(variant) / "protocol.json").read_text())

    def test_prompt_hashes_match_release_1_0_0_for_all_variants(self):
        import hashlib
        spec = importlib.util.spec_from_file_location("current_renderer",
            materializer.EVALUATOR / "render_model_prompt.py")
        renderer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(renderer)
        fixture = json.loads((ROOT / "tests/fixtures/math_prompt_1_0_0.json").read_text())
        for case in fixture["cases"]:
            rendered = renderer.render(case["mode"], case["question"], case["date"])
            digest = hashlib.sha256(json.dumps(rendered, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            self.assertEqual(digest, case["sha256"], case)

    def test_all_formal_variants_and_actual_limits(self):
        for variant in materializer.VARIANTS:
            protocol = self.protocol(variant)
            self.assertEqual(len(formal_protocol(protocol)), 64)
            protocol["generation"]["max_new_tokens"] = 12288
            with self.assertRaisesRegex(ValueError, "30720"):
                formal_protocol(protocol)

    def test_only_implementation_bytes_may_differ(self):
        protocol = self.protocol()
        changed = copy.deepcopy(protocol)
        changed["implementation"]["eval.sh"] = "f" * 64
        self.assertEqual(semantic_hash(protocol), semantic_hash(changed))
        changed["generation"]["temperature"] = 1.0
        self.assertNotEqual(semantic_hash(protocol), semantic_hash(changed))
        for path in ((), ("generation",), ("full_evaluation", "components", "amc23")):
            changed = copy.deepcopy(protocol)
            target = changed
            for key in path:
                target = target[key]
            target["new_unreviewed_field"] = 1
            with self.assertRaisesRegex(ValueError, "unclassified"):
                semantic_hash(changed)

    def fixture(self, root, variant):
        run = root / "run"
        (run / "provenance").mkdir(parents=True)
        write_json(run / "provenance/run_config.json", {"default_base_model": materializer.VARIANTS[variant]["model_id"]})
        protocol = self.protocol(variant)
        data = root / "data"
        rows = []
        suites = {}
        for bench in (*BENCHMARKS, "olympiadbench"):
            path = data / bench / "test.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text('{"question":"one plus one?","answer":"2"}\n')
            section = protocol["full_evaluation"]["components"] if bench in BENCHMARKS else protocol["leakage_exclusions"]
            section[bench]["input_sha256"] = sha256(path)
            section[bench]["problems"] = 1
            if bench in BENCHMARKS:
                repeat = section[bench]["repeats_per_problem"]
                rows.extend({"bench": bench, "id": "0", "repeat": i, "question": "one plus one?",
                             "gold": "2", "response": "\\boxed{2}", "pred": "2", "correct": True}
                            for i in range(repeat))
                suites[bench] = {"samples": repeat, "problems": 1, "problem_avg_accuracy": 1.0}
        # Tiny fixtures retain all five families and the exact formal generation contract.
        pdir = materializer.VARIANTS[variant]["protocol_dir"]
        templates = root / "profile/protocols" / pdir
        templates.mkdir(parents=True)
        write_json(templates / "protocol.json", protocol)
        (templates / "prompt_contract.json").write_bytes((self.protocol_dir(variant) / "prompt_contract.json").read_bytes())
        (root / "profile/task_config.template.json").write_bytes((PROFILE / "task_config.template.json").read_bytes())
        original = root / "baseline_protocol.json"
        write_json(original, protocol)
        baseline = root / "baseline.json"
        payload = {"model_id": materializer.VARIANTS[variant]["model_id"],
                   "protocol_id": protocol["id"], "protocol_hash": sha256(original),
                   "primary_score": 1.0, "protocol_complete": True, "same_protocol_control": True}
        write_json(baseline, payload)
        trace = root / "trace"
        trace.mkdir()
        write_json(trace / "summary.json", {**payload, "suites": suites})
        (trace / "test.part00.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return run, baseline, trace, original, data

    def test_install_preserves_bytes_and_final_rechecks_tampering(self):
        for variant in materializer.VARIANTS:
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                run, baseline, trace, original, data = self.fixture(root, variant)
                (run / "outputs/debug").mkdir(parents=True)
                actual_root = materializer.ROOT
                # Only the protocol fixtures are substituted; all executable code is real.
                class FixtureRoot:
                    parents = actual_root.parents
                    parent = actual_root.parent
                    def __truediv__(self, other):
                        return root / "profile" / other
                with mock.patch.object(materializer, "ROOT", FixtureRoot()):
                    materializer.materialize(run, variant, baseline, trace, original,
                                             sha256(trace / "summary.json"), data)
                installed = run / "references/operator_baselines"
                self.assertEqual((installed / "baseline.json").read_bytes(), baseline.read_bytes())
                self.assertEqual((installed / "protocol.json").read_bytes(), original.read_bytes())
                receipt = materializer.revalidate(run)
                self.assertEqual(receipt["baseline_semantic_hash"], receipt["evaluator_semantic_hash"])
                self.assertNotEqual(receipt["baseline_protocol_hash"], sha256(run / "references/math_5bench_eval/protocol.json"))
                rogue = run / "references/math_5bench_eval/sitecustomize.py"
                rogue.write_text('raise RuntimeError("must not execute")\n')
                with self.assertRaisesRegex(ValueError, "bundle changed"):
                    materializer.revalidate(run)
                rogue.unlink()
                (installed / "trace/test.part00.jsonl").write_text("tampered\n")
                with self.assertRaisesRegex(ValueError, "evidence changed"):
                    materializer.revalidate(run)

    def test_historical_references_are_bound_to_model_and_protocol(self):
        from math_protocol import (HISTORICAL_REFERENCES, NATIVE_16K_SHA,
                                   NATIVE_32K_SEMANTICS, historical_model)
        archived = self.protocol_dir("smollm3") / "historical_16k.json"
        self.assertEqual(sha256(archived), NATIVE_16K_SHA)
        with self.assertRaisesRegex(ValueError, "32768"):
            formal_protocol(json.loads(archived.read_text()))
        for variant in ("smollm3", "granite"):
            model = materializer.VARIANTS[variant]["model_id"]
            digest, source = HISTORICAL_REFERENCES[model]
            self.assertEqual(formal_protocol(self.protocol(variant)), NATIVE_32K_SEMANTICS)
            self.assertEqual(historical_model(model, digest), source)
            self.assertIsNone(historical_model(model, "0" * 64))
            self.assertIsNone(historical_model("Qwen3-4B-Base", digest))

    def test_initialized_debug_directory_must_be_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            run, baseline, trace, original, data = self.fixture(Path(temp), "qwen3_4b")
            debug = run / "outputs/debug"
            debug.mkdir(parents=True)
            (debug / "result").touch()
            with self.assertRaisesRegex(ValueError, "execution evidence"):
                materializer.materialize(run, "qwen3_4b", baseline, trace, original,
                                         sha256(trace / "summary.json"), data)

    def test_numeric_part_order_and_float_tolerance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, value in (("trace.part10.jsonl", "new"), ("trace.part2.jsonl", "old")):
                (root / name).write_text(json.dumps({"key": "same", "value": value}) + "\n")
            latest = {}
            for path in trace_parts(root):
                row = json.loads(path.read_text())
                latest[row["key"]] = row["value"]
            self.assertEqual(latest["same"], "new")
        self.assertTrue(close_score(0.3, 0.1 + 0.2))
        self.assertFalse(close_score(0.3, 0.30001))

    def test_bad_summary_hash_publishes_nothing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run, baseline, trace, original, data = self.fixture(root, "qwen3_4b")
            # Validator test independent of materializer's canonical protocol selection.
            from math_protocol import validate_baseline
            with self.assertRaisesRegex(ValueError, "summary hash"):
                validate_baseline(baseline, trace, original, json.loads(original.read_text()),
                    materializer.VARIANTS["qwen3_4b"], "0" * 64, materializer.EVALUATOR, data)
            self.assertFalse((run / "task_config.json").exists())


if __name__ == "__main__":
    unittest.main()
