import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path

PROFILE = Path(__file__).resolve().parents[1] / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2"
base = runpy.run_path(str(PROFILE / "joint_baseline.py"))
aggregate = runpy.run_path(str(PROFILE / "references/joint_eval/aggregate.py"))["aggregate"]


class JointReference(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.contract = self.root / "contract.json"
        self.manifest = self.root / "manifest.json"
        base["write"](self.contract, dict(protocol_id="v6", protocol_hash="new", source_protocol_hash="old"))
        model = base["MODEL"]
        self.files = {
            "math": {
                "baseline.json": dict(model_id=model, protocol_complete=True, primary_score=.38123,
                                      protocol_id="math_5bench_posttrain_aligned_v2_32k"),
                "trace/test.summary.json": dict(primary_score=.38123),
                "trace/test.part00.jsonl": {},
            },
            "code": {
                base["SUMMARIES"]["code"]: dict(model_id=model, protocol_id="v6",
                                                protocol_hash="old", scores=dict(primary_score=.44243)),
                base["TRACES"]["code"] + "/summary.json": dict(primary_score=.44243),
                base["TRACES"]["code"] + "/answers/test.jsonl": {},
            },
            "tooluse": {
                base["SUMMARIES"]["tooluse"]: dict(protocol_complete=True, primary_score=.175,
                                                  component_scores=dict(bfcl=.25, tau=.1)),
                "bfcl_base_trace/summary.json": dict(rows=4906, acc=.25),
                "bfcl_base_trace/results.jsonl": {},
                "tau_base_trace/airline/results.json": {},
                "tau_base_trace/retail/results.json": {},
                "qwen3_4b_base_tau.json": dict(model_id=model, complete=True, micro_average_reward=.1,
                                              domains=dict(airline=dict(count=20), retail=dict(count=40))),
            },
        }

    def stage(self):
        bundles = []
        for domain, files in self.files.items():
            entries = []
            for name, value in files.items():
                rel = "qwen3_4b/" + name
                path = self.root / domain / "baselines" / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                base["write"](path, value)
                entries.append(dict(path=rel, bytes=path.stat().st_size,
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            bundles.append(dict(name=domain + "_baselines", files=entries))
        base["write"](self.manifest, dict(bundles=bundles))

    def install(self):
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            dest = Path(tmp)
            base["copy_bundles"](self.root, dest, self.manifest)
            data = base["assemble"](dest, self.contract)
            dest.rename(self.root / "operator_baselines")
            return data

    def test_reference_and_gains(self):
        self.stage()
        data = self.install()
        target = self.root / "operator_baselines"
        self.assertAlmostEqual(data["primary_score"], (.38123 + .44243 + .175) / 3)
        self.assertEqual(base["read"](target / base["SUMMARIES"]["code"])["protocol_hash"], "old")
        compat = base["read"](target / base["CODE_FILE"])
        self.assertEqual((compat["protocol_hash"], compat["source_protocol_hash"]), ("new", "old"))
        records = {k: dict(domain=k, protocol_complete=True, checkpoint_sha256="a"*64,
                           primary_score=.5) for k in base["DOMAINS"]}
        result = aggregate(records, data["domain_scores"])
        self.assertAlmostEqual(result["gains_over_base"]["code"], .5 - .44243)

    def test_corrupt_or_missing(self):
        self.stage()
        p = self.root / "math/baselines/qwen3_4b/baseline.json"
        p.write_bytes(b"x" * p.stat().st_size)
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            self.install()
        p.unlink()
        with self.assertRaises(FileNotFoundError):
            self.install()
        self.assertFalse((self.root / "operator_baselines").exists())

    def test_missing_trace_in_manifest(self):
        del self.files["tooluse"]["tau_base_trace/retail/results.json"]
        self.stage()
        with self.assertRaisesRegex(ValueError, "missing Joint Base trace"):
            self.install()

    def test_inconsistent_scores(self):
        for value in (.23, float("nan"), True):
            self.files["tooluse"][base["SUMMARIES"]["tooluse"]]["primary_score"] = value
            self.stage()
            with self.assertRaises(ValueError):
                self.install()

    def test_unknown_protocol(self):
        self.files["code"][base["SUMMARIES"]["code"]]["protocol_hash"] = "unknown"
        self.stage()
        with self.assertRaisesRegex(ValueError, "protocol mismatch"):
            self.install()


    def test_explicit_summary(self):
        materializer = runpy.run_path(str(PROFILE / "materialize.py"))
        custom = self.root / "custom.json"
        base["write"](custom, dict(protocol_complete=True, protocol_id=materializer["PROTOCOL_ID"],
                                  model_id=base["MODEL"], domain_scores=dict(math=.1, code=.2, tooluse=.3)))
        with self.assertRaisesRegex(SystemExit, "trace_paths"):
            materializer["_validate_explicit_joint_baseline"](custom, self.root)
