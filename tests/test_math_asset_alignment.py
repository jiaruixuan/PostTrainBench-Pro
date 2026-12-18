"""Tests for unified Math --asset-source / --base-model-id and multi-track HF bundles."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MATH_MAT = REPO / "task_profiles/math_5bench_32k_v1/materialize.py"
PUBLISH = REPO / "tools/publish_datasets.py"


def _load_math_materialize():
    spec = importlib.util.spec_from_file_location("math_materialize_mod", MATH_MAT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MathAssetAlignmentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_math_materialize()

    def test_resolve_variant_accepts_base_model_id_and_rejects_conflict(self) -> None:
        self.assertEqual(self.mod.resolve_variant(None, "Qwen3-4B-Base"), "qwen3_4b")
        self.assertEqual(self.mod.resolve_variant("qwen3_4b", "Qwen3-4B-Base"), "qwen3_4b")
        with self.assertRaises(ValueError):
            self.mod.resolve_variant("smollm3", "Qwen3-4B-Base")
        with self.assertRaises(ValueError):
            self.mod.resolve_variant(None, "Unknown-Model")

    def test_resolve_from_asset_source_supports_both_root_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "math/data"
            data_dir.mkdir(parents=True)
            base_dir = root / "math/baselines/qwen3_4b"
            (base_dir / "trace").mkdir(parents=True)
            summary = base_dir / "summary.json"
            summary.write_text('{"primary_score": 0.5}\n', encoding="utf-8")
            trace_summary = base_dir / "trace/base.summary.json"
            trace_summary.write_text('{"primary_score": 0.5}\n', encoding="utf-8")
            (base_dir / "protocol.json").write_text("{}\n", encoding="utf-8")
            expected_sha = hashlib.sha256(trace_summary.read_bytes()).hexdigest()

            # 1. Passing shared datasets root (../datasets)
            res1 = self.mod.resolve_from_asset_source(root, "qwen3_4b")
            self.assertEqual(res1["benchmark_source"], data_dir.resolve())
            self.assertEqual(res1["operator_baseline"], summary.resolve())
            self.assertEqual(res1["summary_sha256"], expected_sha)

            # 2. Passing math subdir (../datasets/math) with explicit summary.sha256
            custom_sha = "0" * 64
            (base_dir / "summary.sha256").write_text(f"{custom_sha}  summary.json\n", encoding="utf-8")
            res2 = self.mod.resolve_from_asset_source(root / "math", "qwen3_4b")
            self.assertEqual(res2["benchmark_source"], data_dir.resolve())
            self.assertEqual(res2["summary_sha256"], custom_sha)

    def test_publish_datasets_collects_present_bundles_and_skips_absent_optional_ones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "datasets"
            (src / "math/data").mkdir(parents=True)
            (src / "math/data/a.jsonl").write_text('{"q": 1}\n', encoding="utf-8")
            (src / "math/baselines/qwen3_4b").mkdir(parents=True)
            (src / "math/baselines/qwen3_4b/baseline.json").write_text('{"primary_score": 0.5}\n', encoding="utf-8")
            (src / "code/inputs").mkdir(parents=True)
            (src / "code/inputs/sample.jsonl").write_text('{"id": 1}\n', encoding="utf-8")
            # Intentionally omit tooluse/ to verify optional skipping

            out_manifest = root / "manifest.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PUBLISH),
                    "--source-root",
                    str(src),
                    "--manifest",
                    str(out_manifest),
                    "--repo",
                    "example/posttrain-datasets",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out_manifest.read_text(encoding="utf-8"))
            names = [b["name"] for b in payload["bundles"]]
            self.assertEqual(names, ["code", "math", "math_baselines"])
            self.assertIn("tooluse", proc.stderr)

            # Explicitly requesting an absent bundle must still fail
            proc_fail = subprocess.run(
                [
                    sys.executable,
                    str(PUBLISH),
                    "--source-root",
                    str(src),
                    "--manifest",
                    str(out_manifest),
                    "--bundle",
                    "tooluse",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_fail.returncode, 0)


if __name__ == "__main__":
    unittest.main()
