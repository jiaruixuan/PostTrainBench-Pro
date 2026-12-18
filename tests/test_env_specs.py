"""Tests for env_specs/, tools/setup_envs.py, container recipes, and Code v6 seeding."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))

import setup_code_assets


class EnvSpecsTest(unittest.TestCase):
    def test_env_spec_requirements_and_patches_exist_and_are_clean(self) -> None:
        spec_dir = REPO / "env_specs"
        spec = json.loads((spec_dir / "env_spec.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["schema_version"], 1)
        for name in ("verl", "base"):
            entry = spec["envs"][name]
            req = spec_dir / entry["requirements"]
            patch = spec_dir / entry["source"]["patch"]
            self.assertTrue(req.is_file(), str(req))
            self.assertTrue(patch.is_file(), str(patch))
            req_text = req.read_text(encoding="utf-8")
            self.assertGreater(len(req_text.splitlines()), 50)
            self.assertNotIn("/HOME/", req_text)
            self.assertNotIn("file:///", req_text)
            self.assertIsNone(re.search(r"^\S+\s*@\s*/", req_text, re.MULTILINE))
            self.assertGreater(patch.stat().st_size, 100)
        base_req = (spec_dir / "requirements-base.txt").read_text(encoding="utf-8")
        verl_req = (spec_dir / "requirements-verl.txt").read_text(encoding="utf-8")
        self.assertIn("https://download.pytorch.org/whl/cu128", base_req)
        self.assertIn("https://download.pytorch.org/whl/cu130", verl_req)
        for pkg in ("faiss-cpu==1.11.0", "tree-sitter==0.26.0", "sentence-transformers"):
            self.assertIn(pkg, verl_req)

    def test_setup_envs_print_plan_runs(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools/setup_envs.py"), "--print-plan"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("[verl]", proc.stdout)
        self.assertIn("[base]", proc.stdout)

    def test_container_recipes_exist(self) -> None:
        self.assertTrue((REPO / "examples/singularity/posttrain_base.def").is_file())
        self.assertTrue((REPO / "examples/docker/posttrain.Dockerfile").is_file())

    def test_code_v6_shipped_files_require_no_shared_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "code_assets"
            for rel in setup_code_assets.load_spec()["required_files"]:
                if not rel.startswith("code_multibench_inputs/"):
                    self.assertTrue(setup_code_assets.required_file(target, rel).is_file(), rel)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
