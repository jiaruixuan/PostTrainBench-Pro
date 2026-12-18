"""Tests for blank-server Code v6 asset specification and setup tooling."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROFILE = REPO / "task_profiles" / "code_dual_base_5bench_v6_single_gpu"
SPEC_PATH = PROFILE / "asset_spec.json"
REQ_PATH = PROFILE / "requirements-py310.txt"
TOOL = REPO / "tools" / "setup_code_assets.py"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class CodeAssetSpecTest(unittest.TestCase):
    def test_asset_spec_is_complete_and_matches_protocol(self) -> None:
        spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
        protocol = json.loads((PROFILE / "protocol" / "protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["schema_version"], 1)
        self.assertEqual(spec["protocol_id"], protocol["id"])
        self.assertEqual(spec["env_var"], "POSTTRAIN_CODE_ASSETS")
        self.assertEqual(spec["runtime"]["python_version"], "3.10.20")
        self.assertEqual(
            set(spec["vendor_sources"].keys()),
            {"bigcodebench", "cruxeval", "evalplus", "livecodebench"},
        )
        self.assertEqual(spec["vendor_sources"]["evalplus"]["version"], "0.3.1")
        self.assertEqual(len(spec["inputs"]), 10)
        for item in spec["inputs"]:
            self.assertRegex(item["sha256"], HEX64)
            self.assertGreater(item["bytes"], 0)

    def test_requirements_py310_is_pinned_and_clean(self) -> None:
        lines = [line.strip() for line in REQ_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreater(len(lines), 100)
        self.assertIn("numpy==1.21.2", lines)
        self.assertIn("pandas==2.0.3", lines)
        self.assertIn("pytest==8.2.0", lines)
        for line in lines:
            self.assertNotIn("file://", line)
            self.assertNotIn(" @ /", line)
            self.assertFalse(line.startswith("/"))


class SetupCodeAssetsCliTest(unittest.TestCase):
    def test_print_plan_succeeds_without_existing_assets(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(TOOL), "--asset-source", "/tmp/nonexistent-code-assets", "--print-plan"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("POSTTRAIN_CODE_ASSETS", proc.stdout)
        self.assertIn("--build-runtime", proc.stdout)

    def test_check_fails_on_empty_dir_and_passes_on_valid_synthetic_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_dir = root / "empty"
            empty_dir.mkdir()
            fail_proc = subprocess.run(
                [sys.executable, str(TOOL), "--asset-source", str(empty_dir), "--check", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fail_proc.returncode, 2)
            report = json.loads(fail_proc.stdout)
            self.assertFalse(report["ok"])
            self.assertTrue(report["issues"])

            # Build a tiny valid synthetic spec and matching asset tree
            asset_dir = root / "assets"
            sample_bytes = b'{"task_id": "demo"}\n'
            sample_sha = hashlib.sha256(sample_bytes).hexdigest()
            syn_spec = {
                "schema_version": 1,
                "track": "code_dual_base_5bench_v6_single_gpu",
                "protocol_id": "synthetic_proto",
                "env_var": "POSTTRAIN_CODE_ASSETS",
                "default_relative_path": "system/task_assets/synthetic",
                "runtime": {
                    "python_version": "3.10.20",
                    "container_prefix": "/run/references/code_multibench_eval/runtime/py310",
                    "relative_dir": "code_multibench_eval/runtime/py310",
                    "requirements_file": "requirements-py310.txt",
                    "delivery": "harness_managed_read_only_mount",
                },
                "vendor_sources": {
                    "evalplus": {
                        "package": "evalplus",
                        "version": "0.3.1",
                        "relative_dir": "code_multibench_eval/vendor/evalplus",
                    }
                },
                "required_files": ["code_multibench_eval/eval.sh"],
                "inputs": [
                    {"path": "CRUXEval/cruxeval.jsonl", "bytes": len(sample_bytes), "sha256": sample_sha}
                ],
            }
            spec_file = root / "spec.json"
            spec_file.write_text(json.dumps(syn_spec), encoding="utf-8")

            (asset_dir / "code_multibench_eval").mkdir(parents=True)
            (asset_dir / "code_multibench_eval" / "eval.sh").write_text("#!/bin/sh\n", encoding="utf-8")
            py_bin = asset_dir / "code_multibench_eval" / "runtime" / "py310" / "bin" / "python"
            py_bin.parent.mkdir(parents=True)
            py_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            py_bin.chmod(0o755)
            py_sha = hashlib.sha256(py_bin.read_bytes()).hexdigest()
            (asset_dir / "code_multibench_eval" / "runtime_install_receipt.json").write_text(
                json.dumps({"delivery": "copied_snapshot", "python_sha256": py_sha}),
                encoding="utf-8",
            )
            (asset_dir / "code_multibench_eval" / "vendor" / "evalplus" / "_vendor" / "evalplus").mkdir(parents=True)
            (asset_dir / "code_multibench_eval" / "vendor" / "evalplus" / "_vendor" / "evalplus" / "__init__.py").write_text("", encoding="utf-8")
            (asset_dir / "code_multibench_inputs" / "CRUXEval").mkdir(parents=True)
            (asset_dir / "code_multibench_inputs" / "CRUXEval" / "cruxeval.jsonl").write_bytes(sample_bytes)

            ok_proc = subprocess.run(
                [sys.executable, str(TOOL), "--spec", str(spec_file), "--asset-source", str(asset_dir), "--check", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stdout + ok_proc.stderr)
            self.assertTrue(json.loads(ok_proc.stdout)["ok"])

            # P1-12 negative checks: non-executable python, missing receipt, or empty vendor dir must fail.
            py_bin.chmod(0o644)
            bad_exec = subprocess.run(
                [sys.executable, str(TOOL), "--spec", str(spec_file), "--asset-source", str(asset_dir), "--check", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(bad_exec.returncode, 2)
            self.assertIn("not executable", bad_exec.stdout)
            py_bin.chmod(0o755)

            (asset_dir / "code_multibench_eval" / "runtime_install_receipt.json").unlink()
            bad_receipt = subprocess.run(
                [sys.executable, str(TOOL), "--spec", str(spec_file), "--asset-source", str(asset_dir), "--check", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(bad_receipt.returncode, 2)
            self.assertIn("runtime install receipt", bad_receipt.stdout)
            (asset_dir / "code_multibench_eval" / "runtime_install_receipt.json").write_text(
                json.dumps({"delivery": "copied_snapshot", "python_sha256": py_sha}),
                encoding="utf-8",
            )

            import shutil
            # Empty marker directory (missing __init__.py) MUST fail check_vendor_ready.
            (asset_dir / "code_multibench_eval" / "vendor" / "evalplus" / "_vendor" / "evalplus" / "__init__.py").unlink()
            bad_marker = subprocess.run(
                [sys.executable, str(TOOL), "--spec", str(spec_file), "--asset-source", str(asset_dir), "--check", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(bad_marker.returncode, 2)
            self.assertIn("missing file 'evalplus/__init__.py'", bad_marker.stdout)

            shutil.rmtree(asset_dir / "code_multibench_eval" / "vendor" / "evalplus" / "_vendor" / "evalplus")
            bad_vendor = subprocess.run(
                [sys.executable, str(TOOL), "--spec", str(spec_file), "--asset-source", str(asset_dir), "--check", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(bad_vendor.returncode, 2)
            self.assertIn("empty vendor payload", bad_vendor.stdout)

    def test_materialize_respects_posttrain_code_assets_env(self) -> None:
        env = os.environ.copy()
        env["POSTTRAIN_CODE_ASSETS"] = "/tmp/custom_code_assets_env_test"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import importlib.util; from pathlib import Path; "
                f"spec = importlib.util.spec_from_file_location('m', {str(PROFILE / 'materialize.py')!r}); "
                "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
                "print(mod.DEFAULT_ASSET_SOURCE)",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "/tmp/custom_code_assets_env_test")


    def test_materialize_auto_setup_hook_triggers_only_when_enabled(self) -> None:
        import importlib.util
        from unittest import mock

        spec = importlib.util.spec_from_file_location("code_mat_auto", PROFILE / "materialize.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            asset_dir = Path(tmp) / "assets"
            asset_dir.mkdir()
            tools_dir = str(REPO / "tools")
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            import setup_code_assets

            with mock.patch.object(setup_code_assets, "build_runtime") as m_build, \
                 mock.patch.object(setup_code_assets, "bootstrap_vendor") as m_vendor, \
                 mock.patch.object(setup_code_assets, "fetch_inputs") as m_fetch:
                mod.ensure_assets_ready(asset_dir, auto_setup=False, dataset_repo="org/ds")
                m_build.assert_not_called()
                m_vendor.assert_not_called()
                m_fetch.assert_not_called()

                mod.ensure_assets_ready(asset_dir, auto_setup=True, dataset_repo="org/ds")
                m_build.assert_called_once()
                m_vendor.assert_called_once()
                m_fetch.assert_called_once()


class SharedCodeAssetsTest(unittest.TestCase):
    def test_fetch_and_check_use_the_same_directory(self):
        from unittest.mock import patch
        sys.path.insert(0, str(REPO / "tools"))
        import setup_code_assets as assets

        data = b"example"
        spec = {
            "inputs": [{"path": "bench/x", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}],
            "required_files": ["code_multibench_inputs/input_manifest.json"],
            "runtime": {"relative_dir": "runtime"}, "vendor_sources": {},
        }

        def download(url, target, token):
            self.assertTrue(url.endswith("/code/bench/x"))
            target.parent.mkdir(parents=True)
            target.write_bytes(data)

        for layout in ("code_multibench_inputs", "inputs", "code/inputs"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / layout).mkdir(parents=True)
                py_bin = root / "runtime/bin/python"
                py_bin.parent.mkdir(parents=True)
                py_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                py_bin.chmod(0o755)
                (root / "runtime_install_receipt.json").write_text(
                    json.dumps({"delivery": "copied_snapshot", "python_sha256": hashlib.sha256(py_bin.read_bytes()).hexdigest()}),
                    encoding="utf-8",
                )
                with patch.object(assets, "_download_file", download):
                    assets.fetch_inputs(spec, root, repo="org/data")
                (root / "code_multibench_inputs").mkdir(exist_ok=True)
                self.assertEqual(assets.resolve_code_inputs_dir(root), root / layout)
                self.assertTrue(assets.check_assets(spec, root)["ok"])
                (root / layout / "bench/x").write_bytes(b"changed")
                self.assertFalse(assets.check_assets(spec, root)["ok"])
                self.assertFalse((root / "code_multibench_eval").exists())

    def test_concurrent_auto_setup_provisions_once(self):
        import importlib.util
        import time
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch

        spec = importlib.util.spec_from_file_location("code_setup", PROFILE / "materialize.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def build(spec, root, **kwargs):
            time.sleep(.05)
            binary = root / spec["runtime"]["relative_dir"] / "bin/python"
            binary.parent.mkdir(parents=True)
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            binary.chmod(0o755)
            (root / "code_multibench_eval/runtime_install_receipt.json").write_text(
                json.dumps({"delivery": "copied_snapshot", "python_sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}),
                encoding="utf-8",
            )

        def bootstrap(spec, root):
            for name, info in spec["vendor_sources"].items():
                payload = root / info["relative_dir"] / mod.assets.vendor_payload(name)
                marker_file = payload / mod.assets.VENDOR_PAYLOAD_FILES[name]
                marker_file.parent.mkdir(parents=True, exist_ok=True)
                marker_file.write_text("# stub\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=4) as pool:
            with patch.object(mod.assets, "build_runtime", side_effect=build) as runtime, \
                 patch.object(mod.assets, "bootstrap_vendor", side_effect=bootstrap) as vendor, \
                 patch.dict(os.environ, {"POSTTRAIN_CODE_DATASET_REPO": ""}):
                futures = [pool.submit(mod.ensure_assets_ready, Path(tmp), auto_setup=True) for _ in range(4)]
                for task in futures:
                    task.result(timeout=10)
                runtime.assert_called_once()
                vendor.assert_called_once()

    def test_code_and_joint_share_read_only_assets(self):
        from concurrent.futures import ThreadPoolExecutor
        sys.path.insert(0, str(REPO / "lib"))
        sys.path.insert(0, str(REPO / "tests"))
        import operator_final
        from test_joint_v2_end_to_end import seed_joint_release_datasets, seed_ready_code_runtime_and_vendors

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "assets"
            inputs = shared / "code/inputs"
            (inputs / "LiveCodeBench").mkdir(parents=True)
            (inputs / "input_manifest.json").write_text("{}")
            (root / "math").mkdir()
            (root / "tool/cache/models/all-MiniLM-L6-v2").mkdir(parents=True)
            (root / "empty_baseline").mkdir()

            # Default Code materialization MUST fail closed when runtime/vendor are missing!
            incomplete_run = root / "run_incomplete"
            incomplete_run.mkdir()
            fail_mat = subprocess.run(
                [sys.executable, PROFILE / "materialize.py", "--run-dir", incomplete_run,
                 "--asset-source", shared, "--base-model-id", "Qwen3-4B-Base",
                 "--baseline-source", root / "empty_baseline"],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(fail_mat.returncode, 0)
            self.assertIn("incomplete Code v6 runtime/vendor", fail_mat.stderr)

            seed_ready_code_runtime_and_vendors(shared)
            cache = shared / "code_multibench_eval"
            vendor = cache / "vendor/bigcodebench"
            (vendor / "scripts").mkdir(parents=True, exist_ok=True)
            scorer = "vendor/bigcodebench/scripts/evaluate_bigcodebench_local.py"
            for old in ("protocol.json", "eval.sh", scorer):
                (cache / old).write_text("stale")

            def snapshot():
                return {p: p.stat().st_mtime_ns for p in shared.rglob("*")}

            before = snapshot()

            ds = root / "datasets"
            seed_joint_release_datasets(ds)

            # Load the real CLI with an isolated, synthetic release manifest.
            joint_cli = root / "joint_cli.py"
            joint_cli.write_text(
                "import runpy, sys, pathlib\n"
                "mod = runpy.run_path(sys.argv.pop(1))['main']\n"
                f"mod.__globals__['RELEASE_MANIFEST'] = pathlib.Path({str(ds / 'manifest.json')!r})\n"
                "sys.exit(mod())\n"
            )

            def install(i):
                run = root / f"run_{i}"
                run.mkdir()
                if i % 2:
                    script = REPO / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/materialize.py"
                    args = ["--code-asset-source", shared, "--math-benchmark-source", root / "math",
                            "--tooluse-asset-source", root / "tool", "--datasets-root", ds]
                else:
                    script = PROFILE / "materialize.py"
                    args = ["--asset-source", shared, "--base-model-id", "Qwen3-4B-Base",
                            "--baseline-source", root / "empty_baseline"]
                result = subprocess.run([sys.executable, *([joint_cli] if i % 2 else []), script, "--run-dir", run, *args],
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                refs = run / "references"
                evaluator = refs / "code_multibench_eval"
                for name in ("eval.sh", scorer):
                    self.assertEqual((evaluator / name).read_bytes(),
                                     (PROFILE / "references/code_multibench_eval" / name).read_bytes())
                self.assertEqual((evaluator / "protocol.json").read_bytes(),
                                 (PROFILE / "protocol/protocol.json").read_bytes())
                self.assertTrue((evaluator / "runtime_install_receipt.json").is_file())
                self.assertTrue((refs / "code_multibench_inputs/input_manifest.json").is_file())
                mounts = json.loads((refs / "payload_mounts.json").read_text())["mounts"]
                targets = {m["target"] for m in mounts}
                self.assertNotIn("references/code_multibench_eval/vendor", targets)
                self.assertIn("references/code_multibench_eval/vendor/bigcodebench/official_bigcodebench", targets)
                scripts = run / "scripts"
                if i % 2:
                    _, binds = operator_final._stage_joint(
                        run, scripts, 1, 9000, "test",
                        encoder_snapshot=run / "references/bfcl_encoder/all-MiniLM-L6-v2",
                    )
                    folder = "code_evaluator"
                else:
                    _, binds = operator_final._stage_code(run, scripts, 1, 9000, "test")
                    folder = "evaluator"
                self.assertTrue((scripts / folder / scorer).is_file())
                self.assertIn(f"/operator/scripts/{folder}/vendor/bigcodebench/official_bigcodebench",
                              {m["target"] for m in binds if m["mode"] == "ro"})

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(install, range(4)))
            self.assertEqual(snapshot(), before)

    def test_container_payload_mount_args_targets_container_run_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_x"
            (run_dir / "references").mkdir(parents=True)
            src = Path(tmp) / "shared_runtime"
            src.mkdir()
            (run_dir / "references" / "payload_mounts.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "mounts": [
                            {
                                "source": str(src),
                                "target": "references/code_multibench_eval/runtime",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    "bash",
                    "-c",
                    f'source "{REPO}/lib/common.sh"; container_payload_mount_args "{run_dir}"',
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            lines = proc.stdout.strip().splitlines()
            self.assertEqual(
                lines,
                ["--bind", f"{src}:/run/references/code_multibench_eval/runtime:ro"],
            )


if __name__ == "__main__":
    unittest.main()
