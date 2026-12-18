"""Structural release-hygiene guards without embedding private identifiers."""
from __future__ import annotations

import hashlib
import importlib.util
import re
import subprocess
import sys
import unittest
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lib"))
import site_config  # noqa: E402

REMOVED_CLUSTER_VAR_RE = re.compile(
    r"\b(CONTROL_PLANE_NODE|PT_CONTROL_NODE|GPU_INDEX_OFFSET)\b"
)
EXPECTED_TRACKS = {
    "_shared",
    "code_dual_base_5bench_v6_single_gpu",
    "joint_qwen3_4b_math_code_tooluse_v2",
    "math_5bench_32k_v1",
    "tooluse_bfcl_tau_v1",
}
SKIP_DIRS = {".git", "__pycache__", "dist", "bfcl_v4", "tau_data", "tau3_bench_eval"}


def _load_release_module():
    spec = importlib.util.spec_from_file_location(
        "build_release_hygiene", REPO / "tools/build_release.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OpenSourceHygieneTest(unittest.TestCase):
    def test_no_provider_bridge_or_sse_proxy_shims_in_lib(self) -> None:
        shims = sorted(
            str(p.relative_to(REPO))
            for p in (REPO / "lib").glob("*.py")
            if p.name.endswith(("_bridge.py", "_sse_proxy.py"))
        )
        self.assertEqual(shims, [], f"unexpected provider shim scripts in lib/: {shims}")

    def test_exactly_four_formal_tracks(self) -> None:
        dirs = {p.name for p in (REPO / "task_profiles").iterdir() if p.is_dir()}
        self.assertEqual(dirs, EXPECTED_TRACKS)

    def test_no_exact_duplicate_source_files(self) -> None:
        by_hash: dict[str, list[str]] = defaultdict(list)
        for path in sorted(REPO.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(REPO)
            if any(part in SKIP_DIRS for part in rel.parts):
                continue
            if path.suffix not in {".py", ".sh", ".json"} or path.stat().st_size == 0:
                continue
            by_hash[hashlib.sha256(path.read_bytes()).hexdigest()].append(str(rel))
        dups = [paths for paths in by_hash.values() if len(paths) > 1]
        self.assertEqual(dups, [], f"unexpected duplicate source files: {dups}")

    def test_clean_default_config_and_relative_dsh_patch_resolution(self) -> None:
        cmd = (
            'source "$1/config.sh"; '
            'printf "%s\n" '
            '"$CLAUDE_BASE_URL" "$DSH_BASE_URL" "$ANTIGRAVITY_BASE_URL" '
            '"$GROK_BASE_URL" "$NETWORK_PROXY_URL" "$CUDA_TOOLKIT_PATH" "$DSH_PATCH_PATH"'
        )
        result = subprocess.run(
            ["env", "-i", "PATH=/usr/bin:/bin", "HOME=/tmp", "PT_CONFIG=/nonexistent", "PT_DSH_PATCH=runtime/dsh/default.patch.yml", "bash", "-c", cmd, "_", str(REPO)],
            capture_output=True,
            text=True,
            check=True,
        )
        values = result.stdout.splitlines()
        self.assertEqual(values[:5], ["", "", "", "", ""])
        self.assertEqual(values[5], "/usr/local/cuda")
        self.assertEqual(values[6], str(REPO / "runtime/dsh/default.patch.yml"))

    def test_removed_cluster_vars_absent(self) -> None:
        hits: list[str] = []
        skip_files = {"tests/test_opensource_hygiene.py"}
        for path in sorted(REPO.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(REPO)
            if str(rel) in skip_files or any(part in SKIP_DIRS for part in rel.parts):
                continue
            if path.suffix not in {".py", ".sh", ".json", ".md", ".yml", ".example", ""} and path.name != "posttrainctl":
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if REMOVED_CLUSTER_VAR_RE.search(text):
                hits.append(str(rel))
        self.assertEqual(hits, [], f"removed cluster variables still referenced: {hits}")

    def test_release_scanner_clean(self) -> None:
        release = _load_release_module()
        secrets: list[str] = []
        sites: list[str] = []
        for source, relative in release.iter_source_files():
            if relative == "tools/build_release.py" or source.is_symlink():
                continue
            found_secrets, found_sites = release.scan(source, Path(relative))
            secrets.extend(found_secrets)
            sites.extend(found_sites)
        self.assertEqual(secrets, [], f"release secret scan findings: {secrets}")
        self.assertEqual(sites, [], f"release site scan findings: {sites}")

    def test_example_docker_and_slurm_site_configs_validate(self) -> None:
        docker_cfg = site_config.load_site_config(REPO / "examples/sites/a100-docker.json")
        self.assertEqual(docker_cfg.backend, "local")
        self.assertEqual(docker_cfg.runtime, "docker")

        slurm_cfg = site_config.load_site_config(REPO / "examples/sites/slurm-gpu.json")
        self.assertEqual(slurm_cfg.backend, "slurm")
        self.assertEqual(slurm_cfg.runtime, "singularity")

    def test_harness_launch_templates_exist(self) -> None:
        for rel in (
            "examples/harnesses/README.md",
            "examples/harnesses/harness.env.example",
            "examples/harnesses/launch_agent.sh.example",
            "runtime/dsh/default.patch.yml.example",
        ):
            self.assertTrue((REPO / rel).is_file(), f"missing template: {rel}")


if __name__ == "__main__":
    unittest.main()
