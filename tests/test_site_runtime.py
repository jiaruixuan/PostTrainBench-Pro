import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from site_runtime import mount_args, verify_image


class SiteRuntimeTest(unittest.TestCase):
    def test_image_bytes_must_match_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "container.sif"
            image.write_bytes(b"immutable image")
            digest = "sha256:" + hashlib.sha256(image.read_bytes()).hexdigest()
            verify_image(str(image), "singularity", digest)
            image.write_bytes(b"different image")
            with self.assertRaisesRegex(ValueError, "digest"):
                verify_image(str(image), "singularity", digest)

    def test_docker_checks_resolved_digest(self):
        with patch("site_runtime.subprocess.run") as run:
            run.return_value.stdout = json.dumps([{"Id": "sha256:" + "a" * 64,
                "RepoDigests": ["example/model@sha256:" + "b" * 64]}])
            verify_image("example/model:latest", "docker", "sha256:" + "b" * 64)
            with self.assertRaisesRegex(ValueError, "digest"):
                verify_image("example/model:latest", "docker", "sha256:" + "c" * 64)

    def test_asset_mounts_preserve_per_run_model_selection(self):
        mounts = [{"source": "/datasets", "target": "/assets/benchmarks", "read_only": True},
                  {"source": "/models", "target": "/checkpoints/base_models", "read_only": True}]
        self.assertEqual(mount_args(json.dumps(mounts), "/runs/example"),
                         ["--bind", "/datasets:/assets/benchmarks:ro"])

    def test_asset_source_cannot_expose_control_tree_or_ancestors(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "runs/example"
            control = run / "host_control"
            control.mkdir(parents=True)
            alias = Path(directory) / "alias"
            alias.symlink_to(control)
            for source in (Path(directory), run, control, control / "child", alias):
                with self.subTest(source=source), self.assertRaisesRegex(ValueError, "host control"):
                    mount_args(json.dumps([{"source": str(source), "target": "/assets/benchmarks",
                                            "read_only": True}]), str(run))
