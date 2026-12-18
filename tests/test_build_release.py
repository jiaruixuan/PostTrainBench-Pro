import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_release_tested", ROOT / "tools/build_release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseBuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "source"
        (self.repo / "lib").mkdir(parents=True)
        (self.repo / "lib/example.py").write_text("print('example')\n")
        (self.repo / ".agents/skills/example").mkdir(parents=True)
        (self.repo / ".agents/skills/example/SKILL.md").write_text("example skill")
        (self.repo / "ENVIRONMENT_DESCRIPTION.md").write_text("runtime reference")
        (self.repo / "task_profiles/example").mkdir(parents=True)
        (self.repo / "task_profiles/example/eval_host.sh").write_text("#!/bin/sh\nexit 0\n")
        self.dist = self.repo / "dist"
        self.patch = patch.multiple(release, REPO=self.repo, DIST=self.dist)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_manifest_counts_skeleton_and_rebuild_preserves_existing_version(self):
        self.assertEqual(release.build("1.0.1", False), 0)
        target = self.dist / "posttrain-environment-1.0.1"
        manifest = json.loads((target / "RELEASE_MANIFEST.json").read_text())
        self.assertEqual(manifest["file_count"], len(manifest["files"]))
        self.assertEqual(len(manifest["files"]), 8)
        (target / "sentinel").write_text("keep this version")
        self.assertEqual(release.build("1.0.1", False), 2)
        self.assertEqual((target / "sentinel").read_text(), "keep this version")

    def test_private_path_in_public_example_blocks_publication(self):
        (self.repo / "examples").mkdir()
        (self.repo / "examples/site.json").write_text(json.dumps({"root": "/" + "HOME/private-user/project"}))
        self.assertEqual(release.build("1.0.1", False), 2)
        self.assertFalse((self.dist / "posttrain-environment-1.0.1").exists())
        self.assertFalse((self.dist / "posttrain-environment-1.0.1.tar.gz").exists())

    def test_external_symlink_blocks_publication(self):
        outside = Path(self.tmp.name) / "external.txt"
        outside.write_text("outside")
        (self.repo / "lib/escape").symlink_to(outside)
        self.assertEqual(release.build("1.0.1", False), 2)
        self.assertFalse((self.dist / "posttrain-environment-1.0.1.tar.gz").exists())

    def test_failed_requested_tests_do_not_publish_archive(self):
        with patch.object(release.subprocess, "run") as run:
            run.return_value.returncode = 1
            run.return_value.stdout = "verification failed"
            run.return_value.stderr = ""
            self.assertEqual(release.build("1.0.1", True), 1)
        self.assertFalse((self.dist / "posttrain-environment-1.0.1").exists())
        self.assertFalse((self.dist / "posttrain-environment-1.0.1.tar.gz").exists())

    def test_package_name_and_version_cannot_escape_dist(self):
        for version, name in (("../escape", "package"), ("1.0.1", "../package")):
            with self.subTest(version=version, name=name), self.assertRaises(ValueError):
                release.build(version, False, name)
