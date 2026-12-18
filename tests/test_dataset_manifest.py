"""`datasets/manifest.json` has to describe the inputs the profiles verify.

The manifest is the only thing that says where a benchmark file comes from, and
the materialiser is the thing that refuses a file whose hash moved.  If the two
disagree, a fresh checkout downloads bytes that cannot be staged -- which is
exactly the failure this test exists to make impossible to ship.
"""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "datasets/manifest.json"
PROTOCOL = (
    REPO
    / "task_profiles/math_5bench_32k_v1/protocols/qwen3_4b/protocol.json"
)
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def entries() -> dict[str, dict]:
    found: dict[str, dict] = {}
    for bundle in manifest()["bundles"]:
        for entry in bundle["files"]:
            found[f"{bundle['name']}/{entry['path']}"] = entry
    return found


class ManifestShapeTest(unittest.TestCase):
    def test_every_entry_is_pinned(self) -> None:
        for key, entry in entries().items():
            with self.subTest(entry=key):
                self.assertRegex(entry["sha256"], HEX64)
                self.assertGreater(entry["bytes"], 0)

    def test_bundles_say_where_they_land(self) -> None:
        for bundle in manifest()["bundles"]:
            with self.subTest(bundle=bundle["name"]):
                self.assertTrue(bundle["dest"].startswith("datasets/"))
                self.assertIn(bundle["source"], {"public", "private", "upstream"})

    def test_hosted_bundles_match_repository_visibility(self) -> None:
        data = manifest()
        for bundle in data["bundles"]:
            if bundle["source"] != "upstream":
                self.assertEqual(bundle["source"], "private" if data["private"] else "public")
        self.assertTrue(manifest().get("repo"))
        self.assertNotIn("<set", manifest()["repo"])


class ProtocolParityTest(unittest.TestCase):
    """The five Math components are pinned twice; the two pins must agree."""

    def setUp(self) -> None:
        self.protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        self.pins = self.protocol["full_evaluation"]["components"]

    def test_every_component_is_in_the_manifest(self) -> None:
        available = entries()
        for name, spec in self.pins.items():
            with self.subTest(component=name):
                key = f"math/{name}/test.jsonl"
                self.assertIn(key, available, f"{key} missing from the manifest")
                self.assertEqual(available[key]["sha256"], spec["input_sha256"])
                self.assertEqual(available[key]["bytes"] > 0, True)

    def test_the_leakage_reference_is_pinned_too(self) -> None:
        leakage = self.protocol.get("leakage_exclusions") or {}
        for name, spec in leakage.items():
            key = f"math/{name}/test.jsonl"
            with self.subTest(component=name):
                self.assertIn(key, entries())
                self.assertEqual(entries()[key]["sha256"], spec["input_sha256"])

    def test_fetched_bytes_match_the_manifest(self) -> None:
        """Only runs when the data has been fetched; never fails a bare checkout."""
        root = REPO.parent
        checked = 0
        for bundle in manifest()["bundles"]:
            for entry in bundle["files"]:
                path = root / bundle["dest"] / entry["path"]
                if not path.is_file():
                    continue
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(digest, entry["sha256"], str(path))
                checked += 1
        if checked == 0:
            self.skipTest("benchmark inputs are not fetched")


if __name__ == "__main__":
    unittest.main()
