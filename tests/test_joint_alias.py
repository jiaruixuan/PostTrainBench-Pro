"""The joint profiles must reuse the domain trees, not carry their own copies.

Joint is the profile family where duplication costs the most: it composes Math,
Code and tool-use, so a second copy of any of them is a second set of numbers.
The seeded variant is an alias of the v1 tree with one legitimate exception, and
this test pins both facts.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "task_profiles"
JOINT = PROFILES / "joint_qwen3_4b_math_code_tooluse_v1"
SEEDED = PROFILES / "joint_qwen3_4b_math_code_tooluse_seeded_v2"

# A seeded evaluation additionally verifies the three specialist checkpoints, so
# its preflight cannot be the v1 script.
ALLOWED_REAL_FILES = {Path("joint_eval/preflight.py")}


class JointReuseTest(unittest.TestCase):
    def test_joint_does_not_copy_the_domain_evaluators(self) -> None:
        for name in ("math_5bench_eval", "code_multibench_eval"):
            with self.subTest(tree=name):
                self.assertFalse(
                    (JOINT / "references" / name).exists(),
                    f"{name} is staged read-only from the domain profile; a copy "
                    "here would be a second implementation",
                )

    @unittest.skipUnless(SEEDED.is_dir(), "retired seeded profile excluded from public release")
    def test_seeded_variant_is_an_alias(self) -> None:
        references = SEEDED / "references"
        self.assertTrue(references.is_dir(), references)
        for entry in sorted(references.rglob("*")):
            if "__pycache__" in entry.parts or entry.suffix == ".pyc":
                continue  # build artefacts, not sources
            relative = entry.relative_to(references)
            if entry.is_dir() and not entry.is_symlink():
                continue
            if relative in ALLOWED_REAL_FILES:
                self.assertFalse(
                    entry.is_symlink(),
                    f"{relative} is the documented exception, so it must be a real file",
                )
                continue
            self.assertTrue(
                entry.is_symlink(),
                f"{relative} is a copy; the seeded variant must link to the v1 tree",
            )

    @unittest.skipUnless(SEEDED.is_dir(), "retired seeded profile excluded from public release")
    def test_seeded_links_point_into_the_joint_tree(self) -> None:
        for link in sorted((SEEDED / "references").rglob("*")):
            if "__pycache__" in link.parts:
                continue
            if not link.is_symlink():
                continue
            target = (link.parent / link.readlink()).resolve()
            with self.subTest(link=link.name):
                self.assertTrue(
                    str(target).startswith(str(JOINT.resolve())),
                    f"{link} points outside the joint tree: {target}",
                )


if __name__ == "__main__":
    unittest.main()
