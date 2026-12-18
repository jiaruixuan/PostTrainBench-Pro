"""The manifest's account of a release has to match the release.

`excluded` and `shipped_notes` are hand-maintained prose that a recipient reads
as fact, and nothing in the copy step derives them.  They drift silently: a
path moves, the entry stays, and the manifest starts claiming something untrue
about a tarball that has already left.  These tests pin the two claims to what
`iter_source_files` actually returns.
"""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "build_release", ROOT / "tools" / "build_release.py"
)
build_release = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_release)


class ExclusionAccuracy(unittest.TestCase):
    def setUp(self):
        self.shipped = [relative for _, relative in build_release.iter_source_files()]

    def test_the_real_tree_agrees_with_its_own_manifest(self):
        self.assertEqual(build_release.verify_exclusions(self.shipped), [])

    def test_an_excluded_entry_that_ships_is_caught(self):
        problems = build_release.verify_exclusions(self.shipped + ["config.local.sh"])
        self.assertEqual(len(problems), 1)
        self.assertIn("excluded but shipped: config.local.sh", problems[0])

    def test_a_file_under_an_excluded_directory_is_caught(self):
        problems = build_release.verify_exclusions(self.shipped + ["tests/internal/test_site.py"])
        self.assertEqual(len(problems), 1)
        self.assertIn("excluded but shipped: tests/internal", problems[0])

    def test_a_shipped_note_for_something_absent_is_caught(self):
        without_skills = [path for path in self.shipped if not path.startswith(".agents/")]
        problems = build_release.verify_exclusions(without_skills)
        self.assertIn("noted as shipped but absent: .agents", problems)

    def test_a_partial_exclusion_may_name_a_shipped_member(self):
        # slurm.sh ships while a site's own adapter does not; the entry
        # describes a filter, so matching it is not a contradiction.
        self.assertIn("lib/backends/adapters/*.sh", build_release.EXCLUDED_ROOTS)
        self.assertIn("lib/backends/adapters/*.sh", build_release.PARTIAL_EXCLUSIONS)
        self.assertIn("lib/backends/adapters/slurm.sh", self.shipped)
        self.assertEqual(build_release.verify_exclusions(self.shipped), [])

    def test_no_entry_appears_in_both_lists(self):
        overlap = set(build_release.EXCLUDED_ROOTS) & set(build_release.SHIPPED_NOTES)
        self.assertEqual(overlap, set())


class AgentInterfaceShips(unittest.TestCase):
    """init-run copies these into a run's workspace, so a release needs them."""

    def setUp(self):
        self.shipped = [relative for _, relative in build_release.iter_source_files()]

    def test_readme_links_ship(self):
        import re
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("](docs/infrastructure.png)", readme)
        for link in re.findall(r"\]\(([^)]+)\)", readme):
            path = link.split("#")[0]
            if path and "://" not in path:
                self.assertIn(path, self.shipped)

    def test_the_skills_ship(self):
        for skill in ("evaluation-evidence-contract",
                      "evaluation-readiness-preflight",
                      "llamafactory-train-preflight"):
            self.assertTrue(
                any(path.startswith(f".agents/skills/{skill}/") for path in self.shipped),
                f"init-run installs {skill}; a release without it cannot start a run",
            )

    def test_the_environment_description_ships(self):
        self.assertIn("ENVIRONMENT_DESCRIPTION.md", self.shipped)

    def test_env_specs_and_harbor_integration_ship(self):
        self.assertIn("env_specs/env_spec.json", self.shipped)
        self.assertIn("integrations/harbor/environment.py", self.shipped)
        self.assertIn("integrations/harbor/verifier.py", self.shipped)


if __name__ == "__main__":
    unittest.main()
