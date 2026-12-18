"""The repository has one name, and its agent-facing reference ships with it.

`init-run` installs `ENVIRONMENT_DESCRIPTION.md` as the agent's
`posttrain-environment` skill, so that file is part of the contract, not an
optional document.  A reader should also find the canonical CLI name in the
README rather than a deployment directory name.
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class EnvironmentBrandingTest(unittest.TestCase):
    def test_canonical_name_is_used_by_operator_and_agent_surfaces(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        description = (ROOT / "ENVIRONMENT_DESCRIPTION.md").read_text(encoding="utf-8")
        control = (ROOT / "bin" / "posttrainctl").read_text(encoding="utf-8")
        config = (ROOT / "config.sh").read_text(encoding="utf-8")

        self.assertTrue(readme.startswith("# PostTrainBench-Pro\n"))
        self.assertIn("bin/posttrainctl", readme)
        self.assertIn("docs/environment-variables.md", readme)

        # The skill the agent loads names the same interface the CLI exposes.
        self.assertIn("name: posttrain-environment", description)
        self.assertIn("posttrainctl", description)

        # The repository is the harness; it does not call itself by the
        # directory it happens to be deployed into.
        self.assertNotIn("# Post-training Environment Instructions", control)
        self.assertIn("posttrain_environment_hf_cache", config)


if __name__ == "__main__":
    unittest.main()
