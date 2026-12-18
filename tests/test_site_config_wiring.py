"""The site file has to reach the running harness, with predictable precedence.

A validated schema that nothing reads would be worse than no schema: it would
look like the deployment is declared somewhere.  These tests source the real
`config.sh` with `POSTTRAIN_SITE` set and check what the harness actually sees.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "tests/fixtures/sites/slurm-singularity.json"
CONFIG = REPO / "config.sh"


def run_config(extra_env: dict[str, str], script: str = "") -> subprocess.CompletedProcess:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(Path.home()),
        **extra_env,
    }
    body = f'source "{CONFIG}"\n{script}\n'
    return subprocess.run(
        ["bash", "-c", body], capture_output=True, text=True, env=env
    )


class SiteWiringTest(unittest.TestCase):
    def test_site_values_reach_the_harness(self) -> None:
        result = run_config(
            {"POSTTRAIN_SITE": str(EXAMPLE)},
            'echo "backend=$SITE_BACKEND"; echo "image=$IMAGE_PATH"; '
            'echo "isolated=$CONTAINER_NETWORK_ISOLATION"; echo "run=$RUN_ROOT"',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("backend=slurm", result.stdout)
        self.assertIn("isolated=shared", result.stdout)
        self.assertIn("/posttrain-environment/system/images/posttrain_base.sif", result.stdout)
        self.assertIn("run=/shared/posttrain", result.stdout)

    def test_caller_environment_wins_over_the_site_file(self) -> None:
        result = run_config(
            {
                "POSTTRAIN_SITE": str(EXAMPLE),
                "IMAGE_PATH": "/tmp/caller-image.sif",
            },
            'echo "image=$IMAGE_PATH"',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("image=/tmp/caller-image.sif", result.stdout)

    def test_site_file_wins_over_the_local_override_file(self) -> None:
        payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        payload["container"]["network_isolation"] = "isolated"
        payload["network"]["port_lease"] = "none"
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site.json"
            site.write_text(json.dumps(payload), encoding="utf-8")
            result = run_config(
                {"POSTTRAIN_SITE": str(site)},
                'echo "isolated=$CONTAINER_NETWORK_ISOLATION"',
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("isolated=isolated", result.stdout)

    def test_an_invalid_site_file_aborts_instead_of_half_configuring(self) -> None:
        result = run_config(
            {"POSTTRAIN_SITE": "/nonexistent/site.json"},
            'echo "should-not-run"',
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to start", result.stderr)
        self.assertNotIn("should-not-run", result.stdout)

    def test_a_site_file_with_a_protocol_field_is_refused(self) -> None:
        payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        payload["container"]["max_new_tokens"] = 32768
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / "site.json"
            site.write_text(json.dumps(payload), encoding="utf-8")
            result = run_config({"POSTTRAIN_SITE": str(site)}, 'echo "should-not-run"')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("protocol/score field", result.stderr)


if __name__ == "__main__":
    unittest.main()
