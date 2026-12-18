"""A bare-metal site must not be rejected for not being this cluster.

These assumptions were found by running the harness on a real A100 box whose
hostname is not hn1, whose container runtime is Docker and which has no Slurm.
The end-to-end evidence is that run itself; what is pinned here is the part that
can be checked without such a machine: which scheduler commands each backend
actually needs, and that the node/image validators no longer hard-code this
cluster's names.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CTL = REPO / "bin/posttrainctl"
COMMON = REPO / "lib/common.sh"


class SchedulerCommandTest(unittest.TestCase):
    def test_squeue_and_scontrol_are_only_needed_by_allocation(self) -> None:
        text = CTL.read_text(encoding="utf-8")
        for command in ("need_cmd squeue", "need_cmd scontrol", "need_cmd srun"):
            for match in re.finditer(re.escape(command), text):
                context = text[max(0, match.start() - 400):match.start()]
                with self.subTest(command=command, at=match.start()):
                    self.assertIn(
                        "allocation)",
                        context,
                        f"{command} is required outside an allocation branch",
                    )

    def test_local_backend_requires_no_scheduler_binary(self) -> None:
        text = CTL.read_text(encoding="utf-8")
        local_branch = text[text.index("    local)\n      : # nothing to submit to"):][:120]
        self.assertNotIn("need_cmd", local_branch)


class NodeAndImageTest(unittest.TestCase):
    def test_physical_node_is_validated_by_shape(self) -> None:
        text = COMMON.read_text(encoding="utf-8") + CTL.read_text(encoding="utf-8")
        self.assertNotIn('{"hn1", "hn2"}', text)
        self.assertIn("[A-Za-z0-9][A-Za-z0-9._-]{0,63}", text)

    def test_docker_image_is_accepted_as_a_reference(self) -> None:
        common = COMMON.read_text(encoding="utf-8")
        self.assertIn('("image_path", "IMAGE_PATH", "image")', common)
        self.assertIn('if runtime == "docker":', common)
        self.assertTrue(
            re.search(r"docker image inspect \"\$IMAGE_PATH\"", common),
            "require_image must verify the image exists for a docker site",
        )

    def test_physical_transport_may_be_local(self) -> None:
        text = COMMON.read_text(encoding="utf-8") + CTL.read_text(encoding="utf-8")
        self.assertNotIn('transport != "srun"', text)
        self.assertIn('{"srun", "local"}', text)


if __name__ == "__main__":
    unittest.main()
