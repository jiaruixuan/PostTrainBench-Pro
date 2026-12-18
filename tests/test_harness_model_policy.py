"""A harness must not decide which models exist.

The provider decides that.  `dsh-run` used to accept exactly one model name and
one reasoning effort, so pointing it at a new model meant editing a shared
function -- the kind of change that breaks a different harness.  The model is
now validated only as a token, and what DSH genuinely cannot do (resume a
session) stays recorded as a capability.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CTL = (REPO / "bin/posttrainctl").read_text()


class HarnessModelPolicyTest(unittest.TestCase):
    def test_no_model_is_named_in_the_dsh_branch(self) -> None:
        self.assertNotIn('unsupported DSH model', CTL)
        self.assertNotIn('dsh-run requires --reasoning-effort max', CTL)

    def test_the_model_is_still_validated_as_a_token(self) -> None:
        self.assertIn('invalid DSH model', CTL)

    def test_an_org_scoped_model_id_is_accepted(self) -> None:
        # Providers name models `<org>/<model>`; the validator must not reject the
        # slash, only whitespace and control characters.
        self.assertIn("[A-Za-z0-9./_:-]", CTL)

    def test_the_credential_can_be_chosen_without_code(self) -> None:
        self.assertIn('credential_id="${DSH_CREDENTIAL_ID:-$model}"', CTL)

    def test_dsh_capability_is_recorded_not_enforced(self) -> None:
        self.assertIn('recovery_mode=fresh-session-recovery', CTL)


if __name__ == "__main__":
    unittest.main()
