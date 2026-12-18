"""One list of agent harnesses, checked mechanically.

Grok was added to the dispatcher but not to the four other places that carried
their own copy of the list, so a harness could exist and still be rejected by
the supervisor.  These assertions make an accidental second copy visible.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lib"))

import agent_harnesses as registry  # noqa: E402

CONSUMERS = (
    "lib/cancel_run.py",
    "lib/supervisor_lease.py",
    "lib/supervisor_readiness.py",
    "lib/supervise_external_agent_run.sh",
)


class AgentHarnessRegistryTest(unittest.TestCase):
    def test_the_harnesses_are_registered(self) -> None:
        self.assertEqual(
            set(registry.names()),
            {"codex", "claude", "grok", "dsh", "antigravity"},
        )

    def test_every_entry_declares_what_consumers_read(self) -> None:
        allowed_recovery = {
            "fresh-session-recovery",
            "exact-session-resume",
            "exact-conversation-resume",
        }
        for name, entry in registry.HARNESSES.items():
            self.assertEqual(
                set(entry),
                {"supervisor", "session_id", "recovery", "restart_limit"},
                name,
            )
            self.assertIsInstance(entry["session_id"], bool, name)
            self.assertIn(entry["recovery"], allowed_recovery, name)
            self.assertIsInstance(entry["restart_limit"], int, name)
            self.assertGreaterEqual(entry["restart_limit"], -1, name)

    def test_every_supervisor_named_by_the_registry_exists(self) -> None:
        for name, entry in registry.HARNESSES.items():
            self.assertTrue(
                (REPO / "lib" / entry["supervisor"]).is_file(),
                f"{name} names a missing supervisor: {entry['supervisor']}",
            )

    def test_the_external_supervisor_asks_the_registry(self) -> None:
        text = (REPO / "lib/supervise_external_agent_run.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("accepts-external-run", text)
        self.assertIn("restart-limit", text)
        # The allow-list used to be a bash case alternation; that is the shape
        # that silently rejected grok.
        self.assertNotRegex(text, r"case \"\$AGENT_HARNESS\" in\s*\n\s*[a-z|]+\)")

    def test_no_consumer_carries_a_second_copy_of_the_list(self) -> None:
        for relative in CONSUMERS:
            text = (REPO / relative).read_text(encoding="utf-8")
            # A Python tuple/list of harness names, or a bash alternation.
            self.assertNotRegex(
                text,
                r'\(\s*"codex"\s*,\s*"claude"',
                relative,
            )
            for name in registry.names():
                self.assertNotRegex(text, rf"{name}\|[a-z]", relative)


if __name__ == "__main__":
    unittest.main()
