"""Port-ownership guard: refuse to start on an occupied port.

The behaviour under test is deliberately unforgiving:

* a free port passes;
* a listener owned by this run passes only when its pid is explicitly allowed;
* any other listener fails, and so does a listener whose owner cannot be read;
* the guard never picks another port and never kills anything.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
LIB = HARNESS / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

import port_guard as pg  # noqa: E402

LISTEN_LINE = (
    "  0: 0100007F:{port_hex} 00000000:0000 0A "
    "00000000:00000000 00:00000000 00000000 1000 0 {inode} 1 "
    "0000000000000000 100 0 0 10 0"
)
HEADER = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode"


def listening_socket() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    return sock


class ParseTest(unittest.TestCase):
    def test_extracts_listen_inode_for_port(self):
        text = "\n".join([HEADER, LISTEN_LINE.format(port_hex="1FBB", inode=99999)])
        self.assertEqual(pg._listen_inodes_from_text(text, 8123), {99999})

    def test_ignores_other_ports(self):
        text = "\n".join([HEADER, LISTEN_LINE.format(port_hex="1FBB", inode=99999)])
        self.assertEqual(pg._listen_inodes_from_text(text, 9000), set())

    def test_ignores_non_listen_states(self):
        line = LISTEN_LINE.format(port_hex="1FBB", inode=99999).replace(" 0A ", " 01 ")
        text = "\n".join([HEADER, line])
        self.assertEqual(pg._listen_inodes_from_text(text, 8123), set())

    def test_parses_ipv6_form(self):
        line = LISTEN_LINE.format(port_hex="1FBB", inode=4242).replace(
            "0100007F", "0" * 32
        )
        text = "\n".join([HEADER, line])
        self.assertEqual(pg._listen_inodes_from_text(text, 8123), {4242})


class RealPortTest(unittest.TestCase):
    def test_free_port_passes(self):
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()

        result = pg.check_port(port)
        self.assertTrue(result.free, pg.describe(result))
        self.assertEqual(result.reason, "free")

    def test_foreign_listener_is_reported_with_pid(self):
        sock = listening_socket()
        try:
            port = sock.getsockname()[1]
            result = pg.check_port(port)
            self.assertFalse(result.free)
            self.assertEqual(result.reason, "foreign-owner")
            self.assertEqual(result.listeners[0].pid, os.getpid())
        finally:
            sock.close()

    def test_allowed_pid_makes_it_ours(self):
        sock = listening_socket()
        try:
            port = sock.getsockname()[1]
            result = pg.check_port(port, allow_pids=(os.getpid(),))
            self.assertTrue(result.free, pg.describe(result))
            self.assertEqual(result.reason, "owned-by-this-run")
        finally:
            sock.close()

    def test_unrelated_allowed_pid_does_not_help(self):
        sock = listening_socket()
        try:
            port = sock.getsockname()[1]
            other = os.getpid() + 1
            result = pg.check_port(port, allow_pids=(other,))
            self.assertFalse(result.free)
        finally:
            sock.close()

    def test_invalid_port_raises(self):
        for port in (0, -1, 70000):
            with self.subTest(port=port):
                with self.assertRaises(ValueError):
                    pg.check_port(port)


class UnattributableOwnerTest(unittest.TestCase):
    def test_owner_that_cannot_be_read_counts_as_foreign(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "net").mkdir()
            (root / "net" / "tcp").write_text(
                "\n".join([HEADER, LISTEN_LINE.format(port_hex="1FBB", inode=123456)]) + "\n",
                encoding="utf-8",
            )
            # No numeric pid directories exist, so the owner cannot be resolved.
            result = pg.check_port(8123, proc_root=str(root))
            self.assertFalse(result.free)
            self.assertEqual(result.reason, "owner-unknown")
            self.assertIsNone(result.listeners[0].pid)


class DescribeTest(unittest.TestCase):
    def test_conflict_message_is_actionable(self):
        sock = listening_socket()
        try:
            result = pg.check_port(sock.getsockname()[1])
            message = pg.describe(result)
            self.assertIn("FATAL", message)
            self.assertIn("refusing to start", message)
            self.assertIn(str(os.getpid()), message)
            # No silent repair: the message must not offer to move or kill.
            self.assertNotIn("another port", message)
        finally:
            sock.close()

    def test_free_message(self):
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        self.assertIn("is free", pg.describe(pg.check_port(port)))


class CliTest(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run(
            [sys.executable, str(LIB / "port_guard.py"), *args],
            capture_output=True,
            text=True,
        )

    def test_conflict_exits_three(self):
        sock = listening_socket()
        try:
            result = self._run("--port", str(sock.getsockname()[1]))
        finally:
            sock.close()
        self.assertEqual(result.returncode, pg.EXIT_CONFLICT)
        self.assertIn("refusing to start", result.stderr)

    def test_allow_pid_exits_zero(self):
        sock = listening_socket()
        try:
            result = self._run(
                "--port", str(sock.getsockname()[1]), "--allow-pid", str(os.getpid())
            )
        finally:
            sock.close()
        self.assertEqual(result.returncode, pg.EXIT_OK, result.stderr)

    def test_json_output_is_machine_readable(self):
        sock = listening_socket()
        port = sock.getsockname()[1]
        try:
            result = self._run("--port", str(port), "--json")
        finally:
            sock.close()
        payload = json.loads(result.stdout)
        self.assertEqual(payload["port"], port)
        self.assertFalse(payload["free"])
        self.assertEqual(payload["reason"], "foreign-owner")
        self.assertEqual(payload["listeners"][0]["pid"], os.getpid())

    def test_invalid_port_exits_two(self):
        result = self._run("--port", "0")
        self.assertEqual(result.returncode, pg.EXIT_USAGE)


if __name__ == "__main__":
    unittest.main()
