"""Network-isolation argument construction and fail-closed probe.

The important properties under test:

* a missing or unknown ``network_isolation`` is an error, never a default;
* Singularity isolation requires *both* ``--net`` and ``--network=none``
  (``--network=none`` alone is a silent no-op);
* the probe source is safe to embed in a shell command line;
* the probe fails when a non-loopback interface is present.
"""

import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
LIB = HARNESS / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

import net_isolation as ni  # noqa: E402


class ParseTest(unittest.TestCase):
    def test_accepts_both_documented_modes(self):
        self.assertEqual(ni.parse_network_isolation("isolated"), ni.ISOLATED)
        self.assertEqual(ni.parse_network_isolation("shared"), ni.SHARED)
        self.assertEqual(ni.parse_network_isolation("  isolated  "), ni.ISOLATED)

    def test_missing_value_is_an_error_not_a_default(self):
        for value in (None, "", "   "):
            with self.subTest(value=value):
                with self.assertRaises(ni.IsolationError):
                    ni.parse_network_isolation(value)

    def test_unknown_value_is_rejected(self):
        for value in ("isolate", "ISOLATED", "none", "bridge"):
            with self.subTest(value=value):
                with self.assertRaises(ni.IsolationError):
                    ni.parse_network_isolation(value)


class ContainerArgsTest(unittest.TestCase):
    def test_singularity_isolated_needs_both_flags(self):
        self.assertEqual(
            ni.container_network_args("singularity", "isolated"),
            ["--net", "--network=none"],
        )

    def test_apptainer_matches_singularity(self):
        self.assertEqual(
            ni.container_network_args("apptainer", "isolated"),
            ["--net", "--network=none"],
        )

    def test_shared_adds_no_flags(self):
        self.assertEqual(ni.container_network_args("singularity", "shared"), [])
        self.assertEqual(ni.container_network_args("apptainer", "shared"), [])

    def test_docker_is_explicit_for_both_modes(self):
        self.assertEqual(ni.container_network_args("docker", "isolated"), ["--network", "none"])
        self.assertEqual(ni.container_network_args("docker", "shared"), ["--network", "host"])

    def test_unknown_runtime_is_rejected(self):
        with self.assertRaises(ni.IsolationError):
            ni.container_network_args("podman", "isolated")

    def test_invalid_isolation_is_rejected(self):
        with self.assertRaises(ni.IsolationError):
            ni.container_network_args("singularity", "on")


class ProbeTest(unittest.TestCase):
    def test_probe_source_has_no_single_quotes(self):
        # It is embedded in a shell command line; a quote would break escaping.
        self.assertNotIn("'", ni.probe_source())

    def test_probe_source_compiles(self):
        compile(ni.probe_source(), "<probe>", "exec")

    def test_probe_argv_is_python_dash_c(self):
        argv = ni.probe_argv()
        self.assertEqual(argv[:6], ["/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "/usr/bin/python3", "-I", "-S"])
        self.assertEqual(argv[6], "-c")
        self.assertIn(str(ni.PROBE_FAILED_EXIT), argv[7])

    def test_probe_ignores_user_interpreter_and_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "loaded"
            (root / "socket.py").write_text(f"open({str(marker)!r}, 'w').write('bad')\n")
            fake = root / "python3"
            fake.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 0\n")
            fake.chmod(0o755)
            env = dict(os.environ, PATH=tmp, PYTHONPATH=tmp, PYTHONUSERBASE=tmp)
            subprocess.run(ni.probe_argv(interpreter=sys.executable), cwd=root,
                           env=env, capture_output=True, timeout=10)
            self.assertFalse(marker.exists())

    def test_probe_rejects_agent_controlled_interpreter(self):
        for path in ("python3", "/run/cache/python_user/bin/python3", "/run/tmp/python"):
            with self.assertRaises(ni.IsolationError):
                ni.probe_argv(interpreter=path)

    def test_probe_shell_roundtrips_to_argv(self):
        self.assertEqual(shlex.split(ni.probe_shell()), ni.probe_argv())

    def test_probe_source_checks_egress_and_interfaces(self):
        source = ni.probe_source()
        self.assertIn("/proc/net/dev", source)
        self.assertIn("1.1.1.1", source)
        self.assertIn("create_connection", source)

    def test_allowed_interfaces_are_injected(self):
        source = ni.probe_source(allowed_interfaces=("lo",))
        self.assertIn('"lo"', source)
        self.assertNotIn("tunl0", source)


class InterfaceTest(unittest.TestCase):
    def test_loopback_only_namespace_is_clean(self):
        self.assertEqual(ni.unexpected_interfaces(["lo"]), [])
        self.assertEqual(ni.unexpected_interfaces(["lo", "tunl0"]), [])

    def test_host_namespace_is_not_clean(self):
        self.assertEqual(
            ni.unexpected_interfaces(["lo", "eth0", "ib0"]), ["eth0", "ib0"]
        )

    def test_allowlist_override_is_honoured(self):
        self.assertEqual(
            ni.unexpected_interfaces(["lo", "eth0"], allowed=("lo", "eth0")), []
        )


class PlanTest(unittest.TestCase):
    def test_isolated_plan_requires_probe(self):
        plan = ni.isolation_plan("singularity", "isolated")
        self.assertEqual(plan["network_args"], ["--net", "--network=none"])
        self.assertTrue(plan["self_check_required"])
        self.assertIn("create_connection", plan["self_check_command"])

    def test_shared_plan_has_no_probe(self):
        plan = ni.isolation_plan("singularity", "shared")
        self.assertEqual(plan["network_args"], [])
        self.assertFalse(plan["self_check_required"])
        self.assertIsNone(plan["self_check_command"])


class CliTest(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run(
            [sys.executable, str(LIB / "net_isolation.py"), *args],
            capture_output=True,
            text=True,
        )

    def test_args_prints_both_flags(self):
        result = self._run("args", "--runtime", "singularity", "--isolation", "isolated")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "--net --network=none")

    def test_args_prints_nothing_for_shared(self):
        result = self._run("args", "--runtime", "singularity", "--isolation", "shared")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")

    def test_invalid_isolation_exits_nonzero(self):
        result = self._run("args", "--runtime", "singularity", "--isolation", "bogus")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown network isolation", result.stderr)

    def test_plan_is_json(self):
        import json

        result = self._run("plan", "--runtime", "docker", "--isolation", "isolated")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["network_args"], ["--network", "none"])


class LiveProbeTest(unittest.TestCase):
    """Run the probe on this host and assert it fails when egress is possible."""

    def test_probe_refuses_when_host_network_is_visible(self):
        try:
            with open("/proc/net/dev", encoding="utf-8") as handle:
                present = [
                    line.partition(":")[0].strip()
                    for line in handle.readlines()[2:]
                    if line.partition(":")[1]
                ]
        except OSError:
            self.skipTest("no /proc/net/dev on this platform")

        unexpected = ni.unexpected_interfaces(present)
        result = subprocess.run(
            [sys.executable, "-c", ni.probe_source()],
            capture_output=True,
            text=True,
            env={**os.environ},
        )
        if unexpected:
            # A plain host (or a shared-namespace container) must be reported.
            self.assertEqual(result.returncode, ni.PROBE_FAILED_EXIT, result.stdout + result.stderr)
            self.assertIn("isolation not active", result.stderr)
        else:
            # Loopback-only namespace: either egress is blocked (pass) or the
            # probe reports a reachable network (fail).  Nothing else is valid.
            self.assertIn(result.returncode, (0, ni.PROBE_FAILED_EXIT))


if __name__ == "__main__":
    unittest.main()
