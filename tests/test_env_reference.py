"""The environment-variable reference and config.sh have to agree.

The doc is only useful if it lists what the harness actually reads, and a
documented name that nothing reads is worse than no document: it looks like a
supported knob.  These tests derive the list from `config.sh` rather than
keeping a second copy of it.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config.sh"
DOC = REPO / "docs/environment-variables.md"


def declared() -> tuple[set[str], set[str], dict[str, str]]:
    """(pair names, combined names, {short: plumbing}) straight from config.sh."""
    text = CONFIG.read_text(encoding="utf-8")
    pairs = dict(re.findall(r'^\s*"(PT_[A-Z0-9_]+)\s+([A-Z0-9_]+)"\s*$', text, re.M))
    combined_line = next(
        line for line in text.splitlines() if line.startswith("_PT_COMBINED=(")
    )
    combined = set(re.findall(r"(?<![A-Za-z0-9_])PT_[A-Z0-9_]+", combined_line))
    return set(pairs), combined, pairs


def documented() -> set[str]:
    return set(re.findall(r"\bPT_[A-Z0-9_]+\b", DOC.read_text(encoding="utf-8")))


def run_config(script: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", f'source "{CONFIG}"\n{script}\n'],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PT_CONFIG": "/dev/null", **env},
    )


def resolved(*names: str, **env: str) -> dict[str, str]:
    """Source config.sh and read back the named variables."""
    script = 'for NAME in "$@"; do printf "%s=%s\\n" "$NAME" "${!NAME-<unset>}"; done'
    result = run_config(script, **env)
    body = subprocess.run(
        ["bash", "-c", f'source "{CONFIG}"\n{script}', "config", *names],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "PT_CONFIG": "/dev/null", **env},
    )
    assert body.returncode == 0, body.stderr
    parsed = {}
    for line in body.stdout.splitlines():
        key, _, value = line.partition("=")
        parsed[key] = value
    return parsed


class ReferenceTest(unittest.TestCase):
    def test_every_declared_variable_is_documented(self) -> None:
        pairs, combined, _ = declared()
        missing = sorted((pairs | combined) - documented())
        self.assertEqual(missing, [], f"undocumented: {missing}")

    def test_every_documented_variable_is_declared(self) -> None:
        pairs, combined, _ = declared()
        extra = sorted(documented() - (pairs | combined))
        self.assertEqual(extra, [], f"documented but not read: {extra}")

    def test_the_legacy_table_names_every_plumbing_variable(self) -> None:
        _, _, pairs = declared()
        doc = DOC.read_text(encoding="utf-8")
        missing = sorted(legacy for legacy in pairs.values() if f"`{legacy}`" not in doc)
        self.assertEqual(missing, [], f"legacy names missing from the doc: {missing}")

    def test_the_combined_syntax_is_spelled_out(self) -> None:
        doc = DOC.read_text(encoding="utf-8")
        for name in ("PT_GPU", "PT_HF_ADDR", "PT_HF_UPSTREAM", "PT_QUOTA"):
            self.assertRegex(doc, rf"\| `{name}` \|", name)


class TranslationTest(unittest.TestCase):
    def test_a_short_name_replaces_the_plumbing_name(self) -> None:
        self.assertEqual(
            resolved("PT_RUNS", PT_RUNS="/tmp/pt-runs")["PT_RUNS"], "/tmp/pt-runs"
        )

    def test_the_plumbing_name_follows_the_short_one(self) -> None:
        values = resolved("PT_RUNS", RUN_ROOT="", PT_RUNS="/tmp/pt-runs")
        self.assertEqual(values["PT_RUNS"], "/tmp/pt-runs")
        result = run_config('printf "%s" "$RUN_ROOT"', PT_RUNS="/tmp/pt-runs")
        self.assertEqual(result.stdout, "/tmp/pt-runs")

    def test_a_legacy_name_still_works(self) -> None:
        result = run_config('printf "%s" "$RUN_ROOT"', RUN_ROOT="/tmp/legacy-runs")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "/tmp/legacy-runs")

    def test_the_short_name_wins_when_both_are_set(self) -> None:
        result = run_config(
            'printf "%s" "$RUN_ROOT"',
            RUN_ROOT="/tmp/legacy-runs",
            PT_RUNS="/tmp/new-runs",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "/tmp/new-runs")

    def test_the_combined_gpu_becomes_node_and_device(self) -> None:
        result = run_config(
            'printf "%s|%s" "$PHYSICAL_GPU_NODE" "$PHYSICAL_CUDA_VISIBLE_DEVICES"',
            PT_GPU="hn1:3",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "hn1|3")

    def test_the_hf_group_becomes_one_address_and_one_upstream_list(self) -> None:
        result = run_config(
            'printf "%s|%s|%s|%s" "$HF_CACHE_PROXY_ENABLE" '
            '"$HF_CACHE_PROXY_HOST:$HF_CACHE_PROXY_PORT" '
            '"$HF_CACHE_PROXY_UPSTREAM" "$HF_CACHE_PROXY_FALLBACK_UPSTREAMS"',
            PT_HF="off",
            PT_HF_ADDR="10.0.0.5:8811",
            PT_HF_UPSTREAM="mirror.local,hf.example",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout,
            "0|10.0.0.5:8811|https://mirror.local|https://hf.example",
        )

    def test_the_quota_switch_reads_naturally(self) -> None:
        resolved_on = resolved("PT_QUOTA", PT_QUOTA="on")
        self.assertEqual(resolved_on["PT_QUOTA"], "on")
        result = run_config('printf "%s" "$GPU_QUOTA_RECONCILER_ENABLE"', PT_QUOTA="off")
        self.assertEqual(result.stdout, "0")

    def test_a_local_file_that_assigns_the_long_name_wins(self) -> None:
        """An outright assignment in config.local.sh beats the caller's value."""
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "local.sh"
            local.write_text('NETWORK_PROXY_URL="http://local:1"\n', encoding="utf-8")
            result = run_config(
                'printf "%s" "$NETWORK_PROXY_URL"',
                PT_CONFIG=str(local),
                NETWORK_PROXY_URL="http://caller:2",
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "http://local:1")

    def test_a_local_file_that_defers_keeps_the_caller_value(self) -> None:
        """The documented `PT_X="${PT_X:-default}"` form leaves the caller alone."""
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "local.sh"
            local.write_text('PT_PROXY="${PT_PROXY:-http://local:1}"\n', encoding="utf-8")
            result = run_config(
                'printf "%s" "$NETWORK_PROXY_URL"',
                PT_CONFIG=str(local),
                NETWORK_PROXY_URL="http://caller:2",
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "http://caller:2")

    def test_a_malformed_value_is_refused(self) -> None:
        for name, value in (
            ("PT_GPU", "hn1"),
            ("PT_QUOTA", "maybe"),
            ("PT_HF", "perhaps"),
            ("PT_HF_ADDR", "127.0.0.1"),
        ):
            with self.subTest(name=name):
                result = run_config("true", **{name: value})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(name, result.stderr)


if __name__ == "__main__":
    unittest.main()
