"""Test Tau concurrency, domain canonicalization, and strict TASK_IDS validation."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "task_profiles/_shared/references/eval_tooluse_four_gpu/run_tau_clean_tools_accounted_host.sh"
TAU_DATA = ROOT / "task_profiles/tooluse_bfcl_tau_v1/references/tau_data"


def _extract_validate_fn() -> str:
    source = SCRIPT.read_text(encoding="utf-8")
    start = source.index("validate_tau_concurrency() {")
    end = source.index("validate_tau_concurrency || exit $?", start)
    return source[start:end]


def _extract_task_plan_py() -> str:
    source = SCRIPT.read_text(encoding="utf-8")
    marker = 'python3 - "${TAU2_DATA_DIR}" "${TASK_SPLIT}" "${DOMAINS}" "${TAU_EVAL_SCOPE}" "${TASK_IDS}" "${TAU_PROXY_LIMIT}" >"${TASK_PLAN}" <<\'PY\'\n'
    start = source.index(marker) + len(marker)
    end = source.index("\nPY\n", start)
    return source[start:end]


class ConcurrencyTests(unittest.TestCase):
    def validate(
        self,
        concurrency: int,
        *,
        allocated: str = "1",
        scope: str = "full",
        domains: str = "airline retail",
        task_ids: str = "",
        proxy_limit: str = "",
        split: str = "test",
    ) -> subprocess.CompletedProcess[str]:
        body = (
            "set -euo pipefail\n"
            + _extract_validate_fn()
            + '\nvalidate_tau_concurrency\nprintf "DOMAINS=%s\\nCONC=%s\\n" "$DOMAINS" "$MAX_CONCURRENCY"\n'
        )
        env = {
            **os.environ,
            "BASH_ENV": "/dev/null",
            "TAU_EVAL_ALLOCATED_GPUS": allocated,
            "TAU_EVAL_SCOPE": scope,
            "DOMAINS": domains,
            "TASK_IDS": task_ids,
            "TAU_PROXY_LIMIT": proxy_limit,
            "TASK_SPLIT": split,
            "MAX_CONCURRENCY": str(concurrency),
            "REQUESTED_MAX_CONCURRENCY": str(concurrency),
        }
        return subprocess.run(["bash", "-c", body], env=env, capture_output=True, text=True)

    def test_single_concurrency_full_and_reversed_domains_canonicalize(self) -> None:
        r = self.validate(1)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("DOMAINS=airline retail", r.stdout)

        rev = self.validate(1, domains="retail airline")
        self.assertEqual(rev.returncode, 0, rev.stderr)
        self.assertIn("DOMAINS=airline retail", rev.stdout)

    def test_other_concurrency_rejected_in_full_mode_with_reason(self) -> None:
        for count in (2, 4, 8, 16):
            with self.subTest(count=count):
                r = self.validate(count, scope="full")
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("MAX_CONCURRENCY=1", r.stderr)

    def test_full_mode_rejects_subset_domains_task_ids_and_multiple_gpus(self) -> None:
        r_gpu = self.validate(1, allocated="2")
        self.assertNotEqual(r_gpu.returncode, 0)
        self.assertIn("TAU_EVAL_ALLOCATED_GPUS=1", r_gpu.stderr)

        r_dom = self.validate(1, domains="airline")
        self.assertNotEqual(r_dom.returncode, 0)
        self.assertIn("airline retail", r_dom.stderr)

        r_ids = self.validate(1, task_ids="2,6")
        self.assertNotEqual(r_ids.returncode, 0)
        self.assertIn("TASK_IDS", r_ids.stderr)

        r_lim = self.validate(1, proxy_limit="10")
        self.assertNotEqual(r_lim.returncode, 0)
        self.assertIn("TAU_PROXY_LIMIT", r_lim.stderr)

    def test_proxy_mode_accepts_valid_subset_and_rejects_out_of_range(self) -> None:
        r_ok = self.validate(4, scope="proxy", domains="airline", proxy_limit="10")
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
        self.assertIn("CONC=4", r_ok.stdout)

        r_hi = self.validate(17, scope="proxy", domains="airline")
        self.assertNotEqual(r_hi.returncode, 0)
        self.assertIn("[1, 16]", r_hi.stderr)

        r_bad_dom = self.validate(2, scope="proxy", domains="telecom")
        self.assertNotEqual(r_bad_dom.returncode, 0)
        self.assertIn("unsupported Tau domain", r_bad_dom.stderr)

    def test_task_plan_rejects_invalid_duplicate_and_conflicting_task_ids(self) -> None:
        code = _extract_task_plan_py()
        # Nonexistent ID must fail loudly instead of silently falling back to first tasks.
        bad_id = subprocess.run(
            ["python3", "-c", code, str(TAU_DATA), "test", "airline", "proxy", "999999", ""],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad_id.returncode, 0)
        self.assertIn("invalid TASK_IDS", bad_id.stderr)

        # Duplicate ID rejected.
        dup_id = subprocess.run(
            ["python3", "-c", code, str(TAU_DATA), "test", "airline", "proxy", "2,2", ""],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(dup_id.returncode, 0)
        self.assertIn("duplicate", dup_id.stderr)

        # Combining limit and task_ids rejected.
        conflict = subprocess.run(
            ["python3", "-c", code, str(TAU_DATA), "test", "airline", "proxy", "2,6", "2"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(conflict.returncode, 0)
        self.assertIn("forbids combining", conflict.stderr)

        # Valid explicit test IDs succeed and emit exact IDs.
        good = subprocess.run(
            ["python3", "-c", code, str(TAU_DATA), "test", "airline", "proxy", "2,6", ""],
            capture_output=True,
            text=True,
        )
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(good.stdout.strip(), "0\tairline\t2 6")


if __name__ == "__main__":
    unittest.main()
