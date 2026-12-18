"""Request-body parity against the pre-refactor baseline.

Layer A of the acceptance requires the new implementation to produce byte
identical requests for the same fixed inputs.  In this repository the request
generators are the per-profile evaluators, protocol and prompt-contract files
under `task_profiles/*/references/`; this test pins every one of them to the
baseline commit and fails when one changes.

A deliberate change is allowed, but only by updating `ALLOWED_CHANGES` with the
reason, which keeps the parity report honest instead of silently drifting.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
BASELINE = "6e0a20d"

# path -> why the bytes differ from the baseline (documented in PARITY_REPORT.md)
ALLOWED_CHANGES = {
    "task_profiles/joint_qwen3_4b_math_code_tooluse_v1/references/eval_tooluse/run_bfcl_web_login.sh": (
        "requires explicit deployment paths instead of a private project root"
    ),
    "task_profiles/math_model_native_5bench_v1/references/math_5bench_eval/eval.sh": (
        "replaces shared symlink with the 1.0.0 launcher bytes so the legacy protocol hash stays valid"
    ),
    "task_profiles/math_qwen3_4b_5bench_v2/references/math_5bench_eval/eval.sh": (
        "replaces shared symlink with the 1.0.0 launcher bytes so the legacy 12k protocol hash stays valid"
    ),
    # Approved 1.0.1 launch and trust-boundary changes; see release notes.
    "task_profiles/joint_qwen3_4b_math_code_tooluse_v1/references/eval_tooluse/eval_tau_clean_tools_host.sh": (
        "uses frozen scheduler configuration, host-only candidate snapshots and per-request server identity; legacy protocol remains unchanged"
    ),
    "task_profiles/joint_qwen3_4b_math_code_tooluse_v1/references/eval_tooluse/run_tau_clean_tools_accounted_host.sh": (
        "uses frozen scheduler configuration, host-only candidate snapshots and per-request server identity; legacy protocol remains unchanged"
    ),
    "task_profiles/joint_qwen3_4b_math_code_tooluse_v1/references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh": (
        "adds a served-model identity check after readiness; the request body "
        "and the shard runner are untouched"
    ),
    "task_profiles/joint_qwen3_4b_math_code_tooluse_v1/references/joint_eval/run_domain_gpu.sh": (
        "adds a port-ownership pre-flight and injects the per-run BFCL "
        "served-model alias; the alias changes only the request `model` field, "
        "which parity comparisons normalize"
    ),
    "task_profiles/math_qwen3_4b_5bench_v1/references/math_5bench_eval/eval.sh": (
        "replaces the hard-coded `math-candidate` with `${SERVED:-math-candidate}`; "
        "with SERVED unset every launch still gets the identical literal, which "
        "tests/test_math_served_alias.py proves by recording the real argv"
    ),
    "task_profiles/_shared/references/math_5bench_eval/eval.sh": (
        "reads the validated 32k context limit, rejects foreign served aliases and disables remote model code; legacy launchers retain original bytes in profile overlays"
    ),
    "task_profiles/_shared/references/math_5bench_eval/eval_math.py": (
        "gains the chatml render mode the Qwen profile used to hard-code, plus "
        "a chatml-by-default prompt mode; every request the two profiles build "
        "is byte-identical to before (tests/test_math_prompt_parity.py)"
    ),
    "task_profiles/_shared/references/math_5bench_eval/render_model_prompt.py": (
        "adds render_chatml, which reproduces the retired Qwen renderer byte "
        "for byte; smollm3 and granite are untouched"
    ),
    "task_profiles/math_model_native_5bench_v1/references/math_5bench_eval/protocol.json": (
        "re-signs the implementation hashes after the alias parameterisation "
        "and the move into _shared; only those hash strings differ, every "
        "other byte is the baseline"
    ),
}


# The Math evaluator moved from each profile into one shared bundle.  Keep
# comparing the moved files against the baseline copies they came from, so the
# move cannot quietly take them out of the parity check.
RENAMED = {
    "task_profiles/_shared/references/math_5bench_eval/eval.sh": (
        "task_profiles/math_model_native_5bench_v1/references/math_5bench_eval/eval.sh"
    ),
    "task_profiles/_shared/references/math_5bench_eval/eval_math.py": (
        "task_profiles/math_model_native_5bench_v1/references/math_5bench_eval/eval_math.py"
    ),
    "task_profiles/_shared/references/math_5bench_eval/preflight.sh": (
        "task_profiles/math_model_native_5bench_v1/references/math_5bench_eval/preflight.sh"
    ),
    "task_profiles/_shared/references/math_5bench_eval/render_model_prompt.py": (
        "task_profiles/math_model_native_5bench_v1/references/math_5bench_eval/render_model_prompt.py"
    ),
}


def baseline_available() -> bool:
    """Whether this checkout carries the commit the baseline lives in.

    A release is a single tree with no history, so there is nothing to compare
    against there; the check is skipped rather than reported as drift.
    """
    result = subprocess.run(
        ["git", "-C", str(HARNESS), "cat-file", "-e", f"{BASELINE}^{{commit}}"],
        capture_output=True,
    )
    return result.returncode == 0


def baseline_blob(relative: str) -> bytes | None:
    result = subprocess.run(
        ["git", "-C", str(HARNESS), "show", f"{BASELINE}:{relative}"],
        capture_output=True,
        text=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout


@unittest.skipUnless(
    baseline_available(), "no history to compare against (a release is one tree)"
)
class ParityBaselineTest(unittest.TestCase):
    def request_generators(self) -> list[Path]:
        roots = sorted((HARNESS / "task_profiles").glob("*/references/**/*"))
        return [
            path
            for path in roots
            if path.is_file()
            and (
                path.suffix in {".py", ".sh", ".json", ".jinja"}
                or path.name.endswith(".jinja")
            )
        ]

    def test_request_generating_files_still_match_the_baseline(self):
        mismatched = []
        checked = 0
        for path in self.request_generators():
            relative = path.relative_to(HARNESS).as_posix()
            expected = baseline_blob(RENAMED.get(relative, relative))
            if expected is None:
                # New file: it has no baseline counterpart to preserve.
                continue
            checked += 1
            # Symlinked profile files (the seeded joint tree links the v1 tree)
            # are compared by link target, which is what git stores for them.
            actual = (
                os.readlink(path).encode()
                if path.is_symlink()
                else path.read_bytes()
            )
            if hashlib.sha256(actual).digest() == hashlib.sha256(expected).digest():
                continue
            if relative in ALLOWED_CHANGES:
                continue
            mismatched.append(relative)

        self.assertGreater(checked, 50, "baseline comparison found no files")
        self.assertEqual(mismatched, [], "request generators drifted from the baseline")

    def test_allowed_changes_are_actually_changed(self):
        """Keep the allowlist from rotting into a blanket exemption."""

        for relative, reason in ALLOWED_CHANGES.items():
            self.assertTrue(reason.strip(), f"{relative} needs a written reason")
            expected = baseline_blob(RENAMED.get(relative, relative))
            self.assertIsNotNone(expected, f"{relative} is missing from the baseline")
            self.assertNotEqual(
                hashlib.sha256((HARNESS / relative).read_bytes()).digest(),
                hashlib.sha256(expected).digest(),
                f"{relative} is listed as changed but matches the baseline",
            )


if __name__ == "__main__":
    unittest.main()
