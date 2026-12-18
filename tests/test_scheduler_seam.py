"""The scheduler seam has to produce the same argv it replaced.

The three launch sites used to spell the Slurm flags out inline.  They now call
``scheduler_run``, and these tests pin the argv so a change to the seam cannot
quietly move a flag, a limit, or the order Slurm sees them in.

The seam dispatches to a file in ``lib/backends/adapters/``; ``slurm`` and
``local`` ship there.  A site that runs inside an allocation it already holds
adds its own adapter, so the hooks that only such an adapter implements are
exercised here through a fixture adapter rather than through a real site.
"""

from __future__ import annotations

import contextlib
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEAM = REPO / "lib/backends/scheduler.sh"
CTL = REPO / "bin/posttrainctl"
ADAPTERS = REPO / "lib/backends/adapters"
REUSE_ADAPTER = REPO / "tests/fixtures/adapters/reuse.sh"

# Anything that names a Slurm flag or reads Slurm's identity belongs in the seam.
SCHEDULER_TOKENS = (
    "srun --",
    "--gres=",
    "--jobid=",
    "--partition=",
    "SLURM_JOB_ID",
    "SLURM_STEP_ID",
)


def shell_sources():
    """Every shell file that runs, i.e. what a launch path could be written in."""
    paths = sorted((REPO / "bin").glob("*")) + sorted((REPO / "lib").rglob("*.sh"))
    return [
        path
        for path in paths
        if path.is_file()
        and "__pycache__" not in path.parts
        and (path.suffix == ".sh" or path.name == "posttrainctl")
    ]


# Exactly the flags the three inline sites used to pass to srun.
STEP_ARGV = [
    "--jobid=296262",
    "--job-name=step-name",
    "--exclusive",
    "--gres=gpu:h100:8",
    "-N1",
    "-n1",
    "--cpus-per-task=2",
    "--mem=4096M",
]


@contextlib.contextmanager
def reuse_adapters():
    """The shipped adapters plus the fixture one, outside this checkout.

    The seam reads one directory, so a test that needs an adapter the release
    does not carry has to build the whole directory.
    """
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        for path in ADAPTERS.glob("*.sh"):
            shutil.copy2(path, target / path.name)
        shutil.copy2(REUSE_ADAPTER, target / "reuse.sh")
        yield str(target)


def bash(script: str, **env: str) -> subprocess.CompletedProcess:
    body = f'source "{SEAM}"\n{script}\n'
    environment = {"PATH": "/usr/bin:/bin", "HOME": "/tmp"}
    environment.update(env)
    return subprocess.run(
        ["bash", "-c", body], capture_output=True, text=True, env=environment
    )


def run_with_fake_srun(script: str, backend: str, partition: str | None = None,
                       extra_env: dict[str, str] | None = None,
                       adapter_dir: str | None = None):
    """Run a seam call with a fake srun that echoes the argv it was handed."""
    with tempfile.TemporaryDirectory() as tmp:
        fake_bin = Path(tmp) / "bin"
        fake_bin.mkdir()
        fake = fake_bin / "srun"
        fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
        fake.chmod(0o755)
        environment = {
            "PATH": f"{fake_bin}:/usr/bin:/bin",
            "HOME": "/tmp",
            "SITE_BACKEND": backend,
        }
        if partition is not None:
            environment["SITE_PARTITION"] = partition
        if adapter_dir is not None:
            environment["SCHEDULER_ADAPTER_DIR"] = adapter_dir
        environment.update(extra_env or {})
        body = f'source "{SEAM}"\n{script}\n'
        return subprocess.run(
            ["bash", "-c", body], capture_output=True, text=True, env=environment
        )


class SchedulerSeamTest(unittest.TestCase):
    def test_a_reused_allocation_options_are_unchanged(self) -> None:
        with reuse_adapters() as adapters:
            result = bash(
                "scheduler_options 296262 step-name h100 8 2 4096",
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), STEP_ARGV)

    def test_slurm_submits_its_own_allocation(self) -> None:
        result = bash(
            "scheduler_options 296262 step-name h100 8 2 4096",
            SITE_BACKEND="slurm",
            SITE_PARTITION="gpu-a100",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        options = result.stdout.split()
        self.assertIn("--partition=gpu-a100", options)
        self.assertNotIn("--jobid=296262", options)
        self.assertIn("--gres=gpu:h100:8", options)

    def test_slurm_without_a_partition_is_an_error(self) -> None:
        result = bash("scheduler_options 1 step h100 1 1 1", SITE_BACKEND="slurm")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("partition", result.stderr)

    def test_local_runs_the_command_without_srun(self) -> None:
        result = bash(
            "scheduler_run 1 step h100 1 1 1 -- echo ran-locally", SITE_BACKEND="local"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ran-locally")

    def test_unknown_backend_is_refused(self) -> None:
        result = bash("scheduler_options 1 step h100 1 1 1", SITE_BACKEND="slurmish")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown resource backend", result.stderr)

    def test_only_the_seam_spells_scheduler_syntax(self) -> None:
        """Nothing outside the seam may know a Slurm flag.

        This inspects source on purpose: the invariant is about where a fact is
        allowed to live.  A launch path that spells `srun --gres=...` itself
        looks fine on the backend it was written for and breaks on the next one,
        which is exactly the failure a call-site count could not catch either.
        """
        offenders = []
        for path in shell_sources():
            if path == SEAM or path.parent.name == "adapters":
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            offenders.extend(
                f"{path.relative_to(REPO)}: {token}"
                for token in SCHEDULER_TOKENS
                if token in text
            )
        self.assertEqual(offenders, [])
        self.assertIn("srun", SEAM.read_text(encoding="utf-8"))

    def test_physical_launcher_argv_is_unchanged(self) -> None:
        # Flag order is defined once, by the seam: target, step name, resources.
        # Slurm reads them as a set, so this pins the set and the order together
        # rather than letting either drift.
        with reuse_adapters() as adapters:
            result = run_with_fake_srun(
                'scheduler_node_script 296262 h100 8 step-name 2 4096 -- bash /tmp/launcher.sh',
                "reuse",
                adapter_dir=adapters,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.split(),
            [
                "--overlap",
                "--jobid=296262",
                "--job-name=step-name",
                "--gres=gpu:h100:8",
                "-N1",
                "-n1",
                "--cpus-per-task=2",
                "--mem=4096M",
                "bash",
                "/tmp/launcher.sh",
            ],
        )

    def test_physical_launcher_on_a_self_allocating_site(self) -> None:
        result = run_with_fake_srun(
            'scheduler_node_script 296262 h100 8 step-name 2 4096 -- bash /tmp/launcher.sh',
            "slurm",
            partition="gpu-a100",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        options = result.stdout.split()
        self.assertNotIn("--overlap", options)
        self.assertNotIn("--jobid=296262", options)
        self.assertIn("--partition=gpu-a100", options)

    def test_probe_argv_is_unchanged(self) -> None:
        with reuse_adapters() as adapters:
            result = run_with_fake_srun(
                'scheduler_probe 75s 296262 h100 8 256 -- nvidia-smi --query-gpu=index',
                "reuse",
                adapter_dir=adapters,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.split(),
            [
                "--overlap",
                "--jobid=296262",
                "--gres=gpu:h100:8",
                "-N1",
                "-n1",
                "--cpus-per-task=1",
                "--mem=256M",
                "nvidia-smi",
                "--query-gpu=index",
            ],
        )

    def test_probe_runs_here_on_a_bare_metal_box(self) -> None:
        result = bash(
            "scheduler_probe 75s 1 h100 8 256 -- echo probed-locally", SITE_BACKEND="local"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "probed-locally")

    def test_no_inline_srun_is_left(self) -> None:
        text = CTL.read_text(encoding="utf-8")
        self.assertNotIn("srun --overlap", text)
        self.assertNotIn("srun --jobid", text)

    def test_identity_is_required_exactly_where_it_can_be_proved(self) -> None:
        with reuse_adapters() as adapters:
            reused = bash(
                "scheduler_requires_slurm_identity",
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
            )
        self.assertEqual(reused.returncode, 0, reused.stderr)
        for backend, expected in (("slurm", 0), ("local", 1)):
            with self.subTest(backend=backend):
                result = bash("scheduler_requires_slurm_identity", SITE_BACKEND=backend)
                self.assertEqual(result.returncode, expected)

    def test_a_best_effort_job_id_is_empty_instead_of_failing(self) -> None:
        with reuse_adapters() as adapters:
            empty = bash(
                "scheduler_find_allocation_job_id; echo rc=$?",
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
            )
            found = bash(
                "scheduler_find_allocation_job_id",
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
                REUSE_JOB_ID="4242",
            )
        self.assertEqual(empty.stdout.strip(), "rc=0")
        self.assertEqual(found.stdout.strip(), "4242")
        self.assertEqual(
            bash("scheduler_find_allocation_job_id", SITE_BACKEND="slurm").stdout, ""
        )

    def test_an_allocation_job_id_exists_only_where_an_allocation_does(self) -> None:
        with reuse_adapters() as adapters:
            result = run_with_fake_srun(
                "scheduler_allocation_job_id",
                "reuse",
                adapter_dir=adapters,
                extra_env={"REUSE_JOB_ID": "4242"},
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "4242")
        for backend in ("slurm", "local"):
            with self.subTest(backend=backend):
                result = bash("scheduler_allocation_job_id", SITE_BACKEND=backend)
                self.assertEqual(result.stdout, "")

    def test_identity_comes_from_the_seam_not_from_the_command(self) -> None:
        """A command must not decide on its own whether Slurm can vouch for it."""
        text = CTL.read_text(encoding="utf-8")
        for token in ("SLURM_JOB_ID", "SLURM_STEP_ID"):
            self.assertNotIn(token, text)
        self.assertIn("$(scheduler_allocation_job_id)", text)
        launcher = (REPO / "lib/gpu_step_launch.sh").read_text(encoding="utf-8")
        self.assertEqual(launcher.count("identity_args=(--require-slurm-identity)"), 1)

    def test_quota_daemon_is_only_required_where_it_can_reconcile(self) -> None:
        with reuse_adapters() as adapters:
            reused = bash(
                "scheduler_needs_quota_daemon",
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
            )
        self.assertEqual(reused.returncode, 0, reused.stderr)
        for backend, expected in (("slurm", 0), ("local", 1)):
            with self.subTest(backend=backend):
                result = bash("scheduler_needs_quota_daemon", SITE_BACKEND=backend)
                self.assertEqual(result.returncode, expected)

    def test_capacity_is_bounded_only_where_an_allocation_is_fixed(self) -> None:
        """A site holding a fixed allocation has a ceiling; a slurm site does not."""
        with reuse_adapters() as adapters:
            over = bash(
                "scheduler_check_gpus 9",
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
                REUSE_GPUS="8",
            )
            fits = bash(
                "scheduler_check_gpus 8",
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
                REUSE_GPUS="8",
            )
        self.assertNotEqual(over.returncode, 0)
        self.assertIn("8", over.stderr)
        self.assertEqual(fits.returncode, 0, fits.stderr)
        for backend in ("slurm", "local"):
            with self.subTest(backend=backend):
                result = bash("scheduler_check_gpus 9", SITE_BACKEND=backend)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_the_run_summary_comes_from_the_adapter(self) -> None:
        with reuse_adapters() as adapters:
            reused = bash(
                "scheduler_run_summary",
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
                REUSE_NODE="node-a",
            )
        self.assertEqual(reused.stdout.strip(), "reuse_node: node-a")
        self.assertEqual(bash("scheduler_run_summary", SITE_BACKEND="slurm").stdout, "")

    def test_a_run_record_round_trips_through_the_adapter(self) -> None:
        with reuse_adapters() as adapters, tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            (run_dir / "provenance").mkdir(parents=True)
            record = run_dir / "provenance/run_config.json"
            record.write_text("{}\n", encoding="utf-8")
            written = bash(
                f'printf "{{}}" > "{record}"\n'
                f'scheduler_extend_run_config "{record}"\n'
                f'cat "{record}"',
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
                REUSE_JOB_ID="777",
            )
            self.assertEqual(written.returncode, 0, written.stderr)
            self.assertIn('"reused_job_id": "777"', written.stdout)
            # A new shell starts with no REUSE_JOB_ID and gets it from the record.
            restored = bash(
                f'scheduler_apply_run_config "{run_dir}"\nprintf "%s" "${{REUSE_JOB_ID:-unset}}"',
                SITE_BACKEND="reuse",
                SCHEDULER_ADAPTER_DIR=adapters,
            )
        self.assertEqual(restored.returncode, 0, restored.stderr)
        self.assertEqual(restored.stdout, "777")

    def test_a_required_daemon_is_only_demanded_where_one_can_run(self) -> None:
        """`required` refuses the work, so it may only follow the backend check.

        The reconciler compares the lease ledger against the scheduler; a
        bare-metal box has no scheduler view to compare against, and demanding
        one there refuses an operation that was never accounted.
        """
        text = CTL.read_text(encoding="utf-8")
        required = text.count("ensure_gpu_quota_reconciler required")
        gated = len(
            re.findall(
                r"if scheduler_needs_quota_daemon; then\n\s+ensure_gpu_quota_reconciler required",
                text,
            )
        )
        self.assertGreaterEqual(required, 2)
        self.assertEqual(required, gated)


if __name__ == "__main__":
    unittest.main()
