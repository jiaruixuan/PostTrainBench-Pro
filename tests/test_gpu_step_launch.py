"""The argv one GPU step launches with.

`gpu-debug` and `train-run` used to spell the same four-way branch out at each
call site: accounted or not, isolated or not, each with its own copy of the
wrapper stack.  The stack is now built once, and these tests pin what it builds
for each combination -- including that the command stays a single argument, since
it is a multi-line script handed to `bash -lc` and re-splitting it would have
been silent.
"""

from __future__ import annotations

import fcntl
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / "lib/gpu_step_launch.sh"
ADAPTERS = REPO / "lib/backends/adapters"
REUSE_ADAPTER = REPO / "tests/fixtures/adapters/reuse.sh"


# A multi-line, quote-bearing script: the shape that used to break argv builders.
COMMAND = "cd /run/workspace\nexport HF_HUB_OFFLINE=1\nbash run_eval.sh --name 'a b'"

PREAMBLE = """
set -u
source "{LIB}"
ENVIRONMENT_DIR=/harness
IMAGE_PATH=/images/base.sif
PHYSICAL_CUDA_VISIBLE_DEVICES=3
GPU_STEP_NAME=pt_run_1
GPU_TYPE=h100
die() { printf '%s\\n' "$*" >&2; exit 1; }
container_prefix() {
  printf 'CTR%s' "$2"
  printf ' DEV=%s' "${CONTAINER_GPU_DEVICES:-none}"
  printf ' NET=%s' "$3"
  shift 3
  [ "${1:-}" = "--" ] && shift
  printf ' %s' "$@"
  printf '\\0'
}
scheduler_run() { printf 'SRUN '; printf '%s|' "$@"; printf '\\0'; }
write_physical_gpu_script() { printf 'PLAIN %s ' "$1"; printf '%s|' "${@:2}"; printf '\\0'; }
write_isolated_physical_gpu_script() { printf 'ISOLATED %s ' "$1"; printf '%s|' "${@:2}"; printf '\\0'; }
launch_physical_gpu_script() {
  GPU_SRUN_PID=4242
  GPU_REMOTE_SESSION_FILE="$3"
  printf 'LAUNCH '; printf '%s|' "$@"; printf '\\0'
}
container_args_bare=(singularity exec --bind /a:/b)
container_args_gpu=(singularity exec --nv --bind /a:/b)
COMMAND={COMMAND}
"""


def bash_quote(value: str) -> str:
    return "$'" + value.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n") + "'"


def script_for(body: str) -> str:
    return (
        PREAMBLE.replace("{LIB}", str(LIB)).replace("{COMMAND}", bash_quote(COMMAND))
        + body
        + '\nprintf "\\0argv\\0%s\\0" "${out[@]}"\n'
    )


def run(body: str) -> tuple[int, list[str], str]:
    result = subprocess.run(
        ["bash", "-c", script_for(body)], capture_output=True, text=True, timeout=30,
        env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
    )
    tokens = [token for token in result.stdout.split("\x00") if token and token != "argv"]
    return result.returncode, tokens, result.stderr


class ContainerArgsTest(unittest.TestCase):
    def test_the_two_variants_differ_only_in_the_gpu_attachment(self) -> None:
        result = subprocess.run(
            ["bash", "-c", script_for(
                'gpu_container_args bare 0 "net none" -- --bind /a:/b\n'
                'gpu_container_args gpu 1 "net none" -- --bind /a:/b\n'
                'printf "bare\\0%s\\0" "${bare[@]}"\n'
                'printf "gpu\\0%s\\0" "${gpu[@]}"\n'
            )],
            capture_output=True, text=True, timeout=30,
            env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        tokens = [token for token in result.stdout.split("\x00") if token and token != "argv"]
        bare = tokens[tokens.index("bare") + 1 : tokens.index("gpu")]
        gpu = tokens[tokens.index("gpu") + 1 :]
        self.assertEqual(len(bare), 1, bare)
        self.assertEqual(len(gpu), 1, gpu)
        self.assertIn("CTR0", bare[0])
        self.assertIn("CTR1", gpu[0])
        self.assertIn("DEV=3", bare[0])
        self.assertIn("NET=net none", bare[0])
        self.assertIn("--bind /a:/b", bare[0])


class GpuStepArgvTest(unittest.TestCase):
    def argv_for(self, accounted: str, isolated: str, identity: str = "0") -> list[str]:
        code, tokens, stderr = run(
            f'gpu_step_argv out {accounted} {isolated} {identity} '
            'gpu-debug 1 /run/tmp/quota.env /runs/fixture "$COMMAND" '
            "container_args_bare container_args_gpu"
        )
        self.assertEqual(code, 0, stderr)
        return tokens

    def test_a_plain_step_is_the_container_and_the_command(self) -> None:
        argv = self.argv_for("0", "0")
        self.assertEqual(argv[:4], ["singularity", "exec", "--nv", "--bind"])
        self.assertEqual(argv[-3:], ["bash", "-lc", COMMAND])

    def test_the_command_stays_one_argument(self) -> None:
        argv = self.argv_for("0", "0")
        self.assertEqual(argv.count(COMMAND), 1)
        self.assertIn("\n", argv[argv.index(COMMAND)])

    def test_an_accounted_step_is_wrapped_in_the_lease(self) -> None:
        argv = self.argv_for("1", "0")
        self.assertEqual(argv[0], "bash")
        self.assertEqual(argv[1], "/harness/lib/run_allocated_step.sh")
        self.assertEqual(argv[argv.index("--op") + 1], "gpu-debug")
        self.assertIn("/run/tmp/quota.env", argv)
        self.assertIn("/runs/fixture", argv)
        self.assertEqual(argv.count("--"), 1)
        inner = argv[argv.index("--") + 1 :]
        self.assertEqual(inner[0], "singularity")
        self.assertEqual(inner[-3:], ["bash", "-lc", COMMAND])

    def test_identity_is_requested_only_when_asked_for(self) -> None:
        with_identity = self.argv_for("1", "0", "1")
        without = self.argv_for("1", "0", "0")
        self.assertEqual(with_identity.count("--require-slurm-identity"), 1)
        self.assertEqual(without.count("--require-slurm-identity"), 0)

    def test_an_isolated_step_uses_the_bare_container_args(self) -> None:
        argv = self.argv_for("0", "1")
        self.assertEqual(
            argv[:5],
            ["bash", "/harness/lib/run_isolated_gpu_container.sh", "--device", "3", "--"],
        )
        # no --nv: the wrapper attaches the one device, the runtime must not
        self.assertEqual(argv[5:8], ["singularity", "exec", "--bind"])
        self.assertEqual(argv[-3:], ["bash", "-lc", COMMAND])

    def test_an_isolated_accounted_step_nests_lease_outside_isolation(self) -> None:
        argv = self.argv_for("1", "1")
        self.assertEqual(argv[1], "/harness/lib/run_allocated_step.sh")
        inner = argv[argv.index("--") + 1 :]
        self.assertEqual(inner[:2], ["bash", "/harness/lib/run_isolated_gpu_container.sh"])
        self.assertEqual(inner[-3:], ["bash", "-lc", COMMAND])


class LaunchGpuStepTest(unittest.TestCase):
    def launch(self, node: str, isolated: str, accounted: str = "1") -> list[str]:
        code, tokens, stderr = run(
            f"PHYSICAL_GPU_NODE={node}\n"
            f'gpu_step_argv out {accounted} {isolated} 0 gpu-debug 1 /m /r "$COMMAND" '
            "container_args_bare container_args_gpu\n"
            f"launch_gpu_step out {isolated} /r/tmp/s.sh /r/tmp/s.session /r/tmp/l.sh job 1 2 4096\n"
            'wait "$GPU_SRUN_PID" 2>/dev/null || true\n'
            'printf "pid=%s\\0" "${GPU_SRUN_PID:-none}"'
        )
        self.assertEqual(code, 0, stderr)
        return tokens

    def test_without_a_physical_card_the_seam_runs_the_argv(self) -> None:
        tokens = self.launch("", "0")
        self.assertTrue(tokens[0].startswith("SRUN job|pt_run_1|h100|1|2|4096|--|bash|"), tokens[0])
        self.assertIn("/harness/lib/run_allocated_step.sh", tokens[0])
        self.assertIn("bash|-lc|", tokens[0])
        pids = [token for token in tokens if token.startswith("pid=")]
        self.assertEqual(len(pids), 1, tokens)
        self.assertNotEqual(pids[0], "pid=none")

    def test_an_isolated_step_on_a_card_takes_the_node_lock_script(self) -> None:
        tokens = self.launch("hn1", "1")
        self.assertTrue(tokens[0].startswith("ISOLATED /r/tmp/s.sh "), tokens[0])
        self.assertIn("/harness/lib/run_isolated_gpu_container.sh", tokens[0])
        self.assertTrue(
            tokens[1].startswith("LAUNCH hn1|/r/tmp/s.sh|/r/tmp/s.session|/r/tmp/l.sh|"), tokens[1]
        )
        self.assertIn("pid=4242", tokens)

    def test_a_step_that_is_not_isolated_takes_the_plain_node_script(self) -> None:
        tokens = self.launch("hn1", "0")
        self.assertTrue(tokens[0].startswith("PLAIN /r/tmp/s.sh "), tokens[0])
        self.assertIn("/harness/lib/run_allocated_step.sh", tokens[0])
        self.assertNotIn("/harness/lib/run_isolated_gpu_container.sh", tokens[0])
        self.assertIn("pid=4242", tokens)


if __name__ == "__main__":
    unittest.main()


NODE_PREAMBLE = """
set -u
source "{LIB}"
ENVIRONMENT_DIR=/harness
PHYSICAL_GPU_DEVICE_ROOT=/dev
PHYSICAL_GPU_NODE_LOCK_DIR={LOCK}
die() { printf '%s\\n' "$*" >&2; exit 1; }
source "{LOCKLIB}"
scheduler_allocation_gpus() { printf '%s' "${AP_GPUS}"; }
source "{LIB}"
"""


def run_node(body: str, lock_dir: Path) -> subprocess.CompletedProcess:
    script = (
        NODE_PREAMBLE.replace("{LOCK}", str(lock_dir))
        .replace("{LOCKLIB}", str(REPO / "lib/physical_gpu_lock.sh"))
        .replace("{LIB}", str(LIB))
        + body
    )
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=60,
        env={"PATH": "/usr/bin:/bin:/usr/sbin", "HOME": "/tmp", "AP_GPUS": "1"},
    )


class NodeScriptTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.locks = self.root / "locks"
        self.locks.mkdir()

    def test_the_plain_script_hands_the_runtime_its_card(self) -> None:
        result = run_node(
            f'write_physical_gpu_script {self.root}/node.sh 3 '
            '''bash -c 'printf "%s %s" "$CUDA_VISIBLE_DEVICES" "$NVIDIA_VISIBLE_DEVICES"'\n'''
            f'bash {self.root}/node.sh',
            self.locks,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "3 3")

    def test_the_isolated_script_takes_the_lock_on_the_physical_card(self) -> None:
        result = run_node(
            f'write_isolated_physical_gpu_script {self.root}/node.sh 3 '
            '''bash -c 'printf "%s" "$CUDA_VISIBLE_DEVICES"'\n'''
            f'bash {self.root}/node.sh',
            self.locks,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        # the container sees one device, numbered zero ...
        self.assertEqual(result.stdout, "0")
        # ... and the lock is on the card index directly
        self.assertEqual(
            sorted(path.name for path in self.locks.iterdir()),
            ["physical-gpu-3.flock"],
        )

    def test_the_isolated_script_waits_for_a_lock_held_elsewhere(self) -> None:
        result = run_node(
            f'write_isolated_physical_gpu_script {self.root}/node.sh 3 bash -c true\n'
            f'printf "%s" {self.root}/node.sh',
            self.locks,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        generated = Path(result.stdout)
        lock = self.locks / "physical-gpu-3.flock"
        with lock.open("a") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX)
            proc = subprocess.Popen(
                ["bash", str(generated)], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True,
                env={"PATH": "/usr/bin:/bin:/usr/sbin", "HOME": "/tmp"},
            )
            try:
                with self.assertRaises(subprocess.TimeoutExpired):
                    proc.communicate(timeout=0.5)
            finally:
                fcntl.flock(owner, fcntl.LOCK_UN)
            _, stderr = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 0, stderr)
            self.assertIn("waiting (no fallback)", stderr)

    def test_the_launcher_records_the_session_then_runs_the_step(self) -> None:
        marker = self.root / "ran"
        physical = self.root / "physical.sh"
        physical.write_text(f'#!/usr/bin/env bash\ntouch "{marker}"\n', encoding="utf-8")
        result = run_node(
            f'write_physical_gpu_launcher {self.root}/launch.sh {self.root}/session {physical}\n'
            f'bash {self.root}/launch.sh\n'
            f'printf "%s" "$(cat {self.root}/session)"',
            self.locks,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(marker.exists())
        self.assertRegex(result.stdout.strip(), r"^[0-9]+$")


class AllocationGpusTest(unittest.TestCase):
    def adapters(self) -> str:
        """The shipped adapters plus the fixture one, outside this checkout."""
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, True)
        for path in ADAPTERS.glob("*.sh"):
            shutil.copy2(path, Path(directory) / path.name)
        shutil.copy2(REUSE_ADAPTER, Path(directory) / "reuse.sh")
        return directory

    def gpus(self, backend: str, step_gpus: str = "1",
             **extra: str) -> subprocess.CompletedProcess:
        environment = {
            "PATH": "/usr/bin:/bin", "HOME": "/tmp", "SITE_BACKEND": backend,
        }
        environment.update(extra)
        return subprocess.run(
            [
                "bash", "-c",
                f'source "{REPO / "lib/backends/scheduler.sh"}"\n'
                f'scheduler_allocation_gpus "{step_gpus}"',
            ],
            capture_output=True, text=True, timeout=30,
            env=environment,
        )

    def test_a_reused_allocation_asks_for_the_whole_allocation(self) -> None:
        self.assertEqual(
            self.gpus(
                "reuse", SCHEDULER_ADAPTER_DIR=self.adapters(), REUSE_GPUS="8"
            ).stdout,
            "8",
        )

    def test_a_self_allocating_step_asks_for_its_own_count(self) -> None:
        self.assertEqual(self.gpus("slurm").stdout, "1")
        self.assertEqual(self.gpus("slurm", "2").stdout, "2")
        self.assertEqual(self.gpus("local", "3").stdout, "3")
