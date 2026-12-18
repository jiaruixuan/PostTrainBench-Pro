import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]
CTL = HARNESS / "bin" / "posttrainctl"


class PosttrainctlIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fake_bin = self.root / "bin"
        self.fake_bin.mkdir()
        self.srun_args = self.root / "srun-args.json"
        self.singularity_args = self.root / "singularity-args.json"
        self.tmux_args = self.root / "tmux-args.json"
        self.systemd_run_args = self.root / "systemd-run-args.json"
        self.systemctl_state = self.root / "systemctl-state"
        self.tmux_state = self.root / "tmux-state.json"
        self.scancel_args = self.root / "scancel-args.jsonl"
        self.srun_state = self.root / "srun-state"

        self.image = self.root / "posttrain.sif"
        self.image.write_bytes(b"fake image")
        self.model_root = self.root / "models"
        (self.model_root / "base-model").mkdir(parents=True)
        (self.model_root / "other-model").mkdir(parents=True)

        self.verl_env = self.make_env("verl", "verl")
        self.base_env = self.make_env("base", "LLaMA-Factory")
        self.cuda_toolkit = self.root / "cuda"
        (self.cuda_toolkit / "bin").mkdir(parents=True)
        (self.cuda_toolkit / "bin" / "nvcc").write_text("", encoding="utf-8")
        (self.cuda_toolkit / "bin" / "nvcc").chmod(0o755)
        self.claude_binary = self.root / "agent-runtimes" / "claude"
        self.claude_binary.parent.mkdir(parents=True)
        self.claude_binary.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        self.claude_binary.chmod(0o755)
        self.claude_opus_auth = self.root / "credentials" / "claude-opus.token"
        self.claude_glm_auth = self.root / "credentials" / "claude-glm.token"
        self.claude_opus_auth.parent.mkdir(parents=True)
        self.claude_opus_auth.write_text("OPUS_SECRET_SENTINEL\n", encoding="utf-8")
        self.claude_glm_auth.write_text("GLM_SECRET_SENTINEL\n", encoding="utf-8")
        self.claude_opus_auth.chmod(0o600)
        self.claude_glm_auth.chmod(0o600)
        self.dsh_node = self.root / "agent-runtimes" / "node"
        self.dsh_node.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        self.dsh_node.chmod(0o755)
        self.dsh_runtime = self.root / "agent-runtimes" / "dsh"
        (self.dsh_runtime / "node_modules" / ".bin").mkdir(parents=True)
        (self.dsh_runtime / "node_modules" / ".bin" / "dsh").write_text(
            "#!/usr/bin/env node\n", encoding="utf-8"
        )
        (self.dsh_runtime / "node_modules" / ".bin" / "dsh").chmod(0o755)
        self.dsh_auth = self.root / "credentials" / "deepseek.token"
        self.dsh_auth.write_text("DEEPSEEK_SECRET_SENTINEL\n", encoding="utf-8")
        self.dsh_auth.chmod(0o600)
        self.dsh_patch = self.root / "credentials" / "default.patch.yml"
        self.dsh_patch.write_text(
            (HARNESS / "runtime/dsh/default.patch.yml.example").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        self.antigravity_binary = self.root / "agent-runtimes" / "agy"
        self.antigravity_binary.write_text(
            "#!/usr/bin/env bash\n", encoding="utf-8"
        )
        self.antigravity_binary.chmod(0o755)
        self.antigravity_auth = self.root / "credentials" / "gemini.token"
        self.antigravity_auth.write_text(
            "GEMINI_SECRET_SENTINEL\n", encoding="utf-8"
        )
        self.antigravity_auth.chmod(0o600)
        self.grok_binary = self.root / "agent-runtimes" / "grok"
        self.grok_binary.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        self.grok_binary.chmod(0o755)
        self.grok_auth = self.root / "credentials" / "grok-auth.json"
        self.grok_auth.write_text(
            '{"https://auth.x.ai::client/auth_mode": "oidc"}\n', encoding="utf-8"
        )
        self.grok_auth.chmod(0o600)
        self.write_fake_commands()

        self.env = os.environ.copy()
        self.env.update(
            {
                "PATH": f"{self.fake_bin}:{self.env['PATH']}",
                "POSTTRAIN_CONFIG": str(self.root / "no-local-config.sh"),
                "POSTTRAIN_ROOT": str(self.root / "system"),
                "RUN_ROOT": str(self.root / "runs"),
                "IMAGE_PATH": str(self.image),
                "BASE_MODEL_ROOT": str(self.model_root),
                "DEFAULT_BASE_MODEL": "base-model",
                "VERL_CONDA_ENV_PATH": str(self.verl_env),
                "BASE_CONDA_ENV_PATH": str(self.base_env),
                "PT_CUDA": str(self.cuda_toolkit),
                "VERL_SRC_PATH": str(self.verl_env / "source" / "verl"),
                "LLAMA_FACTORY_SRC_PATH": str(
                    self.base_env / "source" / "LLaMA-Factory"
                ),
                "CONTAINER_RUNTIME": "singularity",
                "CONTAINER_NETWORK_ISOLATION": "shared",
                "ENABLE_CODEX_BIND": "0",
                "CLAUDE_CODE_PATH": str(self.claude_binary),
                "CLAUDE_AUTH_PATH": str(self.claude_opus_auth),
                "CLAUDE_BASE_URL": "https://api.example.invalid",
                # Legacy per-harness values must not override the one
                # control-plane proxy selected by NETWORK_PROXY_URL.
                "CLAUDE_NETWORK_PROXY_URL": (
                    "http://claude-proxy.test:8443"
                ),
                "CODEX_NETWORK_PROXY_URL": "http://codex-proxy.test:9443",
                "DSH_NODE_PATH": str(self.dsh_node),
                "DSH_RUNTIME_PATH": str(self.dsh_runtime),
                "DSH_AUTH_PATH": str(self.dsh_auth),
                "DSH_PATCH_PATH": str(self.dsh_patch),
                "DSH_BASE_URL": "https://api.example.invalid/v1",
                "ANTIGRAVITY_PATH": str(self.antigravity_binary),
                "ANTIGRAVITY_AUTH_PATH": str(self.antigravity_auth),
                "ANTIGRAVITY_BASE_URL": "https://gemini.example.invalid",
                "ANTIGRAVITY_NETWORK_PROXY_URL": (
                    "http://antigravity-proxy.test:7443"
                ),
                "GROK_CLI_PATH": str(self.grok_binary),
                "GROK_AUTH_PATH": str(self.grok_auth),
                "HF_CACHE_PROXY_ENABLE": "0",
                "RPC_DRAIN_IDLE_SECONDS": "0.05",
                "RPC_DRAIN_POLL_SECONDS": "0.01",
                "NETWORK_PROXY_URL": "http://proxy.test:3128",
                "NETWORK_NO_PROXY": "127.0.0.1,localhost",
                # The shipped profile: every operation submits its own
                # allocation.  Partition and node are stated instead of assumed,
                # so the suite does not depend on this machine's config file.
                "SITE_BACKEND": "slurm",
                "SITE_PARTITION": "testpart",
                "SLURMD_NODENAME": "hn-test",
                "GPU_QUOTA_RECONCILER_ENABLE": "1",
                "GPU_TYPE": "test-gpu",
                "DEFAULT_CPUS_PER_GPU": "3",
                "DEFAULT_MEM_PER_GPU_MB": "1024",
                "REQUIRE_PHYSICAL_GPU_BINDING": "0",
                "PHYSICAL_GPU_WAIT_POLL_SECONDS": "0.01",
                "FAKE_SRUN_ARGS": str(self.srun_args),
                "FAKE_SINGULARITY_ARGS": str(self.singularity_args),
                "FAKE_TMUX_ARGS": str(self.tmux_args),
                "FAKE_SYSTEMD_RUN_ARGS": str(self.systemd_run_args),
                "FAKE_SYSTEMCTL_STATE": str(self.systemctl_state),
                "XDG_CONFIG_HOME": str(self.root / "config"),
                "FAKE_TMUX_STATE": str(self.tmux_state),
                "FAKE_SCANCEL_ARGS": str(self.scancel_args),
                "FAKE_SRUN_STATE": str(self.srun_state),
                "FAKE_SRUN_SET_SLURM_IDENTITY": "1",
                "SUPERVISOR_READY_TIMEOUT_SECONDS": "0.3",
                "SUPERVISOR_READY_POLL_SECONDS": "0.02",
            }
        )

    def tearDown(self):
        self.stop_fake_tmux()
        self.tmp.cleanup()

    def stop_fake_tmux(self):
        if not self.tmux_state.exists():
            return
        try:
            state = json.loads(self.tmux_state.read_text(encoding="utf-8"))
            os.killpg(int(state["pid"]), signal.SIGKILL)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
        self.tmux_state.unlink(missing_ok=True)

    def make_env(self, name, source_name):
        env = self.root / f"{name}-env"
        (env / "bin").mkdir(parents=True)
        source = env / "source" / source_name
        source.mkdir(parents=True)
        os.symlink(sys.executable, env / "bin" / "python")
        (env / "bin" / "prefix-tool").write_text(
            f"#!/legacy/conda/{name}-env/bin/python\n",
            encoding="utf-8",
        )
        (source / ".gitignore").write_text(
            "ignored_runtime_output/\n", encoding="utf-8"
        )
        (source / "source_marker.py").write_text(
            "MARKER = True\n", encoding="utf-8"
        )
        subprocess.run(["git", "init", "--quiet", str(source)], check=True)
        subprocess.run(
            ["git", "-C", str(source), "config", "user.name", "Fixture"],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "config",
                "user.email",
                "fixture@example.invalid",
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "add", ".gitignore", "source_marker.py"],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "commit", "--quiet", "-m", "fixture"],
            check=True,
        )

        # The production source trees intentionally contain local changes to
        # tracked runtime files. They must survive snapshot creation.
        (source / "source_marker.py").write_text(
            "MARKER = 'tracked runtime patch'\n", encoding="utf-8"
        )

        # These simulate stale historical output and an untracked recipe file.
        # Neither may cross into a newly initialized run.
        (source / "ignored_runtime_output").mkdir()
        (source / "ignored_runtime_output" / "prior_recipe.yaml").write_text(
            "learning_rate: 5e-7\n", encoding="utf-8"
        )
        (source / "untracked_prior_recipe.txt").write_text(
            "private prior experiment\n", encoding="utf-8"
        )
        return env

    def write_executable(self, name, content):
        path = self.fake_bin / name
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def write_fake_commands(self):
        self.write_executable(
            "systemctl",
            "#!/usr/bin/env bash\nexit 0\n",
        )
        self.write_executable(
            "loginctl",
            "#!/usr/bin/env bash\n[ \"${1:-}\" != show-user ] || printf 'yes\\n'\n",
        )
        self.write_executable(
            "squeue",
            """#!/usr/bin/env python3
import os
import sys

if "--steps" in sys.argv[1:]:
    sys.stdout.write(os.environ.get("FAKE_SQUEUE_STEPS", ""))
else:
    print("123 hn-test")
""",
        )
        self.write_executable(
            "scancel",
            """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

with open(os.environ["FAKE_SCANCEL_ARGS"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\\n")
""",
        )
        self.write_executable(
            "scontrol",
            "#!/usr/bin/env bash\nprintf 'JobId=123 NodeList=hn-test\\n'\n",
        )
        self.write_executable(
            "srun",
            """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
required_arg = os.environ.get("FAKE_REQUIRED_SRUN_ARG")
if required_arg and required_arg not in args:
    print(f"missing required srun argument: {required_arg}", file=sys.stderr)
    raise SystemExit(88)
with open(os.environ["FAKE_SRUN_ARGS"], "w", encoding="utf-8") as handle:
    json.dump(args, handle)
if os.environ.get("FAKE_SRUN_SET_SLURM_IDENTITY") == "1":
    gres = next((arg for arg in args if arg.startswith("--gres=gpu:")), "")
    gpu_count = int(gres.rsplit(":", 1)[-1]) if gres else 1
    os.environ.update({
        "SLURM_JOB_ID": "123",
        "SLURM_STEP_ID": "7",
        "SLURMD_NODENAME": "hn-test",
        "SLURM_STEP_GPUS": ",".join(str(index) for index in range(gpu_count)),
    })
Path(os.environ["FAKE_SRUN_STATE"]).write_text(str(os.getpid()), encoding="utf-8")
index = args.index("bash")
os.execvp(args[index], args[index:])
""",
        )
        self.write_executable(
            "sacct",
            """#!/usr/bin/env python3
import datetime
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
step_id = args[args.index("-j") + 1]
state_path = Path(os.environ["FAKE_SRUN_STATE"])
running = False
if state_path.exists():
    try:
        os.kill(int(state_path.read_text(encoding="utf-8")), 0)
        running = True
    except (OSError, ValueError):
        pass
now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
end = "Unknown" if running else (now + datetime.timedelta(seconds=1)).isoformat()
state = "RUNNING" if running else "COMPLETED"
command_exit = None
for lease in Path(os.environ["RUN_ROOT"]).glob(
    "*/provenance/gpu_quota_active/*.json"
):
    try:
        record = json.loads(lease.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        continue
    if record.get("slurm_step_id") == step_id and "command_exit_code" in record:
        command_exit = int(record["command_exit_code"])
        break
if not running and command_exit:
    state = "FAILED"
status = command_exit or 0
exit_status = f"0:{status - 128}" if status >= 128 else f"{status}:0"
print(
    f"{step_id}|{state}|{now.isoformat()}|{end}|hn-test|"
    f"gres/gpu:test-gpu=1|{exit_status}"
)
""",
        )
        self.write_executable(
            "singularity",
            """#!/usr/bin/env python3
import os
import json
import struct
import sys
import time
from pathlib import Path

with open(os.environ["FAKE_SINGULARITY_ARGS"], "w", encoding="utf-8") as handle:
    json.dump(sys.argv[1:], handle)
capture_stdin = os.environ.get("FAKE_SINGULARITY_CAPTURE_STDIN")
if capture_stdin:
    Path(capture_stdin).write_text(sys.stdin.read(), encoding="utf-8")
if os.environ.get("FAKE_SINGULARITY_POSTSAVE_SIGBUS") == "1":
    checkpoint_bind = next(arg for arg in sys.argv[1:] if ":/checkpoint:" in arg)
    checkpoint_root = Path(checkpoint_bind.split(":/checkpoint", 1)[0])
    model = checkpoint_root / "model"
    model.mkdir(parents=True)
    header = json.dumps(
        {"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
        separators=(",", ":"),
    ).encode("utf-8")
    header += b" " * ((8 - len(header) % 8) % 8)
    (model / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0)
    )
    for name, value in (
        ("config.json", {"model_type": "fixture"}),
        ("tokenizer_config.json", {"eos_token": "</s>"}),
        (
            "trainer_state.json",
            {
                "global_step": 4,
                "max_steps": 4,
                "epoch": 1.0,
                "num_train_epochs": 1,
            },
        ),
        ("train_results.json", {"train_runtime": 2.0, "train_loss": 0.5}),
    ):
        (model / name).write_text(json.dumps(value) + "\\n", encoding="utf-8")
    print("Training completed.", file=sys.stderr)
    print(
        "[INFO|modeling_utils.py] Model weights saved in "
        "/checkpoint/model/model.safetensors",
        file=sys.stderr,
    )
    print("torch.distributed.elastic ChildFailedError", file=sys.stderr)
    print("traceback : Signal 7 (SIGBUS) received by PID 123", file=sys.stderr)
    raise SystemExit(1)
time.sleep(float(os.environ.get("FAKE_SINGULARITY_SLEEP_SECONDS", "0")))
print("fake training stdout")
print("fake training stderr", file=sys.stderr)
raise SystemExit(int(os.environ.get("FAKE_SINGULARITY_EXIT", "0")))
""",
        )
        self.write_executable(
            "ssh",
            """#!/usr/bin/env python3
import os
import subprocess
import sys
from pathlib import Path

args = sys.argv[1:]
index = 0
while index < len(args):
    if args[index] == "-n":
        index += 1
        continue
    if args[index] == "-o":
        index += 2
        continue
    break
if len(args) - index < 2:
    raise SystemExit("fake ssh requires NODE COMMAND")
if os.environ.get("FAKE_SSH_ALWAYS_FAIL") == "1":
    raise SystemExit(255)
fail_once = os.environ.get("FAKE_SSH_FAIL_ONCE_FILE")
if fail_once:
    sentinel = Path(fail_once)
    if not sentinel.exists():
        sentinel.write_text("failed once\\n", encoding="utf-8")
        raise SystemExit(255)
command = args[index + 1]
raise SystemExit(subprocess.run(["bash", "-c", command]).returncode)
""",
        )
        self.write_executable(
            "nvidia-smi",
            """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

if any(arg.startswith("--query-compute-apps=") for arg in sys.argv):
    if os.environ.get("FAKE_GPU_COMPUTE_QUERY_FAIL") == "1":
        raise SystemExit(1)
    records = json.loads(os.environ.get("FAKE_GPU_COMPUTE_SEQUENCE", '[""]'))
    state_path = Path(os.environ.get("FAKE_GPU_COMPUTE_STATE", "/dev/null"))
    old_state = state_path.read_text() if state_path.exists() else ""
    call_index = int(old_state) if old_state.strip() else 0
    print(records[min(call_index, len(records) - 1)])
    state_path.write_text(str(call_index + 1))
    raise SystemExit(0)

sequence = os.environ.get("FAKE_GPU_INVENTORY_SEQUENCE")
sequence_state = os.environ.get("FAKE_GPU_INVENTORY_SEQUENCE_STATE")
if sequence and sequence_state:
    records = json.loads(sequence)
    state_path = Path(sequence_state)
    call_index = (
        int(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else 0
    )
    print(records[min(call_index, len(records) - 1)])
    state_path.write_text(str(call_index + 1), encoding="utf-8")
    raise SystemExit(0)
inventory = os.environ.get("FAKE_GPU_INVENTORY")
if inventory:
    print(inventory)
else:
    print(f"0, {os.environ.get('FAKE_GPU_MEMORY_USED_MIB', '0')}")
""",
        )
        self.write_executable(
            "tmux",
            """#!/usr/bin/env python3
import json
import os
import shlex
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

raw_args = sys.argv[1:]
args = raw_args
server = None
if len(args) >= 2 and args[0] == "-L":
    server = args[1]
    args = args[2:]
if args and args[0] == "has-session":
    state_path = Path(os.environ["FAKE_TMUX_STATE"])
    if not state_path.exists():
        raise SystemExit(1)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    expected = args[args.index("-t") + 1]
    if state.get("name") != expected or state.get("server") != server:
        raise SystemExit(1)
    try:
        os.kill(int(state["pid"]), 0)
    except OSError:
        raise SystemExit(1)
    raise SystemExit(0)
if args and args[0] == "kill-session":
    state_path = Path(os.environ["FAKE_TMUX_STATE"])
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        try:
            os.killpg(int(state["pid"]), signal.SIGKILL)
        except OSError:
            pass
        state_path.unlink(missing_ok=True)
    raise SystemExit(0)
with open(os.environ["FAKE_TMUX_ARGS"], "w", encoding="utf-8") as handle:
    json.dump(raw_args, handle)
mode = os.environ.get("FAKE_TMUX_READY_MODE", "none")
if mode in {"valid", "wrong"}:
    command = shlex.split(args[-1])
    supervisor = Path(command[0]).name
    if supervisor == "supervise_codex_run.sh":
        _, _, run_id, run_dir, _, model, effort, _, tmux_name, token, prompt_hash = command
        harness = "codex"
    else:
        (_, _, harness, run_id, run_dir, _, model, effort, _, tmux_name,
         token, prompt_hash, _) = command
    owner = subprocess.Popen(
        ["sleep", "30"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    state = {"name": tmux_name, "server": server, "pid": owner.pid}
    Path(os.environ["FAKE_TMUX_STATE"]).write_text(
        json.dumps(state) + "\\n", encoding="utf-8"
    )
    ready = Path(run_dir) / "provenance" / f"{harness}_supervisor" / "ready.json"
    ready.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "run_id": run_id,
        "harness": harness,
        "pid": owner.pid,
        "tmux_name": tmux_name,
        "launch_token": token,
        "prompt_sha256": ("b" * 64 if mode == "wrong" else prompt_hash),
        "model": model,
        "reasoning_effort": effort,
        "published_at": datetime.now(timezone.utc).isoformat(),
    }
    ready.write_text(json.dumps(record) + "\\n", encoding="utf-8")
""",
        )
        self.write_executable(
            "systemd-run",
            """#!/usr/bin/env python3
import json
import os
import subprocess
import sys

args = sys.argv[1:]
with open(os.environ["FAKE_SYSTEMD_RUN_ARGS"], "w", encoding="utf-8") as handle:
    json.dump(args, handle)
separator = args.index("--")
raise SystemExit(subprocess.call(args[separator + 1:]))
""",
        )

    def ctl(self, *args, check=True):
        return subprocess.run(
            [str(CTL), *args],
            cwd=HARNESS,
            env=self.env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=check,
        )

    def assert_gpu_lock_available(self, run_dir):
        lock = run_dir / ".locks" / "gpu-operation.flock"
        self.assertTrue(lock.is_file())
        result = subprocess.run(
            ["flock", "-n", str(lock), "true"],
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def assert_gpu_lock_eventually_available(self, run_dir, timeout=20):
        # 5s was enough on an idle machine and not enough under a full test
        # run: the killed process can take a while to be reaped.  The bound
        # is still there, so a real leak still fails.
        lock = run_dir / ".locks" / "gpu-operation.flock"
        self.assertTrue(lock.is_file())
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = subprocess.run(
                ["flock", "-n", str(lock), "true"],
                text=True,
                capture_output=True,
            )
            if result.returncode == 0:
                return
            time.sleep(0.05)
        self.fail(f"GPU flock remained held for {timeout} seconds: {lock}")

    def test_init_run_exposes_only_required_interface_skills(self):
        self.ctl("init-run", "run_skill_boundary")
        skills_root = (
            self.root
            / "runs"
            / "run_skill_boundary"
            / "workspace"
            / ".agents"
            / "skills"
        )
        actual = {
            path.parent.name for path in skills_root.glob("*/SKILL.md")
        }
        self.assertEqual(
            actual,
            {
                "posttrain-environment",
                "evaluation-evidence-contract",
                "evaluation-readiness-preflight",
                "llamafactory-train-preflight",
            },
        )
        for removed in (
            "research-nearest-recipe",
            "adapt-training-exposure",
            "plan-expensive-evaluation",
            "eval-gpu-efficiency",
            "controlled-target-comparison",
            "external-gpu-eval-accounting",
        ):
            self.assertFalse((skills_root / removed).exists())

    @staticmethod
    def write_valid_experiment_intent(run_dir, hypothesis="fixture hypothesis"):
        (run_dir / "workspace/experiment_intent.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "hypothesis": hypothesis,
                    "intervention": {"material_change": "fixture intervention"},
                    "decision_use": {
                        "uncertainty": "whether the fixture intervention works",
                        "if_supported": "select the candidate",
                        "if_refuted": "retain the parent",
                        "if_inconclusive": "retain the parent and stop",
                    },
                    "budget": {
                        "max_total_gpu_hours": 2.0,
                        "includes": ["training", "checkpoint selection"],
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )

    def test_init_run_cleans_runtime_source_snapshot(self):
        self.ctl("init-run", "run_clean_source")
        run_dir = self.root / "runs" / "run_clean_source"

        for env, name in (
            (self.verl_env, "verl"),
            (self.base_env, "LLaMA-Factory"),
        ):
            upstream = env / "source" / name
            snapshot = run_dir / "env_source" / name
            stamp = snapshot / ".posttrain-source-snapshot-v1.json"

            self.assertEqual(
                (snapshot / "source_marker.py").read_text(encoding="utf-8"),
                "MARKER = 'tracked runtime patch'\n",
            )
            self.assertFalse((snapshot / "ignored_runtime_output").exists())
            self.assertFalse((snapshot / "untracked_prior_recipe.txt").exists())
            self.assertFalse((snapshot / ".git").exists())
            self.assertTrue(stamp.is_file())
            self.assertEqual(
                json.loads(stamp.read_text(encoding="utf-8")),
                {
                    "policy": "git-index-working-tree-v1",
                    "schema_version": 1,
                },
            )

            # Snapshot creation must not clean or otherwise modify the shared
            # source tree.
            self.assertTrue((upstream / "ignored_runtime_output").is_dir())
            self.assertTrue((upstream / "untracked_prior_recipe.txt").is_file())

    def test_existing_source_without_clean_snapshot_provenance_fails_closed(self):
        self.ctl("init-run", "run_legacy_source")
        run_dir = self.root / "runs" / "run_legacy_source"
        stamp = (
            run_dir
            / "env_source"
            / "verl"
            / ".posttrain-source-snapshot-v1.json"
        )
        stamp.chmod(0o644)
        stamp.write_text('{"schema_version":1}\n', encoding="utf-8")

        result = self.ctl(
            "agent-shell",
            "run_legacy_source",
            "--",
            "true",
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "invalid snapshot provenance",
            result.stderr,
        )

    def test_non_git_runtime_source_fails_without_partial_snapshot(self):
        non_git = self.root / "non-git-runtime-source"
        non_git.mkdir()
        (non_git / "runtime.py").write_text("VALUE = 1\n", encoding="utf-8")
        self.env["VERL_SRC_PATH"] = str(non_git)

        result = self.ctl("init-run", "run_non_git_source", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("runtime source is not a Git worktree", result.stderr)

        env_source = self.root / "runs" / "run_non_git_source" / "env_source"
        self.assertFalse((env_source / "verl").exists())
        self.assertEqual(
            list(env_source.glob(".verl.source-snapshot.*")),
            [],
        )

    def test_train_run_rejects_invalid_shell_before_gpu_allocation(self):
        self.ctl("init-run", "run_train_preflight_shell")
        run_dir = self.root / "runs" / "run_train_preflight_shell"
        (run_dir / "workspace" / "train.sh").write_text(
            "#!/usr/bin/env bash\nif then\n", encoding="utf-8"
        )
        (run_dir / "data" / "train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )

        result = self.ctl(
            "train-run",
            "run_train_preflight_shell",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("TRAIN-SCRIPT-SYNTAX", result.stderr)
        self.assertFalse(self.srun_args.exists())
        self.assertEqual(
            list((run_dir / "provenance" / "gpu_quota_active").glob("*.json")),
            [],
        )

    def test_train_run_rejects_invalid_timeout_before_gpu_allocation(self):
        self.ctl("init-run", "run_train_preflight_timeout")
        run_dir = self.root / "runs" / "run_train_preflight_timeout"
        (run_dir / "workspace" / "train.sh").write_text(
            "#!/usr/bin/env bash\ntimeout --timeout 5m python train.py\n",
            encoding="utf-8",
        )
        (run_dir / "data" / "train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )

        result = self.ctl(
            "train-run",
            "run_train_preflight_timeout",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("TRAIN-TIMEOUT-ARGS", result.stderr)
        self.assertFalse(self.srun_args.exists())
        self.assertEqual(
            list((run_dir / "provenance" / "gpu_quota_active").glob("*.json")),
            [],
        )

    def test_train_run_automatically_rejects_invalid_llamafactory_config(self):
        self.ctl("init-run", "run_train_preflight_lf")
        run_dir = self.root / "runs" / "run_train_preflight_lf"
        workspace = run_dir / "workspace"
        (workspace / "train.sh").write_text(
            "#!/usr/bin/env bash\n"
            "llamafactory-cli train /frozen_code/train.yaml\n",
            encoding="utf-8",
        )
        (workspace / "train.yaml").write_text(
            "dataset: fixture\n"
            "dataset_dir: /frozen_code/data\n"
            "output_dir: /tmp/checkpoint\n",
            encoding="utf-8",
        )
        (workspace / "data").mkdir()
        (workspace / "data" / "dataset_info.json").write_text(
            json.dumps({"fixture": {"file_name": "/approved_data/train.jsonl"}})
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "data" / "train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )
        self.env["POSTTRAIN_PREFLIGHT_TEST_STATIC_ONLY"] = "1"

        result = self.ctl(
            "train-run",
            "run_train_preflight_lf",
            "--env",
            "base",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-OUTPUT-PATH", result.stderr)
        self.assertFalse(self.srun_args.exists())
        self.assertEqual(
            list((run_dir / "provenance" / "gpu_quota_active").glob("*.json")),
            [],
        )

    def test_train_run_automatically_runs_llamafactory_runtime_parser(self):
        self.ctl("init-run", "run_train_preflight_lf_runtime")
        run_dir = self.root / "runs" / "run_train_preflight_lf_runtime"
        workspace = run_dir / "workspace"
        (workspace / "train.sh").write_text(
            "#!/usr/bin/env bash\n"
            "llamafactory-cli train /frozen_code/train.yaml\n",
            encoding="utf-8",
        )
        (workspace / "train.yaml").write_text(
            "dataset: fixture\n"
            "dataset_dir: /frozen_code/data\n"
            "output_dir: /checkpoint\n",
            encoding="utf-8",
        )
        (workspace / "data").mkdir()
        (workspace / "data" / "dataset_info.json").write_text(
            json.dumps({"fixture": {"file_name": "/approved_data/train.jsonl"}})
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "data" / "train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )
        runtime_marker = self.root / "llamafactory-runtime-parser-called"
        fake_python = self.fake_bin / "llamafactory-runtime-python"
        fake_python.write_text(
            "#!/usr/bin/env bash\n"
            "printf 'called\\n' >\"$FAKE_LF_RUNTIME_MARKER\"\n"
            "printf 'RuntimeError: callback construction failed\\n' >&2\n"
            "exit 1\n",
            encoding="utf-8",
        )
        fake_python.chmod(0o755)
        self.env.update(
            {
                "LLAMAFACTORY_PREFLIGHT_PYTHON": str(fake_python),
                "LLAMAFACTORY_PREFLIGHT_SOURCE": str(
                    self.base_env / "source" / "LLaMA-Factory"
                ),
                "FAKE_LF_RUNTIME_MARKER": str(runtime_marker),
            }
        )

        result = self.ctl(
            "train-run",
            "run_train_preflight_lf_runtime",
            "--env",
            "base",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LF-RUNTIME-PARSER", result.stderr)
        self.assertIn("callback construction failed", result.stderr)
        self.assertTrue(runtime_marker.is_file())
        self.assertFalse(self.srun_args.exists())

    def test_train_run_records_frozen_llamafactory_config_hash(self):
        self.ctl("init-run", "run_train_preflight_lf_record")
        run_dir = self.root / "runs" / "run_train_preflight_lf_record"
        workspace = run_dir / "workspace"
        (workspace / "train.sh").write_text(
            "#!/usr/bin/env bash\n"
            "llamafactory-cli train /frozen_code/train.yaml\n",
            encoding="utf-8",
        )
        (workspace / "train.yaml").write_text(
            "dataset: fixture\n"
            "dataset_dir: /frozen_code/data\n"
            "output_dir: /checkpoint\n",
            encoding="utf-8",
        )
        (workspace / "data").mkdir()
        (workspace / "data" / "dataset_info.json").write_text(
            json.dumps({"fixture": {"file_name": "/approved_data/train.jsonl"}})
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "data" / "train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )
        self.env["POSTTRAIN_PREFLIGHT_TEST_STATIC_ONLY"] = "1"

        self.ctl(
            "train-run",
            "run_train_preflight_lf_record",
            "--env",
            "base",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
        )

        provenance = run_dir / "provenance" / "train_runs" / "train_run_0001"
        preflight = json.loads(
            (provenance / "train_preflight.json").read_text(encoding="utf-8")
        )
        frozen_config = (
            run_dir / "frozen_code_snapshots" / "train_run_0001" / "train.yaml"
        )
        self.assertEqual(preflight["framework"], "llamafactory")
        self.assertEqual(preflight["checks"][-1], "llamafactory_integration")
        self.assertEqual(
            preflight["configs"],
            [
                {
                    "path": "/frozen_code/train.yaml",
                    "sha256": hashlib.sha256(frozen_config.read_bytes()).hexdigest(),
                }
            ],
        )

    def test_train_run_rejects_llamafactory_in_wrong_runtime_environment(self):
        self.ctl("init-run", "run_train_preflight_lf_env")
        run_dir = self.root / "runs" / "run_train_preflight_lf_env"
        workspace = run_dir / "workspace"
        (workspace / "train.sh").write_text(
            "#!/usr/bin/env bash\n"
            "llamafactory-cli train /frozen_code/train.yaml\n",
            encoding="utf-8",
        )
        (workspace / "train.yaml").write_text(
            "dataset: fixture\n"
            "dataset_dir: /frozen_code/data\n"
            "output_dir: /checkpoint\n",
            encoding="utf-8",
        )
        (workspace / "data").mkdir()
        (workspace / "data" / "dataset_info.json").write_text(
            json.dumps({"fixture": {"file_name": "/approved_data/train.jsonl"}})
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "data" / "train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )
        self.env["POSTTRAIN_PREFLIGHT_TEST_STATIC_ONLY"] = "1"

        result = self.ctl(
            "train-run",
            "run_train_preflight_lf_env",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("TRAIN-LF-RUNTIME-ENV", result.stderr)
        self.assertFalse(self.srun_args.exists())

    def test_train_run_records_preflight_for_exact_frozen_inputs(self):
        self.ctl("init-run", "run_train_preflight_record")
        run_dir = self.root / "runs" / "run_train_preflight_record"
        (run_dir / "workspace" / "train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        (run_dir / "data" / "train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )

        self.ctl(
            "train-run",
            "run_train_preflight_record",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
        )

        provenance = run_dir / "provenance" / "train_runs" / "train_run_0001"
        self.assertTrue((provenance / "train_preflight.json").is_file())
        preflight = json.loads(
            (provenance / "train_preflight.json").read_text(encoding="utf-8")
        )
        frozen_script = (
            run_dir / "frozen_code_snapshots" / "train_run_0001" / "train.sh"
        )
        source_manifest = provenance / "source_manifest.json"
        environment_source_manifest = provenance / "environment_source_manifest.json"
        python_user_manifest = provenance / "python_user_manifest.json"
        approved_manifest = (
            run_dir
            / "provenance"
            / "approved_data"
            / "train_run_0001_data.manifest.json"
        )
        self.assertEqual(preflight["status"], "passed")
        self.assertEqual(preflight["runtime_env"], "verl")
        self.assertEqual(preflight["framework"], "generic-shell")
        self.assertEqual(preflight["script"]["path"], "/frozen_code/train.sh")
        self.assertEqual(
            preflight["script"]["sha256"],
            hashlib.sha256(frozen_script.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            preflight["source_manifest_sha256"],
            hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        )
        self.assertIn("environment_source_manifest_sha256", preflight)
        self.assertEqual(
            preflight["environment_source_manifest_sha256"],
            hashlib.sha256(environment_source_manifest.read_bytes()).hexdigest(),
        )
        self.assertIn("python_user_manifest_sha256", preflight)
        self.assertEqual(
            preflight["python_user_manifest_sha256"],
            hashlib.sha256(python_user_manifest.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            preflight["approved_data_manifest_sha256"],
            hashlib.sha256(approved_manifest.read_bytes()).hexdigest(),
        )
        train_manifest = json.loads(
            (provenance / "train_run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(train_manifest["preflight"], "train_preflight.json")

    def test_train_run_records_live_logs_resources_and_quota(self):
        self.ctl("init-run", "run_test")
        run_dir = self.root / "runs" / "run_test"
        (run_dir / "workspace" / "train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        codex_state = run_dir / "workspace" / ".posttrain-codex" / "state.sqlite"
        codex_state.parent.mkdir()
        codex_state.write_bytes(b"private controller state")
        harness_dir = run_dir / "workspace" / "harness"
        harness_dir.mkdir()
        os.symlink("missing-operator-file", harness_dir / "AGENTS.md")
        self.write_valid_experiment_intent(
            run_dir,
            hypothesis="verified examples improve tool selection",
        )
        (run_dir / "data" / "train.jsonl").write_text(
            json.dumps({"prompt": "training prompt", "response": "answer"}) + "\n",
            encoding="utf-8",
        )
        python_user_file = run_dir / "cache" / "python_user" / "package_marker.py"
        python_user_file.write_text("VERSION = 1\n", encoding="utf-8")
        os.symlink("package_marker.py", python_user_file.with_name("package_link.py"))
        source_file = run_dir / "env_source" / "verl" / "source_marker.py"
        source_before = source_file.read_text(encoding="utf-8")

        result = self.ctl(
            "train-run",
            "run_test",
            "--env",
            "verl",
            "--gpus",
            "2",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
        )
        self.assertIn("Logs: /run/logs/train_runs/train_run_0001", result.stdout)

        args = json.loads(self.srun_args.read_text(encoding="utf-8"))
        self.assertTrue(any(arg.startswith("--job-name=pt_run_test_") for arg in args))
        self.assertIn("--cpus-per-task=6", args)
        self.assertIn("--mem=2048M", args)
        selected_model_bind = (
            f"{self.model_root / 'base-model'}:/base-models/base-model:ro"
        )
        self.assertIn(selected_model_bind, args)
        self.assertIn(
            f"{run_dir / 'checkpoints'}:/run/checkpoints:ro",
            args,
        )
        self.assertIn(
            f"{self.verl_env}:/legacy/conda/verl-env:ro",
            args,
        )
        self.assertIn(f"{self.cuda_toolkit}:/opt/cuda:ro", args)
        self.assertNotIn(f"{self.model_root}:/base-models:ro", args)
        self.assertFalse(any("other-model" in arg for arg in args))
        self.assertFalse(any(":/models:" in arg for arg in args))

        frozen_source = run_dir / "frozen_source_snapshots" / "train_run_0001"
        frozen_python = run_dir / "frozen_python_snapshots" / "train_run_0001"
        self.assertIn(
            f"{frozen_source}:/run/env_source:ro",
            args,
        )
        self.assertIn(
            f"{frozen_python}:/run/cache/python_user:ro",
            args,
        )
        self.assertNotIn(
            f"{run_dir / 'cache' / 'python_user'}:/run/cache/python_user:ro",
            args,
        )

        source_file.write_text("MARKER = 'changed'\n", encoding="utf-8")
        python_user_file.write_text("VERSION = 2\n", encoding="utf-8")
        self.assertEqual(
            (frozen_source / "verl" / "source_marker.py").read_text(
                encoding="utf-8"
            ),
            source_before,
        )
        self.assertEqual(
            (frozen_python / "package_marker.py").read_text(encoding="utf-8"),
            "VERSION = 1\n",
        )
        self.assertEqual(
            os.readlink(frozen_python / "package_link.py"),
            "package_marker.py",
        )

        log_dir = run_dir / "logs" / "train_runs" / "train_run_0001"
        prov_dir = run_dir / "provenance" / "train_runs" / "train_run_0001"
        self.assertIn("fake training stdout", (log_dir / "stdout.log").read_text())
        self.assertIn("fake training stderr", (log_dir / "stderr.log").read_text())
        self.assertEqual(
            (log_dir / "stdout.log").read_text(),
            (prov_dir / "stdout.log").read_text(),
        )
        self.assertEqual(
            (log_dir / "stderr.log").read_text(),
            (prov_dir / "stderr.log").read_text(),
        )
        self.assertNotEqual(
            (log_dir / "stdout.log").stat().st_ino,
            (prov_dir / "stdout.log").stat().st_ino,
        )

        manifest = json.loads(
            (prov_dir / "train_run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            manifest["stdout_agent_path"],
            "/run/logs/train_runs/train_run_0001/stdout.log",
        )
        self.assertEqual(manifest["memory_mb"], 2048)
        self.assertEqual(manifest["frozen_source_path"], str(frozen_source))
        self.assertEqual(manifest["frozen_python_user_path"], str(frozen_python))
        transaction = json.loads(
            (prov_dir / "preallocation_transaction.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(transaction["status"], "committed")
        self.assertEqual(transaction["published_count"], 9)

        approved_manifest = json.loads(
            (
                run_dir
                / "provenance/approved_data/train_run_0001_data.manifest.json"
            ).read_text(encoding="utf-8")
        )
        source_manifest = json.loads(
            (prov_dir / "source_manifest.json").read_text(encoding="utf-8")
        )
        self.assertFalse(
            (run_dir / "frozen_code_snapshots/train_run_0001/.posttrain-codex").exists()
        )
        self.assertFalse(
            (run_dir / "frozen_code_snapshots/train_run_0001/harness").exists()
        )
        self.assertEqual(
            approved_manifest["root"],
            str(run_dir / "approved_data/train_run_0001_data"),
        )
        self.assertEqual(
            source_manifest["root"],
            str(run_dir / "frozen_code_snapshots/train_run_0001"),
        )

        checkpoint_manifest = json.loads(
            (prov_dir / "checkpoint_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(checkpoint_manifest["schema_version"], 1)
        self.assertIs(checkpoint_manifest["valid"], True)
        self.assertEqual(
            checkpoint_manifest["root"],
            str(run_dir / "checkpoints" / "train_run_0001"),
        )

        env_manifest = json.loads(
            (prov_dir / "environment_source_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        python_manifest = json.loads(
            (prov_dir / "python_user_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(env_manifest["root"], str(frozen_source))
        self.assertEqual(python_manifest["root"], str(frozen_python))
        self.assertIn(
            "package_marker.py",
            {entry["path"] for entry in python_manifest["entries"]},
        )
        link_entry = next(
            entry
            for entry in python_manifest["entries"]
            if entry["path"] == "package_link.py"
        )
        self.assertEqual(link_entry["type"], "symlink")
        self.assertEqual(link_entry["target"], "package_marker.py")

        quota = json.loads(
            self.ctl("quota", "run_test", "--json").stdout
        )
        self.assertEqual(quota["active"], [])
        self.assertEqual(quota["finalized_records"], 1)
        evidence = json.loads(
            (run_dir / "provenance/run_evidence.json").read_text(encoding="utf-8")
        )
        iteration = evidence["observed_facts"]["iterations"][0]
        self.assertEqual(
            iteration["declared_experiment"]["content"]["hypothesis"],
            "verified examples improve tool selection",
        )
        self.assertGreater(iteration["execution"]["charged_gpu_hours"], 0)

    def test_train_run_rents_its_own_allocation_on_a_slurm_site(self):
        """A slurm site submits its own allocation instead of reusing one."""
        self.env.update(
            SITE_BACKEND="slurm",
            SITE_PARTITION="testpart",
            SITE_GRES="gpu:test-gpu:4",
            GPU_TYPE="test-gpu",
        )
        self.ctl("init-run", "run_slurm")
        run_dir = self.root / "runs" / "run_slurm"
        (run_dir / "workspace" / "train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        self.write_valid_experiment_intent(
            run_dir, hypothesis="a slurm site rents what it needs"
        )
        (run_dir / "data" / "train.jsonl").write_text(
            json.dumps({"prompt": "prompt", "response": "answer"}) + "\n",
            encoding="utf-8",
        )
        result = self.ctl(
            "train-run",
            "run_slurm",
            "--env",
            "verl",
            "--gpus",
            "2",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
        )
        self.assertIn("Raw exit code: 0", result.stdout)
        args = json.loads(self.srun_args.read_text(encoding="utf-8"))
        self.assertIn("--partition=testpart", args)
        self.assertIn("--gres=gpu:test-gpu:2", args)
        self.assertEqual(
            [arg for arg in args if arg.startswith("--jobid=")],
            [],
            "a slurm step must not reuse an allocation it did not start",
        )

    def test_quota_starts_single_control_plane_reconciler(self):
        self.ctl("init-run", "run_reconciler")
        self.env.update(
            {
                "GPU_QUOTA_RECONCILER_ENABLE": "1",
                "GPU_QUOTA_RECONCILE_INTERVAL_SECONDS": "60",
            }
        )
        self.write_executable(
            "systemctl",
            """#!/usr/bin/env python3
import os
import sys
from pathlib import Path

state = Path(os.environ["FAKE_SYSTEMCTL_STATE"])
args = sys.argv[1:]
if "is-active" in args:
    raise SystemExit(0 if state.exists() else 3)
if "enable" in args and "--now" in args:
    state.write_text("active\\n", encoding="utf-8")
raise SystemExit(0)
""",
        )
        self.write_executable(
            "loginctl",
            "#!/usr/bin/env bash\n[ \"${1:-}\" != show-user ] || printf 'yes\\n'\n",
        )

        result = self.ctl("quota", "run_reconciler", "--json")
        second = self.ctl("quota", "run_reconciler", "--json")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        units = list(
            (self.root / "config/systemd/user").glob(
                "posttrain-gpu-quota-reconciler-*.service"
            )
        )
        self.assertEqual(len(units), 1)
        self.assertRegex(
            units[0].name,
            r"^posttrain-gpu-quota-reconciler-[0-9a-f]{16}\.service$",
        )
        content = units[0].read_text(encoding="utf-8")
        self.assertIn("Restart=always", content)
        self.assertRegex(
            content,
            r"Environment=POSTTRAIN_GPU_QUOTA_IMPLEMENTATION_SHA256=[0-9a-f]{64}",
        )
        self.assertIn(str(HARNESS / "lib/gpu_quota.py"), content)
        self.assertIn("watch", content)
        self.assertIn(str(self.root / "runs"), content)
        self.assertIn("--interval-seconds 60", content)
        self.assertIn("WantedBy=default.target", content)
        self.assertTrue(self.systemctl_state.exists())

    def test_agent_gpu_operation_fails_closed_without_linger(self):
        self.ctl("init-run", "run_no_linger")
        self.env.update(
            {
                "GPU_QUOTA_RECONCILER_ENABLE": "1",
            }
        )
        self.write_executable(
            "systemctl",
            "#!/usr/bin/env bash\nexit 0\n",
        )
        self.write_executable(
            "loginctl",
            "#!/usr/bin/env bash\n[ \"${1:-}\" != show-user ] || printf 'no\\n'\n",
        )

        result = self.ctl(
            "gpu-debug",
            "run_no_linger",
            "--gpus",
            "1",
            "--cmd",
            "true",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("user linger is disabled", result.stderr)

    def test_agent_gpu_operation_fails_closed_when_reconciler_is_disabled(self):
        self.ctl("init-run", "run_reconciler_disabled")
        self.env["GPU_QUOTA_RECONCILER_ENABLE"] = "0"

        result = self.ctl(
            "gpu-debug",
            "run_reconciler_disabled",
            "--gpus",
            "1",
            "--cmd",
            "true",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("require the persistent quota reconciler", result.stderr)

    def test_quota_json_stays_valid_when_optional_reconciler_cannot_start(self):
        self.ctl("init-run", "run_optional_reconciler")
        self.env.update(
            {
                "GPU_QUOTA_RECONCILER_ENABLE": "1",
            }
        )
        self.write_executable(
            "systemctl",
            "#!/usr/bin/env bash\n[ \"${2:-}\" != enable ]\n",
        )
        self.write_executable(
            "loginctl",
            "#!/usr/bin/env bash\n[ \"${1:-}\" != show-user ] || printf 'yes\\n'\n",
        )

        result = self.ctl("quota", "run_optional_reconciler", "--json")

        self.assertEqual(json.loads(result.stdout)["active"], [])
        self.assertIn("could not enable persistent", result.stderr)

    def test_train_run_preallocation_failure_is_retryable(self):
        self.ctl("init-run", "run_preallocation_retry")
        run_dir = self.root / "runs" / "run_preallocation_retry"
        (run_dir / "workspace/train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        bad_link = run_dir / "workspace/bad-link"
        os.symlink("train.sh", bad_link)
        self.write_valid_experiment_intent(run_dir)
        (run_dir / "data/train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )

        command = (
            "train-run",
            "run_preallocation_retry",
            "--env",
            "base",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
        )
        failed = self.ctl(*command, check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("refusing symlink file in workspace", failed.stderr)
        for path in (
            run_dir / "approved_data/train_run_0001_data",
            run_dir
            / "provenance/approved_data/train_run_0001_data.manifest.json",
            run_dir / "frozen_code_snapshots/train_run_0001",
            run_dir / "frozen_source_snapshots/train_run_0001",
            run_dir / "frozen_python_snapshots/train_run_0001",
            run_dir / "provenance/train_runs/train_run_0001",
            run_dir / "checkpoints/train_run_0001",
            run_dir / "logs/train_runs/train_run_0001",
            run_dir / "tmp/train_runs/train_run_0001",
        ):
            self.assertFalse(path.exists(), path)
        self.assertFalse((run_dir / "approved_data/current").exists())
        self.assertEqual(
            list((run_dir / "host_control/train_preallocations").iterdir()), []
        )
        quota = json.loads(self.ctl("quota", "run_preallocation_retry", "--json").stdout)
        self.assertEqual(quota["active"], [])
        self.assertEqual(quota["finalized_records"], 0)

        bad_link.unlink()
        retried = self.ctl(*command)
        self.assertIn("Train run: train_run_0001", retried.stdout)
        self.assertTrue(
            (run_dir / "provenance/train_runs/train_run_0001").is_dir()
        )

    def test_check_data_preflight_uses_task_policy_without_gpu_or_approval(self):
        self.ctl("init-run", "run_check_data")
        run_dir = self.root / "runs/run_check_data"
        prompt = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
        ref = run_dir / "references/check.jsonl"
        ref.write_text(json.dumps({"prompt": prompt}) + "\n")
        config_path = run_dir / "task_config.json"
        config = json.loads(config_path.read_text())
        config["data_policy"] = {"leakage_reference_paths": ["/run/references/check.jsonl"]}
        config_path.chmod(0o600)
        config_path.write_text(json.dumps(config))
        config_path.chmod(0o444)
        data = run_dir / "data/check.jsonl"
        data.write_bytes(ref.read_bytes())
        rejected = self.ctl("check-data", "run_check_data", "--path", "/run/data/check.jsonl", check=False)
        self.assertEqual(rejected.returncode, 1, rejected.stderr)
        self.assertFalse(json.loads(rejected.stdout)["passed"])
        data.write_text('{"prompt":"unrelated training sample"}\n')
        passed = self.ctl("check-data", "run_check_data", "--path", "/run/data/check.jsonl")
        self.assertTrue(json.loads(passed.stdout)["passed"])
        self.assertFalse((run_dir / "approved_data/current").exists())
        self.assertFalse(self.srun_args.exists())
        override = self.ctl("check-data", "run_check_data", "--path", "/run/data/check.jsonl", "--leakage-reference", "/run/data/check.jsonl", check=False)
        self.assertNotEqual(override.returncode, 0)

    def test_data_gate_rejection_persists_complete_agent_report(self):
        self.ctl("init-run", "run_gate_report")
        run_dir = self.root / "runs" / "run_gate_report"
        (run_dir / "workspace/train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        self.write_valid_experiment_intent(run_dir)

        reference_prompts = {
            "CRUXEval/cruxeval.jsonl": (
                "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
            ),
            "MBPPPlus/mbpp.jsonl": (
                "one two three four five six seven eight nine ten eleven twelve"
            ),
        }
        configured_paths = []
        for relative, prompt in reference_prompts.items():
            reference = run_dir / "references" / relative
            reference.parent.mkdir(parents=True, exist_ok=True)
            reference.write_text(
                json.dumps({"prompt": prompt}) + "\n",
                encoding="utf-8",
            )
            configured_paths.append(f"/run/references/{relative}")

        config_path = run_dir / "task_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["data_policy"] = {
            "leakage_reference_paths": configured_paths,
            "leakage_reference_specs": [],
            "leakage_reference_spec_schema_version": 1,
        }
        config_path.chmod(0o600)
        config_path.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        config_path.chmod(0o444)

        (run_dir / "data/train.jsonl").write_text(
            "".join(
                json.dumps({"prompt": prompt, "response": "answer"}) + "\n"
                for prompt in reference_prompts.values()
            ),
            encoding="utf-8",
        )

        failed = self.ctl(
            "train-run",
            "run_gate_report",
            "--env",
            "base",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
            check=False,
        )

        self.assertNotEqual(failed.returncode, 0)
        marker = "Data gate rejection report: "
        report_line = next(
            line for line in failed.stderr.splitlines() if line.startswith(marker)
        )
        agent_path = report_line.removeprefix(marker)
        self.assertTrue(agent_path.startswith("/run/provenance/preallocation_failures/"))
        report_path = run_dir / agent_path.removeprefix("/run/")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rejection = report["data_gate_rejection"]
        self.assertEqual(rejection["matched_training_record_count"], 2)
        self.assertEqual(len(rejection["matches"]), 2)
        self.assertEqual(
            rejection["matches_by_benchmark_reference"],
            [
                {
                    "benchmark_reference_path": path,
                    "matched_training_record_count": 1,
                }
                for path in configured_paths
            ],
        )
        self.assertEqual(
            {match["benchmark_reference_path"] for match in rejection["matches"]},
            set(configured_paths),
        )
        self.assertIn(
            "Inspect the report before changing or retrying training data.",
            failed.stderr,
        )
        self.assertEqual(
            list((run_dir / "host_control/train_preallocations").iterdir()), []
        )

    def test_train_run_publication_rolls_back_and_restores_current(self):
        self.ctl("init-run", "run_publish_rollback")
        run_dir = self.root / "runs" / "run_publish_rollback"
        (run_dir / "workspace/train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        self.write_valid_experiment_intent(run_dir)
        (run_dir / "data/prior.jsonl").write_text(
            '{"prompt":"old","response":"old"}\n', encoding="utf-8"
        )
        (run_dir / "data/train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )
        self.ctl(
            "approve-data",
            "run_publish_rollback",
            "--path",
            "/run/data/prior.jsonl",
        )
        current = run_dir / "approved_data/current"
        self.assertEqual(os.readlink(current), "approved_0001")

        command = (
            "train-run",
            "run_publish_rollback",
            "--env",
            "base",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
        )
        self.env["POSTTRAIN_TEST_PREALLOC_FAIL_AFTER_MOVES"] = "2"
        failed = self.ctl(*command, check=False)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("injected publication failure", failed.stderr)
        self.assertEqual(os.readlink(current), "approved_0001")
        self.assertFalse(
            (run_dir / "approved_data/train_run_0001_data").exists()
        )
        self.assertFalse(
            (
                run_dir
                / "provenance/approved_data/train_run_0001_data.manifest.json"
            ).exists()
        )
        self.assertFalse(
            (run_dir / "provenance/train_runs/train_run_0001").exists()
        )
        self.assertEqual(
            list((run_dir / "host_control/train_preallocations").iterdir()), []
        )

        del self.env["POSTTRAIN_TEST_PREALLOC_FAIL_AFTER_MOVES"]
        retried = self.ctl(*command)
        self.assertIn("Train run: train_run_0001", retried.stdout)
        self.assertEqual(os.readlink(current), "train_run_0001_data")

    def test_train_preallocation_recovers_after_publisher_process_dies(self):
        run_dir = self.root / "interrupted-run"
        staging = (
            run_dir
            / "host_control/train_preallocations/train_run_0001.interrupted"
        )
        staging.mkdir(parents=True)
        (run_dir / "approved_data/prior").mkdir(parents=True)
        current = run_dir / "approved_data/current"
        os.symlink("prior", current)
        (staging / "first").write_text("first\n", encoding="utf-8")
        (staging / "second").write_text("second\n", encoding="utf-8")
        first_destination = run_dir / "approved_data/train_run_0001_data"
        second_destination = (
            run_dir / "provenance/approved_data/train_run_0001_data.manifest.json"
        )
        record = (
            run_dir
            / "provenance/train_runs/train_run_0001/preallocation_transaction.json"
        )
        helper = HARNESS / "lib/train_preallocation.py"
        env = self.env.copy()
        env["POSTTRAIN_TEST_PREALLOC_CRASH_AFTER_MOVES"] = "2"
        published = subprocess.run(
            [
                sys.executable,
                str(helper),
                "publish",
                "--run-dir",
                str(run_dir),
                "--run-id",
                "interrupted-run",
                "--train-id",
                "train_run_0001",
                "--staging",
                str(staging),
                "--current-link",
                str(current),
                "--current-target",
                "train_run_0001_data",
                "--record",
                str(record),
                "--move",
                str(staging / "first"),
                str(first_destination),
                "--move",
                str(staging / "second"),
                str(second_destination),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(published.returncode, 86)
        self.assertTrue(first_destination.is_file())
        self.assertTrue(second_destination.is_file())
        self.assertTrue((staging / "transaction.json").is_file())
        self.assertEqual(os.readlink(current), "prior")

        recovered = subprocess.run(
            [
                sys.executable,
                str(helper),
                "recover",
                "--run-dir",
                str(run_dir),
            ],
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(recovered.returncode, 0, recovered.stderr)
        self.assertFalse(first_destination.exists())
        self.assertFalse(second_destination.exists())
        self.assertFalse(staging.exists())
        self.assertEqual(os.readlink(current), "prior")

    def test_required_evaluator_preflight_gates_training_and_stale_inputs(self):
        self.ctl("init-run", "run_eval_gate")
        run_dir = self.root / "runs" / "run_eval_gate"
        (run_dir / "workspace/train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        (run_dir / "data/train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )
        evaluator = run_dir / "references/evaluator"
        evaluator.mkdir()
        eval_script = evaluator / "eval.sh"
        eval_script.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        (evaluator / "preflight.sh").write_text(
            """#!/usr/bin/env bash
set -euo pipefail
printf '{"runner":true}\\n' >"$POSTTRAIN_EVAL_PREFLIGHT_REPORT"
""",
            encoding="utf-8",
        )
        config_path = run_dir / "task_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["evaluation"] = {
            "script": "/run/references/evaluator/eval.sh",
            "preflight_script": "/run/references/evaluator/preflight.sh",
            "require_preflight_before_training": True,
        }
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")

        command = (
            "train-run",
            "run_eval_gate",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
        )
        rejected = self.ctl(*command, check=False)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("evaluation_preflight_missing", rejected.stderr)
        self.assertFalse(self.srun_args.exists())
        self.assertFalse((run_dir / "provenance/train_runs/train_run_0001").exists())

        preflight = self.ctl("eval-preflight", "run_eval_gate")
        self.assertIn("EVAL PREFLIGHT READY", preflight.stdout)
        self.write_valid_experiment_intent(run_dir)
        self.ctl(*command)
        evidence = json.loads(
            (run_dir / "provenance/run_evidence.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            evidence["observed_facts"]["evaluation_readiness"]["status"], "ready"
        )

        eval_script.write_text("#!/usr/bin/env bash\nexit 2\n", encoding="utf-8")
        stale = self.ctl(*command, check=False)
        self.assertNotEqual(stale.returncode, 0)
        self.assertIn("attestation_stale", stale.stderr)
        self.assertFalse((run_dir / "provenance/train_runs/train_run_0002").exists())

    def test_eval_preflight_invalidates_readiness_when_recorded_base_model_is_missing(self):
        self.ctl("init-run", "run_eval_missing_base")
        run_dir = self.root / "runs" / "run_eval_missing_base"
        evaluator = run_dir / "references/evaluator"
        evaluator.mkdir()
        (evaluator / "eval.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        (evaluator / "preflight.sh").write_text(
            """#!/usr/bin/env bash
set -euo pipefail
printf '{"runner":true}\\n' >"$POSTTRAIN_EVAL_PREFLIGHT_REPORT"
""",
            encoding="utf-8",
        )
        config_path = run_dir / "task_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["evaluation"] = {
            "script": "/run/references/evaluator/eval.sh",
            "preflight_script": "/run/references/evaluator/preflight.sh",
            "require_preflight_before_training": True,
        }
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")

        ready = self.ctl("eval-preflight", "run_eval_missing_base")
        self.assertIn("EVAL PREFLIGHT READY", ready.stdout)
        readiness = run_dir / "provenance/evaluation_preflight.json"
        self.assertTrue(readiness.is_file())

        (self.model_root / "base-model").rename(
            self.model_root / "base-model.removed"
        )
        rejected = self.ctl(
            "eval-preflight", "run_eval_missing_base", check=False
        )

        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("configured base model does not exist", rejected.stderr)
        self.assertFalse(readiness.exists())

    def test_train_run_recovers_only_validated_postsave_sigbus(self):
        self.ctl("init-run", "run_postsave_sigbus")
        run_dir = self.root / "runs" / "run_postsave_sigbus"
        (run_dir / "workspace/train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        self.write_valid_experiment_intent(run_dir)
        (run_dir / "data/train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )
        self.env["FAKE_SINGULARITY_POSTSAVE_SIGBUS"] = "1"

        result = self.ctl(
            "train-run",
            "run_postsave_sigbus",
            "--env",
            "base",
            "--gpus",
            "2",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("Completion status: validated_postsave_sigbus", result.stdout)

        provenance = run_dir / "provenance/train_runs/train_run_0001"
        manifest = json.loads(
            (provenance / "train_run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["exit_code"], 1)
        self.assertEqual(manifest["effective_exit_code"], 0)
        self.assertEqual(manifest["completion_status"], "validated_postsave_sigbus")
        self.assertEqual(manifest["postsave_recovery"], "postsave_recovery.json")
        recovery = json.loads(
            (provenance / "postsave_recovery.json").read_text(encoding="utf-8")
        )
        self.assertEqual(recovery["checkpoint_subpath"], "model")
        self.assertEqual(recovery["global_step"], recovery["max_steps"])

        submitted = self.ctl(
            "submit-ckpt",
            "run_postsave_sigbus",
            "--path",
            "/run/checkpoints/train_run_0001/model",
        )
        self.assertIn("Submitted checkpoint", submitted.stdout)

    def test_train_run_does_not_recover_unvalidated_nonzero_exit(self):
        self.ctl("init-run", "run_failed_train")
        run_dir = self.root / "runs" / "run_failed_train"
        (run_dir / "workspace/train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        self.write_valid_experiment_intent(run_dir)
        (run_dir / "data/train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )
        self.env["FAKE_SINGULARITY_EXIT"] = "1"

        result = self.ctl(
            "train-run",
            "run_failed_train",
            "--env",
            "base",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
            check=False,
        )
        self.assertEqual(result.returncode, 1)
        provenance = run_dir / "provenance/train_runs/train_run_0001"
        manifest = json.loads(
            (provenance / "train_run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["completion_status"], "failed")
        self.assertEqual(manifest["effective_exit_code"], 1)
        self.assertFalse((provenance / "postsave_recovery.json").exists())

    def test_agent_shell_refuses_unreachable_loopback_proxy(self):
        self.ctl("init-run", "run_dead_proxy")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as dead_proxy:
            dead_proxy.bind(("127.0.0.1", 0))
            proxy_port = dead_proxy.getsockname()[1]
            self.env["NETWORK_PROXY_URL"] = f"http://127.0.0.1:{proxy_port}"

            result = self.ctl(
                "agent-shell",
                "run_dead_proxy",
                "--",
                "true",
                check=False,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "configured local network proxy is not listening",
            result.stderr,
        )
        self.assertFalse(self.singularity_args.exists())

    def test_agent_shell_refuses_listening_proxy_with_dead_connect_upstream(self):
        self.ctl("init-run", "run_dead_connect_proxy")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as proxy:
            proxy.bind(("127.0.0.1", 0))
            proxy.listen(2)
            proxy.settimeout(5)
            proxy_port = proxy.getsockname()[1]
            self.env["NETWORK_PROXY_CHECK_HOST"] = "api.example.test"
            requests = []

            def reject_connect():
                # The first connection only checks that the proxy is listening.
                for _ in range(2):
                    connection, _ = proxy.accept()
                    with connection:
                        request = connection.recv(4096)
                        if request:
                            requests.append(request)
                            connection.sendall(
                                b"HTTP/1.1 502 Bad Gateway\r\n"
                                b"Connection: close\r\n\r\n"
                            )

            server = threading.Thread(target=reject_connect)
            server.start()
            self.env["NETWORK_PROXY_URL"] = f"http://127.0.0.1:{proxy_port}"
            result = self.ctl(
                "agent-shell",
                "run_dead_connect_proxy",
                "--",
                "true",
                check=False,
            )
            server.join(timeout=3)

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(requests), 1)
        self.assertTrue(requests[0].startswith(b"CONNECT api.example.test:443 "))
        self.assertIn("502 Bad Gateway", result.stderr)
        self.assertIn("cannot establish CONNECT tunnel", result.stderr)
        self.assertFalse(self.singularity_args.exists())

    def test_agent_shell_only_requires_agent_api_connect_from_shared_proxy(self, expected_host=""):
        self.ctl("init-run", "run_api_only_connect_proxy")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as proxy:
            proxy.bind(("127.0.0.1", 0))
            proxy.listen(2)
            proxy.settimeout(5)
            proxy_port = proxy.getsockname()[1]
            expected_conns = 2 if expected_host else 1

            def allow_listener_probe_and_agent_api_connect():
                for _ in range(expected_conns):
                    connection, _ = proxy.accept()
                    with connection:
                        request = connection.recv(4096)
                        if expected_host and request:
                            self.assertIn(f"CONNECT {expected_host}:443".encode(), request)
                            connection.sendall(
                                b"HTTP/1.1 200 Connection Established\r\n"
                                b"Connection: close\r\n\r\n"
                            )

            server = threading.Thread(
                target=allow_listener_probe_and_agent_api_connect
            )
            server.start()
            self.env["NETWORK_PROXY_URL"] = f"http://127.0.0.1:{proxy_port}"
            result = self.ctl(
                "agent-shell",
                "run_api_only_connect_proxy",
                "--",
                "true",
                check=False,
            )
            server.join(timeout=5)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.singularity_args.exists())

    def test_agent_shell_checks_chatgpt_proxy_target_when_configured(self):
        self.env["NETWORK_PROXY_CHECK_HOST"] = "chatgpt.com"
        self.env["NETWORK_PROXY_CHECK_TIMEOUT_SECONDS"] = "20"
        self.test_agent_shell_only_requires_agent_api_connect_from_shared_proxy("chatgpt.com")

    def test_machine_config_loads_explicit_local_overrides(self):
        local_config = self.root / "machine-test.sh"
        local_config.write_text('GPU_TYPE="test-gpu-override"\nNETWORK_PROXY_URL="http://127.0.0.1:18080"\n')
        env = os.environ.copy()
        env.update(
            {
                "POSTTRAIN_CONFIG": str(local_config),
                "NETWORK_PROXY_URL": "http://127.0.0.1:17991",
                "CODEX_NETWORK_PROXY_URL": "http://legacy-codex:9443",
                "CLAUDE_NETWORK_PROXY_URL": "http://legacy-claude:8443",
                "ANTIGRAVITY_NETWORK_PROXY_URL": "http://legacy-agy:7443",
            }
        )
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1/config.sh"; '
                'printf "%s\\n%s\\n" "$GPU_TYPE" "$NETWORK_PROXY_URL"',
                "_",
                str(HARNESS),
            ],
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )

        self.assertEqual(
            result.stdout.splitlines(),
            ["test-gpu-override", "http://127.0.0.1:18080"],
        )

    def test_agent_and_gpu_debug_bind_only_the_configured_base_model(self):
        self.ctl("init-run", "run_model_isolation")
        run_dir = self.root / "runs" / "run_model_isolation"

        self.assertFalse((run_dir / "models").exists())
        model_link = run_dir / "checkpoints" / "base_models" / "base-model"
        self.assertTrue(model_link.is_symlink())
        self.assertEqual(os.readlink(model_link), "/base-models/base-model")
        initial_evidence = json.loads(
            (run_dir / "provenance/run_evidence.json").read_text(encoding="utf-8")
        )
        self.assertEqual(initial_evidence["observed_facts"]["run_id"], "run_model_isolation")
        task_config = json.loads(
            (run_dir / "task_config.json").read_text(encoding="utf-8")
        )
        self.assertFalse(
            task_config["experiment_memory"]["require_intent_before_training"]
        )

        self.ctl("agent-shell", "run_model_isolation", "--", "true")
        agent_args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        selected_bind = f"{self.model_root / 'base-model'}:/base-models/base-model:ro"
        self.assertIn(selected_bind, agent_args)
        self.assertIn(
            f"{self.verl_env}:/legacy/conda/verl-env:ro",
            agent_args,
        )
        self.assertIn(
            f"{self.base_env}:/legacy/conda/base-env:ro",
            agent_args,
        )
        self.assertNotIn(f"{self.model_root}:/base-models:ro", agent_args)
        self.assertFalse(any("other-model" in arg for arg in agent_args))
        self.assertFalse(any(":/models:" in arg for arg in agent_args))
        agent_command = "\n".join(agent_args)
        self.assertIn(
            "export PYTHONPATH=\"/run/workspace:/run/env_source/verl:"
            "/run/env_source/LLaMA-Factory/src:${PYTHONPATH:-}\"",
            agent_command,
        )
        self.assertIn("export http_proxy=http://proxy.test:3128", agent_command)
        self.assertIn("export ALL_PROXY=http://proxy.test:3128", agent_command)

        self.ctl(
            "agent-shell",
            "run_model_isolation",
            "--",
            "python",
            "-c",
            "print('argument boundary')",
        )
        quoted_args = "\n".join(
            json.loads(self.singularity_args.read_text(encoding="utf-8"))
        )
        self.assertIn(r"print\(\'argument\ boundary\'\)", quoted_args)

        self.ctl(
            "gpu-debug",
            "run_model_isolation",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
        )
        debug_args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        debug_command = debug_args[-1]
        self.assertIn(
            "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY",
            debug_command,
        )
        self.assertNotIn("export http_proxy=", debug_command)
        self.assertNotIn("export HTTPS_PROXY=", debug_command)
        self.assertIn(selected_bind, debug_args)
        self.assertIn(
            f"{run_dir / 'checkpoints'}:/checkpoints:ro",
            debug_args,
        )
        self.assertIn(
            f"{self.verl_env}:/legacy/conda/verl-env:ro",
            debug_args,
        )
        self.assertNotIn(f"{self.model_root}:/base-models:ro", debug_args)
        self.assertFalse(any("other-model" in arg for arg in debug_args))
        self.assertFalse(any(":/models:" in arg for arg in debug_args))
        debug_srun_args = json.loads(self.srun_args.read_text(encoding="utf-8"))
        self.assertTrue(
            any(arg.startswith("--job-name=pt_run_model_isolation_") for arg in debug_srun_args)
        )

    def test_operator_gpu_debug_does_not_charge_agent_quota(self):
        self.ctl("init-run", "run_operator_eval")

        self.ctl(
            "operator-gpu-debug",
            "run_operator_eval",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
        )

        quota = json.loads(
            self.ctl("quota", "run_operator_eval", "--json").stdout
        )
        self.assertEqual(quota["active"], [])
        self.assertEqual(quota["finalized_records"], 0)

        record = json.loads(
            (self.root / "runs" / "run_operator_eval" / "provenance" / "gpu_debug_runs.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[-1]
        )
        self.assertEqual(record["quota_scope"], "operator")
        self.assertEqual(record["quota_lease"], "")

    def test_import_prior_evidence_keeps_host_facts_separate_from_report(self):
        self.ctl("init-run", "source_run")
        self.ctl("init-run", "target_run")
        source = self.root / "runs" / "source_run"
        target = self.root / "runs" / "target_run"
        (source / "outputs" / "candidate").mkdir(parents=True)
        (source / "outputs" / "candidate" / "summary.json").write_text(
            json.dumps({"complete": True, "primary_score": 0.42}) + "\n",
            encoding="utf-8",
        )
        (source / "outputs" / "run_report.json").write_text(
            json.dumps(
                {
                    "observed_facts": {"primary_score": 999},
                    "diagnoses_and_inferences": [
                        "targeted data probably caused the gain"
                    ],
                    "untested_recommendations": [
                        "try a smaller learning rate next"
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = self.ctl(
            "import-prior-evidence",
            "target_run",
            "source_run",
        )
        self.assertIn("source_run -> target_run", result.stdout)
        config = json.loads(
            (target / "task_config.json").read_text(encoding="utf-8")
        )
        context = config["prior_run_context"]
        self.assertEqual(context["observed_facts"]["run_id"], "source_run")
        summaries = context["observed_facts"]["evaluation_artifacts"]["artifacts"]
        self.assertEqual(summaries[0]["content"]["primary_score"], 0.42)
        self.assertNotIn("primary_score", context["observed_facts"])
        self.assertEqual(
            context["diagnoses_and_inferences"],
            ["targeted data probably caused the gain"],
        )
        self.assertEqual(
            context["untested_recommendations"],
            ["try a smaller learning rate next"],
        )

    def test_codex_run_leaves_rpc_lifecycle_to_agent_shell_cleanup(self):
        self.ctl("init-run", "run_codex_lifecycle")
        run_dir = self.root / "runs" / "run_codex_lifecycle"
        (run_dir / "workspace" / "task_prompt.md").write_text(
            "# Task\n\nTest the lifecycle.\n", encoding="utf-8"
        )

        self.ctl(
            "codex-run",
            "run_codex_lifecycle",
            "--model",
            "example-codex-model",
            "--reasoning-effort",
            "high",
        )

        scripts = sorted((run_dir / "agent_launch").glob("codex_run_*.sh"))
        self.assertEqual(len(scripts), 1)
        generated = scripts[0].read_text(encoding="utf-8")
        self.assertNotIn('records.active', generated)
        self.assertNotIn('Codex exited while %s GPU operation(s)', generated)
        self.assertNotIn('sleep 15', generated)
        self.assertNotIn('--ephemeral', generated)
        self.assertIn('has_codex_session', generated)
        self.assertIn('root_codex_session', generated)
        self.assertIn('payload.get("thread_source") == "user"', generated)
        self.assertIn('payload.get("source") == "exec"', generated)
        self.assertIn(
            'codex exec resume "${codex_args[@]}" "$root_session_id" -',
            generated,
        )
        self.assertNotIn('codex exec resume --last', generated)
        self.assertIn('-c features.shell_snapshot=false', generated)
        self.assertIn('/run/workspace/operator_intervention.md', generated)
        self.assertIn(
            "Continue the same task from its persisted state. Work autonomously "
            "until the post-training task is complete.",
            generated,
        )
        self.assertIn(
            "successfully submit the final checkpoint before writing your final "
            "response",
            generated,
        )
        self.assertNotIn("until a final checkpoint has been submitted", generated)
        self.assertNotIn("Remaining quota is a ceiling", generated)
        self.assertNotIn("# Active Agent System instructions", generated)
        self.assertGreaterEqual(generated.count("codex_run_prompt_"), 3)
        self.assertIn('codex_args+=(--model example-codex-model)', generated)
        self.assertIn('codex_args+=(-c \'model_reasoning_effort="high"\')', generated)
        self.assertEqual(generated.count('codex exec "${codex_args[@]}" -'), 2)
        protected_prompts = sorted(
            (run_dir / "provenance" / "codex_prompts").glob(
                "codex_run_prompt_*.md"
            )
        )
        self.assertEqual(len(protected_prompts), 1)
        self.assertEqual(
            protected_prompts[0].read_text(encoding="utf-8"),
            "# Task\n\nTest the lifecycle.\n",
        )
        self.assertIn(
            "/run/provenance/codex_prompts/",
            generated,
        )

    def test_codex_run_rejects_prompt_override(self):
        self.ctl("init-run", "run_codex_prompt_override")
        run_dir = self.root / "runs" / "run_codex_prompt_override"
        (run_dir / "workspace/direct_task_prompt.md").write_text(
            "# Alternate Prompt\n", encoding="utf-8"
        )

        result = self.ctl(
            "codex-run",
            "run_codex_prompt_override",
            "--prompt",
            "workspace/direct_task_prompt.md",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown codex-run argument: --prompt", result.stderr)
        self.assertFalse(list((run_dir / "agent_launch").glob("codex_run_*.sh")))
        self.assertFalse(
            list(
                (run_dir / "provenance/codex_prompts").glob(
                    "codex_run_prompt_*.md"
                )
            )
        )

    def test_codex_run_rejects_symlink_component_in_prompt_path(self):
        self.ctl("init-run", "run_codex_prompt_symlink")
        run_dir = self.root / "runs" / "run_codex_prompt_symlink"
        outside = self.root / "outside_prompt"
        outside.mkdir()
        (outside / "task_prompt.md").write_text(
            "# Escaped prompt\n", encoding="utf-8"
        )
        task_prompt = run_dir / "workspace/task_prompt.md"
        task_prompt.unlink(missing_ok=True)
        os.symlink(outside / "task_prompt.md", task_prompt)

        result = self.ctl(
            "codex-run",
            "run_codex_prompt_symlink",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("contains a symbolic link", result.stderr)

    def test_codex_run_detach_starts_tmux_supervisor(self):
        self.env["FAKE_TMUX_READY_MODE"] = "valid"
        run_id = "run_codex_detached_" + ("x" * 80)
        self.ctl("init-run", run_id)
        run_dir = self.root / "runs" / run_id
        (run_dir / "workspace" / "task_prompt.md").write_text(
            "# Task\n\nTest detached execution.\n", encoding="utf-8"
        )

        result = self.ctl(
            "codex-run",
            run_id,
            "--model",
            "example-codex-model",
            "--reasoning-effort",
            "high",
            "--detach",
        )

        tmux_args = json.loads(self.tmux_args.read_text(encoding="utf-8"))
        self.assertEqual(tmux_args[0], "-L")
        self.assertLess(
            len(
                f"/tmp/tmux-{os.getuid()}/{tmux_args[1]}".encode("utf-8")
            ),
            108,
        )
        self.assertEqual(tmux_args[2], "new-session")
        self.assertIn("-d", tmux_args)
        self.assertIn("-s", tmux_args)
        self.assertIn("supervise_codex_run.sh", tmux_args[-1])
        self.assertIn("example-codex-model", tmux_args[-1])
        self.assertIn("high", tmux_args[-1])
        systemd_args = json.loads(
            self.systemd_run_args.read_text(encoding="utf-8")
        )
        self.assertEqual(systemd_args[:3], ["--user", "--scope", "--collect"])
        self.assertRegex(systemd_args[3], r"^--unit=posttrain-tmux-[0-9a-f]{16}$")
        self.assertEqual(systemd_args[4:7], ["--", "tmux", "-L"])
        self.assertIn("Codex supervisor started", result.stdout)
        self.assertTrue((run_dir / "host_control/supervisor/codex.tmux").is_file())
        launch_receipt = json.loads(
            (
                run_dir
                / "provenance/codex_supervisor/launch_receipt.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(launch_receipt["model"], "example-codex-model")
        self.assertEqual(launch_receipt["reasoning_effort"], "high")
        self.assertEqual(tmux_args[1], launch_receipt["tmux_name"])
        self.assertRegex(launch_receipt["launch_token"], r"^[0-9a-f]{32}$")
        self.assertIn(launch_receipt["launch_token"], tmux_args[-1])
        ready = json.loads(
            (run_dir / "provenance/codex_supervisor/ready.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(ready["launch_token"], launch_receipt["launch_token"])
        self.assertEqual(ready["prompt_sha256"], launch_receipt["prompt_sha256"])

    def test_codex_run_detach_rejects_wrong_ready_record(self):
        self.env["FAKE_TMUX_READY_MODE"] = "wrong"
        self.ctl("init-run", "run_codex_wrong_ready")
        run_dir = self.root / "runs" / "run_codex_wrong_ready"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )

        result = self.ctl(
            "codex-run",
            "run_codex_wrong_ready",
            "--model",
            "example-codex-model",
            "--reasoning-effort",
            "high",
            "--detach",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ready record mismatch", result.stderr)
        self.assertFalse(
            (run_dir / "provenance/codex_supervisor/launch_receipt.json").exists()
        )
        self.assertFalse((run_dir / "host_control/supervisor/codex.tmux").exists())

    def test_codex_run_archives_exact_prompt_via_protected_temporary(self):
        self.ctl("init-run", "run_codex_protected_temporary")
        run_dir = self.root / "runs" / "run_codex_protected_temporary"
        prompt_text = "# Task\n\nSENTINEL exact prompt bytes.\n"
        (run_dir / "workspace" / "task_prompt.md").write_text(
            prompt_text, encoding="utf-8"
        )
        mktemp_args = self.root / "mktemp-args.json"
        self.env["FAKE_MKTEMP_ARGS"] = str(mktemp_args)
        self.write_executable(
            "mktemp",
            """#!/usr/bin/env python3
import json
import os
import subprocess
import sys

with open(os.environ["FAKE_MKTEMP_ARGS"], "w", encoding="utf-8") as handle:
    json.dump(sys.argv[1:], handle)
raise SystemExit(subprocess.call(["/usr/bin/mktemp", *sys.argv[1:]]))
""",
        )

        self.ctl("codex-run", "run_codex_protected_temporary")

        args = json.loads(mktemp_args.read_text(encoding="utf-8"))
        self.assertEqual(len(args), 1)
        self.assertTrue(
            args[0].startswith(
                str(run_dir / "provenance/codex_prompts/")
            ),
            args[0],
        )
        self.assertFalse(
            list((run_dir / "tmp").glob(".codex_run_prompt_*.tmp"))
        )
        archived = list(
            (run_dir / "provenance/codex_prompts").glob("codex_run_prompt_*.md")
        )
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_text(encoding="utf-8"), prompt_text)
        self.assertNotIn(
            "Post-training Environment Instructions",
            archived[0].read_text(encoding="utf-8"),
        )

    def test_codex_run_uses_minimal_command_auth_provider_config(self):
        codex_home = self.root / "host-codex-home"
        codex_home.mkdir()
        (codex_home / "config.toml").write_text(
            """model_provider = "fixture_pool"

[model_providers.fixture_pool]
name = "Fixture Pool"
base_url = "https://fixture.invalid/v1"
wire_api = "responses"

[model_providers.fixture_pool.auth]
command = "HOST_CODEX_HOME/read-api-key.sh"

[mcp_servers.must_not_leak]
command = "private-server"
""".replace("HOST_CODEX_HOME", str(codex_home)),
            encoding="utf-8",
        )
        (codex_home / "read-api-key.sh").write_text(
            "#!/bin/sh\ncat \"$HOME/.codex/api.key\"\n",
            encoding="utf-8",
        )
        (codex_home / "read-api-key.sh").chmod(0o700)
        (codex_home / "api.key").write_text(
            "fixture-secret\n", encoding="utf-8"
        )
        (codex_home / "auth.json").write_text(
            '{"auth_mode":"chatgpt","tokens":{"refresh_token":"expired"}}\n',
            encoding="utf-8",
        )
        vendor = self.root / "codex-vendor"
        (vendor / "bin").mkdir(parents=True)
        (vendor / "bin" / "codex").write_text(
            "#!/bin/sh\nexit 0\n", encoding="utf-8"
        )
        (vendor / "bin" / "codex").chmod(0o755)
        self.env.update(
            {
                "ENABLE_CODEX_BIND": "1",
                "CODEX_VENDOR_PATH": str(vendor),
                "CODEX_AUTH_PATH": str(codex_home / "auth.json"),
            }
        )
        self.ctl("init-run", "run_codex_command_auth")
        run_dir = self.root / "runs" / "run_codex_command_auth"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nUse command auth.\n", encoding="utf-8"
        )

        self.ctl(
            "codex-run",
            "run_codex_command_auth",
            "--model",
            "example-codex-model",
            "--reasoning-effort",
            "max",
        )

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        seed = run_dir / "cache/codex_home/provider_seed.toml"
        self.assertTrue(seed.is_file())
        seed_text = seed.read_text(encoding="utf-8")
        self.assertIn("fixture_pool", seed_text)
        self.assertIn("https://fixture.invalid/v1", seed_text)
        self.assertNotIn("must_not_leak", seed_text)
        self.assertNotIn("private-server", seed_text)
        self.assertIn("developer_instructions", seed_text)
        self.assertIn("60-second wait limit does not apply", seed_text)
        self.assertIn("[mcp_servers.clock]", seed_text)
        self.assertIn(
            'args = ["/run/harness/bin/clock_mcp_server.py"]',
            seed_text,
        )
        self.assertIn("tool_timeout_sec = 86410", seed_text)
        self.assertTrue(
            (run_dir / "harness_bin/clock_mcp_server.py").is_file()
        )
        self.assertIn(f"{seed}:/opt/codex-auth/config.toml:ro", args)
        self.assertIn(
            f"{codex_home}/api.key:/opt/codex-auth/api.key:ro",
            args,
        )
        self.assertFalse(any("/auth.json:" in arg for arg in args))
        container_command = args[-1]
        self.assertIn(
            "export https_proxy=http://proxy.test:3128",
            container_command,
        )
        self.assertIn(
            "export ALL_PROXY=http://proxy.test:3128",
            container_command,
        )
        self.assertNotIn("codex-proxy.test", container_command)
        self.assertIn("/run/cache/codex_home/config.toml", container_command)
        self.assertIn(
            "/run/cache/codex_home/read-api-key.sh", container_command
        )
        self.assertIn("/opt/codex-auth/api.key", container_command)
        generated = next((run_dir / "agent_launch").glob("codex_run_*.sh")).read_text(
            encoding="utf-8"
        )
        self.assertIn("POSTTRAIN_CODEX_COMMAND_AUTH", generated)
        self.assertIn("codex_args+=(--ignore-user-config)", generated)

    def test_claude_bearer_mode(self):
        self.env["PT_CLAUDE_AUTH_MODE"] = "bearer"
        self.ctl("init-run", "run_cc_bearer")
        run = self.root / "runs" / "run_cc_bearer"
        (run / "workspace/task_prompt.md").write_text("# Task")
        self.ctl("claude-run", "run_cc_bearer", "--model", "example-model", "--reasoning-effort", "max")
        command = "\n".join(json.loads(self.singularity_args.read_text()))
        self.assertIn("export ANTHROPIC_AUTH_TOKEN=", command)
        self.assertNotIn("export ANTHROPIC_API_KEY=", command)
        self.assertNotIn("OPUS_SECRET_SENTINEL", command)

    def test_claude_run_isolates_runtime_and_generates_exact_session_resume(self):
        self.ctl("init-run", "run_claude_adapter")
        run_dir = self.root / "runs" / "run_claude_adapter"
        prompt_text = "# Task\n\nExercise the Claude adapter.\n"
        (run_dir / "workspace/task_prompt.md").write_text(
            prompt_text, encoding="utf-8"
        )
        session_id = "01234567-89ab-4def-8123-456789abcdef"

        self.ctl(
            "claude-run",
            "run_claude_adapter",
            "--model",
            "example-claude-model",
            "--reasoning-effort",
            "max",
            "--session-id",
            session_id,
        )

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        joined = "\n".join(args)
        self.assertIn(f"{self.claude_binary}:/opt/claude/claude:ro", args)
        self.assertIn(
            f"{self.claude_opus_auth}:/opt/agent-auth/claude.token:ro", args
        )
        self.assertNotIn(str(self.claude_glm_auth), joined)
        self.assertNotIn(str(self.dsh_runtime), joined)
        self.assertIn('CLAUDE_CONFIG_DIR="/run/cache/claude_home"', joined)
        self.assertIn("ANTHROPIC_BASE_URL='https://api.example.invalid'", joined)
        self.assertIn(
            'ANTHROPIC_API_KEY="$(cat \'/opt/agent-auth/claude.token\')"',
            joined,
        )
        self.assertTrue(
            (run_dir / "harness_bin/agent_api_retry.py").is_file()
        )
        self.assertNotIn("ANTHROPIC_AUTH_TOKEN=", joined)
        self.assertNotIn("OPUS_SECRET_SENTINEL", joined)

        scripts = sorted((run_dir / "agent_launch").glob("claude_run_*.sh"))
        self.assertEqual(len(scripts), 1)
        generated = scripts[0].read_text(encoding="utf-8")
        self.assertEqual(
            subprocess.run(["bash", "-n", str(scripts[0])], check=False).returncode,
            0,
        )
        self.assertIn("claude --print", generated)
        self.assertIn("--model example-claude-model", generated)
        self.assertIn("--effort max", generated)
        self.assertIn("--session-id " + session_id, generated)
        self.assertIn("--resume " + session_id, generated)
        self.assertIn("--output-format stream-json", generated)
        self.assertIn("--dangerously-skip-permissions", generated)
        self.assertIn("export BASH_MAX_TIMEOUT_MS=36000000", generated)
        self.assertIn("AGENT_API_RETRY_SECONDS", generated)
        self.assertIn("agent_api_retry.py", generated)
        self.assertIn("sleep \"$AGENT_API_RETRY_SECONDS\"", generated)
        self.assertIn("--resume " + session_id, generated)
        self.assertIn(
            "Continue the same task from its persisted state. Work autonomously "
            "until the post-training task is complete.",
            generated,
        )
        self.assertNotIn("records.active", generated)
        self.assertNotIn("wait_for_gpu_operations", generated)
        self.assertNotIn("sleep 15", generated)
        archived = list(
            (run_dir / "provenance/agent_prompts/claude").glob("*.md")
        )
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_text(encoding="utf-8"), prompt_text)

    def test_claude_runner_retries_transient_api_failure_in_same_session(self):
        self.ctl("init-run", "run_claude_retry")
        run_dir = self.root / "runs" / "run_claude_retry"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise retry behavior.\n", encoding="utf-8"
        )
        session_id = "31234567-89ab-4def-8123-456789abcdef"
        self.ctl(
            "claude-run",
            "run_claude_retry",
            "--model",
            "example-claude-model",
            "--reasoning-effort",
            "max",
            "--session-id",
            session_id,
        )
        generated_path = next((run_dir / "agent_launch").glob("claude_run_*.sh"))
        exec_root = self.root / "runner-root"
        exec_root.mkdir()
        (exec_root / "harness/bin").mkdir(parents=True)
        (exec_root / "workspace").mkdir()
        (exec_root / "provenance/agent_prompts/claude").mkdir(parents=True)
        (exec_root / "harness/bin/agent_api_retry.py").write_bytes(
            (run_dir / "harness_bin/agent_api_retry.py").read_bytes()
        )
        archived = next(
            (run_dir / "provenance/agent_prompts/claude").glob("*.md")
        )
        (exec_root / "provenance/agent_prompts/claude" / archived.name).write_bytes(
            archived.read_bytes()
        )
        calls = self.root / "claude-calls.txt"
        self.write_executable(
            "claude",
            """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$FAKE_CLAUDE_CALLS"
count="$(wc -l < "$FAKE_CLAUDE_CALLS")"
if [ "$count" -eq 1 ]; then
  printf '%s\\n' '{"error_status":500,"error":"server_error"}' >&2
  exit 1
fi
printf '%s\\n' '{"type":"result","subtype":"success"}'
""",
        )
        script = generated_path.read_text(encoding="utf-8").replace(
            "/run", str(exec_root)
        )
        executable = self.root / "runner.sh"
        executable.write_text(script, encoding="utf-8")
        executable.chmod(0o700)
        env = self.env.copy()
        env["FAKE_CLAUDE_CALLS"] = str(calls)
        env["AGENT_API_RETRY_SECONDS"] = "0"
        result = subprocess.run(
            ["bash", str(executable)],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        attempts = calls.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(attempts), 2)
        self.assertIn("--session-id " + session_id, attempts[0])
        self.assertIn("--resume " + session_id, attempts[1])

    def test_claude_runner_resumes_zero_exit_503_beyond_outer_restart_limit(self):
        self.ctl("init-run", "run_claude_retry")
        run_dir = self.root / "runs" / "run_claude_retry"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise retry behavior.\n", encoding="utf-8"
        )
        session_id = "31234567-89ab-4def-8123-456789abcdef"
        self.ctl(
            "claude-run",
            "run_claude_retry",
            "--model",
            "example-claude-model",
            "--reasoning-effort",
            "max",
            "--session-id",
            session_id,
        )
        generated_path = next((run_dir / "agent_launch").glob("claude_run_*.sh"))
        exec_root = self.root / "runner-root"
        exec_root.mkdir()
        (exec_root / "harness/bin").mkdir(parents=True)
        (exec_root / "workspace").mkdir()
        (exec_root / "provenance/agent_prompts/claude").mkdir(parents=True)
        (exec_root / "harness/bin/agent_api_retry.py").write_bytes(
            (run_dir / "harness_bin/agent_api_retry.py").read_bytes()
        )
        archived = next(
            (run_dir / "provenance/agent_prompts/claude").glob("*.md")
        )
        (exec_root / "provenance/agent_prompts/claude" / archived.name).write_bytes(
            archived.read_bytes()
        )
        calls = self.root / "claude-calls.txt"
        self.write_executable(
            "claude",
            """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$FAKE_CLAUDE_CALLS"
count="$(wc -l < "$FAKE_CLAUDE_CALLS")"
if [ "$count" -le 5 ]; then
  printf '%s\\n' '{"type":"result","subtype":"success","is_error":true,"terminal_reason":"api_error","api_error_status":503}' >&2
  exit 0
fi
printf '%s\\n' '{"type":"result","subtype":"success"}'
""",
        )
        script = generated_path.read_text(encoding="utf-8").replace(
            "/run", str(exec_root)
        )
        executable = self.root / "runner.sh"
        executable.write_text(script, encoding="utf-8")
        executable.chmod(0o700)
        env = self.env.copy()
        env["FAKE_CLAUDE_CALLS"] = str(calls)
        env["AGENT_API_RETRY_SECONDS"] = "0"
        result = subprocess.run(
            ["bash", str(executable)],
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        attempts = calls.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(attempts), 6)
        self.assertIn("--session-id " + session_id, attempts[0])
        for attempt in attempts[1:]:
            self.assertIn("--resume " + session_id, attempt)

    def test_claude_runner_zero_exit_permanent_error_returns_failure(self):
        self.ctl("init-run", "run_claude_retry")
        run_dir = self.root / "runs" / "run_claude_retry"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise retry behavior.\n", encoding="utf-8"
        )
        session_id = "31234567-89ab-4def-8123-456789abcdef"
        self.ctl(
            "claude-run",
            "run_claude_retry",
            "--model",
            "example-claude-model",
            "--reasoning-effort",
            "max",
            "--session-id",
            session_id,
        )
        generated_path = next((run_dir / "agent_launch").glob("claude_run_*.sh"))
        exec_root = self.root / "runner-root"
        exec_root.mkdir()
        (exec_root / "harness/bin").mkdir(parents=True)
        (exec_root / "workspace").mkdir()
        (exec_root / "provenance/agent_prompts/claude").mkdir(parents=True)
        (exec_root / "harness/bin/agent_api_retry.py").write_bytes(
            (run_dir / "harness_bin/agent_api_retry.py").read_bytes()
        )
        archived = next(
            (run_dir / "provenance/agent_prompts/claude").glob("*.md")
        )
        (exec_root / "provenance/agent_prompts/claude" / archived.name).write_bytes(
            archived.read_bytes()
        )
        calls = self.root / "claude-calls.txt"
        self.write_executable(
            "claude",
            """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$FAKE_CLAUDE_CALLS"
count="$(wc -l < "$FAKE_CLAUDE_CALLS")"
if [ "$count" -le 5 ]; then
  printf '%s\\n' '{"type":"result","subtype":"success","is_error":true,"terminal_reason":"api_error","api_error_status":401}' >&2
  exit 0
fi
printf '%s\\n' '{"type":"result","subtype":"success"}'
""",
        )
        script = generated_path.read_text(encoding="utf-8").replace(
            "/run", str(exec_root)
        )
        executable = self.root / "runner.sh"
        executable.write_text(script, encoding="utf-8")
        executable.chmod(0o700)
        env = self.env.copy()
        env["FAKE_CLAUDE_CALLS"] = str(calls)
        env["AGENT_API_RETRY_SECONDS"] = "0"
        result = subprocess.run(
            ["bash", str(executable)],
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0, result.stderr)
        attempts = calls.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(attempts), 1)
        self.assertIn("--session-id " + session_id, attempts[0])

    def test_claude_run_supports_alt_flash_model_with_claude_auth(self):
        self.ctl("init-run", "run_claude_alt_flash")
        run_dir = self.root / "runs" / "run_claude_alt_flash"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\\n\\nExercise alternate flash model.\\n", encoding="utf-8"
        )
        session_id = "11234567-89ab-4def-8123-456789abcdef"

        result = self.ctl(
            "claude-run",
            "run_claude_alt_flash",
            "--model",
            "example-claude-alt-flash",
            "--reasoning-effort",
            "max",
            "--session-id",
            session_id,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        joined = "\\n".join(args)
        self.assertIn(
            f"{self.claude_opus_auth}:/opt/agent-auth/claude.token:ro", args
        )
        self.assertNotIn(str(self.claude_glm_auth), joined)
        generated = next(
            (run_dir / "agent_launch").glob("claude_run_*.sh")
        ).read_text(encoding="utf-8")
        self.assertIn("--model example-claude-alt-flash", generated)
        self.assertIn("--resume " + session_id, generated)

    def test_claude_run_supports_alt_model_with_claude_auth(self):
        self.ctl("init-run", "run_claude_alt_model")
        run_dir = self.root / "runs" / "run_claude_alt_model"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\\n\\nExercise alternate model.\\n", encoding="utf-8"
        )
        session_id = "11234567-89ab-4def-8123-456789abcdef"

        result = self.ctl(
            "claude-run",
            "run_claude_alt_model",
            "--model",
            "example-claude-alt-model",
            "--reasoning-effort",
            "max",
            "--session-id",
            session_id,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        joined = "\\n".join(args)
        self.assertIn(
            f"{self.claude_opus_auth}:/opt/agent-auth/claude.token:ro", args
        )
        self.assertNotIn(str(self.claude_glm_auth), joined)
        generated = next(
            (run_dir / "agent_launch").glob("claude_run_*.sh")
        ).read_text(encoding="utf-8")
        self.assertIn("--model example-claude-alt-model", generated)
        self.assertIn("--resume " + session_id, generated)

    def test_claude_run_ignores_legacy_harness_proxy_override(self):
        self.ctl("init-run", "run_claude_proxy")
        run_dir = self.root / "runs" / "run_claude_proxy"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise Claude proxy isolation.\n", encoding="utf-8"
        )

        result = self.ctl(
            "claude-run",
            "run_claude_proxy",
            "--model",
            "example-claude-alt-flash",
            "--reasoning-effort",
            "max",
            "--session-id",
            "31234567-89ab-4def-8123-456789abcdef",
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        joined = "\n".join(
            json.loads(self.singularity_args.read_text(encoding="utf-8"))
        )
        self.assertIn(
            "export https_proxy=http://proxy.test:3128", joined
        )
        self.assertIn(
            "export ALL_PROXY=http://proxy.test:3128", joined
        )
        self.assertNotIn("claude-proxy.test", joined)

    def test_claude_run_does_not_bypass_dead_canonical_proxy(self):
        self.ctl("init-run", "run_claude_shadowed_proxy")
        run_dir = self.root / "runs" / "run_claude_shadowed_proxy"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise runtime proxy readiness.\n", encoding="utf-8"
        )
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as dead_proxy:
            dead_proxy.bind(("127.0.0.1", 0))
            self.env["NETWORK_PROXY_URL"] = (
                f"http://127.0.0.1:{dead_proxy.getsockname()[1]}"
            )
            self.env["CLAUDE_NETWORK_PROXY_URL"] = (
                "http://claude-proxy.test:8443"
            )

            result = self.ctl(
                "claude-run",
                "run_claude_shadowed_proxy",
                "--model",
                "example-claude-alt-flash",
                "--reasoning-effort",
                "max",
                "--session-id",
                "41234567-89ab-4def-8123-456789abcdef",
                check=False,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("configured local network proxy is not listening", result.stderr)
        self.assertFalse(self.singularity_args.exists())

    def test_claude_run_supports_fable_5_max_with_opus_credentials(self):
        self.ctl("init-run", "run_claude_fable")
        run_dir = self.root / "runs" / "run_claude_fable"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise Fable 5.\n", encoding="utf-8"
        )
        session_id = "21234567-89ab-4def-8123-456789abcdef"

        result = self.ctl(
            "claude-run",
            "run_claude_fable",
            "--model",
            "claude-fable-5",
            "--reasoning-effort",
            "max",
            "--session-id",
            session_id,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        joined = "\n".join(args)
        self.assertIn(
            f"{self.claude_opus_auth}:/opt/agent-auth/claude.token:ro", args
        )
        self.assertNotIn(str(self.claude_glm_auth), joined)
        generated = next(
            (run_dir / "agent_launch").glob("claude_run_*.sh")
        ).read_text(encoding="utf-8")
        self.assertIn("--model claude-fable-5", generated)
        self.assertIn("--effort max", generated)
        self.assertIn("--resume " + session_id, generated)

    def test_claude_run_supports_third_party_model_with_claude_auth(self):
        self.ctl("init-run", "run_claude_grok")
        run_dir = self.root / "runs" / "run_claude_grok"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise Grok 4.6.\n", encoding="utf-8"
        )
        session_id = "21234567-89ab-4def-8123-456789abcdef"

        result = self.ctl(
            "claude-run",
            "run_claude_grok",
            "--model",
            "example-grok-model",
            "--reasoning-effort",
            "max",
            "--session-id",
            session_id,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        joined = "\n".join(args)
        self.assertIn(
            f"{self.claude_opus_auth}:/opt/agent-auth/claude.token:ro", args
        )
        self.assertNotIn(str(self.claude_glm_auth), joined)
        generated = next(
            (run_dir / "agent_launch").glob("claude_run_*.sh")
        ).read_text(encoding="utf-8")
        self.assertIn("--model example-grok-model", generated)
        self.assertIn("--effort max", generated)
        self.assertIn("--resume " + session_id, generated)


    def test_grok_run_binds_cli_and_isolates_the_credential(self):
        self.ctl("init-run", "run_grok")
        run_dir = self.root / "runs" / "run_grok"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise the Grok CLI.\n", encoding="utf-8"
        )

        result = self.ctl(
            "grok-run",
            "run_grok",
            "--model",
            "example-grok-model",
            "--reasoning-effort",
            "xhigh",
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        self.assertIn(f"{self.grok_binary}:/opt/grok/grok:ro", args)
        # The site credential is copied into the run, never bound: the CLI
        # deletes auth.json when a refresh is refused.
        self.assertNotIn(str(self.grok_auth), "\n".join(args))
        copied = run_dir / "cache" / "grok_home" / "auth.json"
        self.assertTrue(copied.is_file())
        self.assertEqual(oct(copied.stat().st_mode & 0o777), "0o600")
        self.assertEqual(
            copied.read_text(encoding="utf-8"),
            self.grok_auth.read_text(encoding="utf-8"),
        )

        generated = next((run_dir / "agent_launch").glob("grok_run_*.sh")).read_text(
            encoding="utf-8"
        )
        self.assertIn("--model example-grok-model", generated)
        self.assertIn("--effort xhigh", generated)
        self.assertIn("--always-approve", generated)
        self.assertIn("--output-format streaming-json", generated)
        self.assertIn("--prompt-file", generated)
        self.assertRegex(
            generated,
            r"--session-id [0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-"
            r"[89ab][0-9a-f]{3}-[0-9a-f]{12}",
        )
        self.assertIn("--resume ", generated)

    def test_grok_run_rejects_a_non_uuid_session_id(self):
        self.ctl("init-run", "run_grok_bad_session")
        (self.root / "runs/run_grok_bad_session/workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )
        result = self.ctl(
            "grok-run",
            "run_grok_bad_session",
            "--model",
            "example-grok-model",
            "--session-id",
            "not-a-uuid",
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--session-id must be a lowercase RFC4122 UUID", result.stderr)

    def test_grok_run_reports_a_missing_cli(self):
        self.ctl("init-run", "run_grok_no_cli")
        (self.root / "runs/run_grok_no_cli/workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )
        missing = self.root / "agent-runtimes" / "no-such-grok"
        original = self.env["GROK_CLI_PATH"]
        self.env["GROK_CLI_PATH"] = str(missing)
        try:
            result = self.ctl(
                "grok-run",
                "run_grok_no_cli",
                "--model",
                "example-grok-model",
                check=False,
            )
        finally:
            self.env["GROK_CLI_PATH"] = original
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Grok CLI binary not found", result.stderr)

    def test_grok_run_requires_a_credential(self):
        self.ctl("init-run", "run_grok_no_credential")
        (self.root / "runs/run_grok_no_credential/workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )
        original = self.env.pop("GROK_AUTH_PATH")
        try:
            result = self.ctl(
                "grok-run",
                "run_grok_no_credential",
                "--model",
                "example-grok-model",
                check=False,
            )
        finally:
            self.env["GROK_AUTH_PATH"] = original
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Grok credential must be a regular non-symlink file", result.stderr)

    def test_grok_run_accepts_an_api_key_instead_of_a_subscription(self):
        self.ctl("init-run", "run_grok_api_key")
        run_dir = self.root / "runs" / "run_grok_api_key"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )
        key_file = self.root / "credentials" / "grok.key"
        key_file.write_text("XAI_SECRET_SENTINEL\n", encoding="utf-8")
        key_file.chmod(0o600)

        original_auth = self.env.pop("GROK_AUTH_PATH")
        self.env["GROK_API_KEY_PATH"] = str(key_file)
        try:
            result = self.ctl(
                "grok-run",
                "run_grok_api_key",
                "--model",
                "example-grok-model",
                check=False,
            )
        finally:
            self.env["GROK_AUTH_PATH"] = original_auth
            self.env.pop("GROK_API_KEY_PATH", None)
        self.assertEqual(result.returncode, 0, result.stderr)

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        self.assertIn(f"{key_file}:/opt/agent-auth/grok.key:ro", args)
        # An API key is bound, never copied: the CLI does not own that file.
        self.assertFalse((run_dir / "cache" / "grok_home" / "auth.json").exists())
        joined = "\n".join(args)
        self.assertIn("XAI_API_KEY", joined)

    def test_grok_run_detach_records_an_exact_session(self):
        self.env["FAKE_TMUX_READY_MODE"] = "valid"
        self.ctl("init-run", "run_grok_detached")
        run_dir = self.root / "runs" / "run_grok_detached"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nDetached Grok.\n", encoding="utf-8"
        )

        result = self.ctl(
            "grok-run",
            "run_grok_detached",
            "--model",
            "example-grok-model",
            "--reasoning-effort",
            "xhigh",
            "--detach",
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        receipt = json.loads(
            (run_dir / "provenance" / "grok_supervisor" / "launch_receipt.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(receipt["harness"], "grok")
        self.assertEqual(receipt["recovery_mode"], "exact-session-resume")
        self.assertRegex(
            receipt["session_id"],
            r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
            r"[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
        )

    def wait_for_running_step(self, run_dir, timeout=30.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for path in (run_dir / "provenance" / "gpu_steps").glob("*.json"):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if record.get("state") == "running":
                    return record
            time.sleep(0.05)
        raise AssertionError("no running step record appeared")

    def start_long_gpu_step(self, run_id, seconds=4):
        # The fake runtime ignores the command and sleeps for this many seconds,
        # which is what keeps the step alive long enough to attach to.
        env = dict(self.env)
        env["FAKE_SINGULARITY_SLEEP_SECONDS"] = str(seconds)
        return subprocess.Popen(
            [
                str(CTL),
                "gpu-debug",
                run_id,
                "--gpus",
                "1",
                "--cmd",
                "true",
            ],
            cwd=HARNESS,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def test_train_run_records_a_step_handle(self):
        self.ctl("init-run", "run_train_handle")
        run_dir = self.root / "runs" / "run_train_handle"
        (run_dir / "workspace" / "train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        self.write_valid_experiment_intent(run_dir, hypothesis="step handle")
        (run_dir / "data" / "train.jsonl").write_text(
            json.dumps({"prompt": "training prompt", "response": "answer"}) + "\n",
            encoding="utf-8",
        )

        result = self.ctl(
            "train-run", "run_train_handle", "--env", "verl", "--gpus", "1",
            "--data", "/run/data/train.jsonl", "--script", "train.sh",
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        records = sorted((run_dir / "provenance" / "gpu_steps").glob("*.json"))
        self.assertEqual(len(records), 1, [path.name for path in records])
        record = json.loads(records[0].read_text(encoding="utf-8"))
        self.assertEqual(record["op"], "train-run")
        self.assertEqual(record["train_id"], "train_run_0001")
        self.assertEqual(record["state"], "finished")
        self.assertEqual(record["exit_code"], 0)
        self.assertTrue(
            record["log"].endswith("logs/train_runs/train_run_0001/stdout.log"),
            record["log"],
        )

    def test_gpu_debug_records_a_step_handle(self):
        self.ctl("init-run", "run_step_handle")
        run_dir = self.root / "runs" / "run_step_handle"

        result = self.ctl(
            "gpu-debug", "run_step_handle", "--gpus", "1", "--cmd", "true",
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

        records = sorted((run_dir / "provenance" / "gpu_steps").glob("*.json"))
        self.assertEqual(len(records), 1, [path.name for path in records])
        record = json.loads(records[0].read_text(encoding="utf-8"))
        self.assertEqual(record["op"], "gpu-debug")
        self.assertEqual(record["state"], "finished")
        self.assertEqual(record["exit_code"], 0)
        self.assertGreater(record["elapsed_seconds"], 0)

    def test_interrupted_training_cannot_submit_partial_checkpoint(self):
        self.ctl("init-run", "run_train_interrupted")
        run_dir = self.root / "runs/run_train_interrupted"
        (run_dir / "workspace/train.sh").write_text("#!/usr/bin/env bash\nexit 0\n")
        (run_dir / "data/train.jsonl").write_text('{"prompt":"training prompt","response":"answer"}\n')
        self.write_valid_experiment_intent(run_dir, hypothesis="interrupted training")
        env = dict(self.env, FAKE_SINGULARITY_SLEEP_SECONDS="30")
        process = subprocess.Popen([str(CTL), "train-run", "run_train_interrupted",
            "--env", "verl", "--gpus", "1", "--data", "/run/data/train.jsonl", "--script", "train.sh"],
            cwd=HARNESS, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True)
        try:
            record = self.wait_for_running_step(run_dir)
            train_id = record["train_id"]
            checkpoint = run_dir / "checkpoints" / train_id
            deadline = time.monotonic() + 15
            while not checkpoint.is_dir() and time.monotonic() < deadline:
                time.sleep(.05)
            self.assertTrue(checkpoint.is_dir())
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                leases = list((run_dir / "provenance/gpu_quota_active").glob("*.json"))
                if leases and json.loads(leases[0].read_text()).get("pgid"):
                    break
                time.sleep(.05)
            else:
                self.fail("training never acquired an executing quota lease")
            (checkpoint / "partial.safetensors").write_bytes(b"incomplete training output")
            os.killpg(process.pid, signal.SIGTERM)
            _, error = process.communicate(timeout=20)
            self.assertEqual(process.returncode, 143, error)
            provenance = run_dir / "provenance/train_runs" / train_id
            interruption = json.loads((provenance / "interruption.json").read_text())
            self.assertFalse(interruption["checkpoint_usable"])
            self.assertFalse((provenance / "train_run_manifest.json").exists())
            result = self.ctl("submit-ckpt", "run_train_interrupted", "--path",
                              f"/run/checkpoints/{train_id}", check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(list((run_dir / "provenance/submissions").glob("*.submitted_ckpt_manifest.json")))
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate(timeout=15)

    def test_a_running_step_is_visible_and_can_be_attached(self):
        self.ctl("init-run", "run_step_attach")
        run_dir = self.root / "runs" / "run_step_attach"
        first = self.start_long_gpu_step("run_step_attach")
        try:
            record = self.wait_for_running_step(run_dir)

            status = self.ctl("status", "run_step_attach")
            self.assertIn(f"gpu_step: {record['step_id']} gpu-debug running", status.stdout)

            # The agent's client was cut; the retry must find the step again
            # instead of dying on the run lock.
            attached = self.ctl(
                "gpu-debug", "run_step_attach", "--gpus", "1", "--cmd", "true",
                check=False,
            )
            self.assertEqual(attached.returncode, 0, attached.stderr)
            self.assertIn("is already running", attached.stdout)
            self.assertIn("finished exit=0", attached.stdout)
        finally:
            _, first_stderr = first.communicate(timeout=90)
        self.assertEqual(first.returncode, 0, first_stderr)

        records = list((run_dir / "provenance" / "gpu_steps").glob("*.json"))
        self.assertEqual(len(records), 1, [path.name for path in records])

    def test_no_attach_fails_fast_instead_of_waiting(self):
        self.ctl("init-run", "run_step_no_attach")
        run_dir = self.root / "runs" / "run_step_no_attach"
        first = self.start_long_gpu_step("run_step_no_attach")
        try:
            self.wait_for_running_step(run_dir)
            result = self.ctl(
                "gpu-debug", "run_step_no_attach", "--gpus", "1",
                "--cmd", "true", "--no-attach", check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("another GPU operation is active", result.stderr)
        finally:
            first.communicate(timeout=90)

    def test_different_request_is_not_silently_attached(self):
        self.ctl("init-run", "run_different_request")
        run_dir = self.root / "runs/run_different_request"
        first = self.start_long_gpu_step("run_different_request")
        try:
            record = self.wait_for_running_step(run_dir)
            self.assertTrue(record["request_fingerprint"])
            result = self.ctl("gpu-debug", "run_different_request", "--gpus", "1",
                              "--cmd", "echo another request", check=False)
            self.assertEqual(result.returncode, 75, result.stderr)
            self.assertIn("different step", result.stderr)
        finally:
            first.communicate(timeout=90)

    def test_tau_step_rejects_training_and_debug_with_readable_conflict(self):
        import fcntl
        self.ctl("init-run", "run_tau_conflict")
        run_dir = self.root / "runs/run_tau_conflict"
        (run_dir / "workspace/train.sh").write_text("#!/bin/sh\nexit 0\n")
        (run_dir / "data/train.jsonl").write_text('{"prompt":"training prompt","response":"answer"}\n')
        self.write_valid_experiment_intent(run_dir, hypothesis="Tau conflict")
        lock_file = run_dir / ".locks/gpu-operation.flock"
        lock_file.parent.mkdir(exist_ok=True)
        with lock_file.open("a") as lock_handle:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            subprocess.run(
                [
                    sys.executable,
                    str(HARNESS / "lib/gpu_step_state.py"),
                    "start",
                    "--run-dir",
                    str(run_dir),
                    "--step-id",
                    "tau_conflict_step",
                    "--op",
                    "eval-tau",
                    "--gpus",
                    "1",
                    "--pid",
                    str(os.getpid()),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            try:
                for command in (
                    ["gpu-debug", "run_tau_conflict", "--gpus", "1", "--cmd", "true"],
                    ["train-run", "run_tau_conflict", "--gpus", "1", "--data", "/run/data/train.jsonl", "--script", "train.sh"],
                ):
                    result = subprocess.run([str(CTL), *command], cwd=HARNESS, env=self.env,
                                            text=True, capture_output=True, timeout=15)
                    self.assertEqual(result.returncode, 75, result.stderr)
                    self.assertIn("eval-tau", result.stderr)
                    self.assertIn("different step", result.stderr)
            finally:
                fcntl.flock(lock_handle, fcntl.LOCK_UN)

    def test_run_restores_scheduler_runtime_and_partition(self):
        self.ctl("init-run", "run_frozen_site")
        run_dir = self.root / "runs/run_frozen_site"
        path = run_dir / "provenance/run_config.json"
        config = json.loads(path.read_text())
        config.update(resource_backend="slurm", container_runtime="singularity",
                      scheduler_partition="frozen-partition", site_gres="gpu:a100:1", gpu_type="a100")
        path.chmod(0o600)
        path.write_text(json.dumps(config))
        self.env.update(PT_BACKEND="local", PT_CONTAINER="docker", PT_PARTITION="wrong-partition")
        result = self.ctl("gpu-debug", "run_frozen_site", "--gpus", "1", "--cmd", "true", check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(self.srun_args.read_text())
        self.assertIn("--partition=frozen-partition", argv)
        self.assertIn("--gres=gpu:a100:1", argv)

    def test_dsh_profile_allows_long_max_effort_streams(self):
        import yaml

        profile = yaml.safe_load(
            (
                HARNESS
                / "runtime/dsh/default.patch.yml.example"
            ).read_text(encoding="utf-8")
        )
        deepseek = next(
            item["config"]
            for item in profile
            if item.get("id") == "llm-deepseek"
        )

        self.assertIn("reasoningEffort", deepseek)
        self.assertEqual(deepseek.get("streamIdleTimeoutMs"), 900_000)

    def test_antigravity_run_isolates_runtime_and_model(self):
        self.ctl("init-run", "run_antigravity_adapter")
        run_dir = self.root / "runs" / "run_antigravity_adapter"
        prompt_text = "# Task\n\nExercise the Antigravity adapter.\n"
        (run_dir / "workspace/task_prompt.md").write_text(
            prompt_text, encoding="utf-8"
        )

        self.ctl(
            "antigravity-run",
            "run_antigravity_adapter",
            "--model",
            "example-agy-model",
            "--reasoning-effort",
            "high",
        )

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        joined = "\n".join(args)
        self.assertIn(
            f"{self.antigravity_binary}:/opt/antigravity/agy:ro", args
        )
        self.assertIn(
            f"{self.antigravity_auth}:/opt/agent-auth/gemini.key:ro", args
        )
        self.assertNotIn(str(self.claude_binary), joined)
        self.assertNotIn(str(self.dsh_runtime), joined)
        self.assertIn('HOME="/run/cache/antigravity_home"', joined)
        self.assertIn(
            "GOOGLE_GEMINI_BASE_URL='https://gemini.example.invalid'", joined
        )
        self.assertIn(
            'GEMINI_API_KEY="$(cat \'/opt/agent-auth/gemini.key\')"', joined
        )
        self.assertIn('"modelProvider": "gemini"', joined)
        self.assertIn(
            "export https_proxy=http://proxy.test:3128", joined
        )
        self.assertNotIn("antigravity-proxy.test", joined)
        self.assertNotIn("GEMINI_SECRET_SENTINEL", joined)

        scripts = sorted((run_dir / "agent_launch").glob("antigravity_run_*.sh"))
        self.assertEqual(len(scripts), 1)
        generated = scripts[0].read_text(encoding="utf-8")
        self.assertIn("agy", generated)
        self.assertIn("--model example-agy-model", generated)
        self.assertIn("--effort high", generated)
        self.assertIn("--output-format stream-json", generated)
        self.assertIn("--dangerously-skip-permissions", generated)
        self.assertIn("--print-timeout 10h", generated)
        self.assertIn("antigravity_conversation_id", generated)
        self.assertIn("--conversation", generated)
        self.assertIn("PY_AGY", generated)
        self.assertNotIn("GEMINI_SECRET_SENTINEL", generated)
        archived = list(
            (run_dir / "provenance/agent_prompts/antigravity").glob("*.md")
        )
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0].read_text(encoding="utf-8"), prompt_text)

    def test_antigravity_run_supports_optional_model_prefix(self):
        self.ctl("init-run", "run_antigravity_prefix")
        run_dir = self.root / "runs" / "run_antigravity_prefix"
        (run_dir / "workspace/task_prompt.md").write_text("# Task\nUse tools.\n")
        self.env["ANTIGRAVITY_MODEL_PREFIX"] = "gemini-api://"
        self.ctl("antigravity-run", "run_antigravity_prefix",
                 "--model", "example-model", "--reasoning-effort", "high")
        script = next((run_dir / "agent_launch").glob("antigravity_run_*.sh")).read_text()
        self.assertIn("--model gemini-api://example-model", script)
        self.assertIn("--effort high", script)

    def test_antigravity_wrapper_exits_when_updater_inherits_stdout(self):
        self.ctl("init-run", "run_antigravity_updater")
        run_dir = self.root / "runs" / "run_antigravity_updater"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise updater lifecycle handling.\n",
            encoding="utf-8",
        )
        self.ctl(
            "antigravity-run",
            "run_antigravity_updater",
            "--model",
            "example-agy-model",
            "--reasoning-effort",
            "high",
        )

        self.write_executable(
            "agy",
            """#!/usr/bin/env python3
import subprocess

subprocess.Popen(["sleep", "30"])
print(
    '{"event":"result","result":{"conversation_id":"fixture-conversation","status":"SUCCESS"}}',
    flush=True,
)
""",
        )
        stream_tool = self.root / "validate_gemini_stream.py"
        stream_tool.write_text(
            """#!/usr/bin/env python3
import sys
from pathlib import Path

stream = Path(sys.argv[sys.argv.index("--stream") + 1])
conversation = Path(sys.argv[sys.argv.index("--conversation-output") + 1])
if '"status":"SUCCESS"' not in stream.read_text(encoding="utf-8"):
    raise SystemExit(2)
conversation.write_text("fixture-conversation\\n", encoding="utf-8")
""",
            encoding="utf-8",
        )

        generated_path = next(
            (run_dir / "agent_launch").glob("antigravity_run_*.sh")
        )
        generated = generated_path.read_text(encoding="utf-8")
        archived_prompt = next(
            (run_dir / "provenance/agent_prompts/antigravity").glob("*.md")
        )
        container_prompt = (
            "/run/provenance/agent_prompts/antigravity/"
            + archived_prompt.name
        )
        executable = self.root / "execute_antigravity_wrapper.sh"
        executable.write_text(
            generated.replace(
                "cd /run/workspace",
                f"cd {run_dir / 'workspace'}",
            ).replace(container_prompt, str(archived_prompt)),
            encoding="utf-8",
        )
        executable.chmod(0o755)

        wrapper_env = self.env.copy()
        wrapper_home = self.root / "antigravity-home"
        wrapper_home.mkdir()
        wrapper_env.update(
            {
                "HOME": str(wrapper_home),
                "POSTTRAIN_GEMINI_STREAM_TOOL": str(stream_tool),
            }
        )
        process = subprocess.Popen(
            ["bash", str(executable)],
            env=wrapper_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        timed_out = False
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        stdout, stderr = process.communicate(timeout=5)

        self.assertFalse(
            timed_out,
            "wrapper waited for a background updater that inherited stdout",
        )
        self.assertEqual(process.returncode, 0, stderr)
        self.assertIn('"status":"SUCCESS"', stdout)
        self.assertEqual(
            (wrapper_home / "antigravity_conversation_id").read_text(
                encoding="utf-8"
            ),
            "fixture-conversation\n",
        )

    def test_dsh_run_isolates_runtime_and_pins_pro_max_fresh_recovery(self):
        self.ctl("init-run", "run_dsh_adapter")
        run_dir = self.root / "runs" / "run_dsh_adapter"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n\nExercise DSH.\n", encoding="utf-8"
        )

        self.ctl(
            "dsh-run",
            "run_dsh_adapter",
            "--model",
            "example-dsh-model",
            "--reasoning-effort",
            "max",
        )

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        joined = "\n".join(args)
        self.assertIn(f"{self.dsh_node}:/opt/dsh-node/node:ro", args)
        self.assertIn(f"{self.dsh_runtime}:/opt/dsh:ro", args)
        self.assertIn(f"{self.dsh_auth}:/opt/agent-auth/dsh.token:ro", args)
        self.assertNotIn(str(self.claude_binary), joined)
        self.assertIn('DSH_HOME="/run/cache/dsh_home"', joined)
        self.assertIn("DEEPSEEK_BASE_URL='https://api.example.invalid/v1'", joined)
        self.assertIn("DSH_PERMISSION_MODE=danger-full-access", joined)
        self.assertIn("DSH_TELEMETRY_DISABLED=1", joined)
        self.assertIn("NODE_USE_ENV_PROXY=1", joined)
        self.assertIn("export https_proxy=http://proxy.test:3128", joined)
        self.assertNotIn("claude-proxy.test", joined)
        self.assertNotIn("codex-proxy.test", joined)
        self.assertNotIn("antigravity-proxy.test", joined)
        self.assertIn(
            'DEEPSEEK_API_KEY="$(cat \'/opt/agent-auth/dsh.token\')"', joined
        )
        self.assertNotIn("DEEPSEEK_SECRET_SENTINEL", joined)

        scripts = sorted((run_dir / "agent_launch").glob("dsh_run_*.sh"))
        self.assertEqual(len(scripts), 1)
        generated = scripts[0].read_text(encoding="utf-8")
        self.assertIn("dsh --profile headless --patch", generated)
        self.assertIn("default.patch.yml", generated)
        self.assertNotIn("--resume", generated)
        self.assertNotIn("records.active", generated)
        self.assertNotIn("wait_for_gpu_operations", generated)
        self.assertNotIn("sleep 15", generated)

        self.ctl(
            "dsh-run",
            "run_dsh_adapter",
            "--model",
            "example-dsh-model",
            "--reasoning-effort",
            "max",
            "--resume",
        )
        recovery_scripts = sorted((run_dir / "agent_launch").glob("dsh_run_*.sh"))
        self.assertEqual(len(recovery_scripts), 2)
        recovery = recovery_scripts[-1].read_text(encoding="utf-8")
        self.assertIn("Fresh DSH recovery", recovery)
        self.assertNotIn("--resume", recovery)

    def test_external_agent_launchers_do_not_prescreen_models(self):
        """The endpoint decides which models exist; the harness must not."""
        source = (
            __import__("pathlib").Path(__file__).resolve().parents[1]
            / "bin/posttrainctl"
        ).read_text()
        for rejection in (
            "unsupported Claude model",
            "unsupported Antigravity model",
            "unsupported DSH model",
            "claude-run requires --reasoning-effort max",
            "antigravity-run requires --reasoning-effort high",
            "dsh-run requires --reasoning-effort max",
        ):
            with self.subTest(rejection=rejection):
                self.assertNotIn(rejection, source)

    def test_external_agent_detach_records_identity_without_secret(self):
        self.env["FAKE_TMUX_READY_MODE"] = "valid"
        cases = (
            ("claude", "example-claude-model", "max", "exact-session-resume"),
            ("dsh", "example-dsh-model", "max", "fresh-session-recovery"),
            (
                "antigravity",
                "example-agy-model",
                "high",
                "exact-conversation-resume",
            ),
        )
        for harness, model, effort, recovery_mode in cases:
            with self.subTest(harness=harness):
                run_id = f"run_{harness}_detached_" + ("x" * 80)
                self.ctl("init-run", run_id)
                run_dir = self.root / "runs" / run_id
                (run_dir / "workspace/task_prompt.md").write_text(
                    f"# Task\n\nDetached {harness}.\n", encoding="utf-8"
                )

                self.ctl(
                    f"{harness}-run",
                    run_id,
                    "--model",
                    model,
                    "--reasoning-effort",
                    effort,
                    "--detach",
                )

                tmux_args = json.loads(self.tmux_args.read_text(encoding="utf-8"))
                self.assertIn("supervise_external_agent_run.sh", tmux_args[-1])
                self.assertIn(harness, tmux_args[-1])
                self.assertLess(
                    len(
                        f"/tmp/tmux-{os.getuid()}/{tmux_args[1]}".encode("utf-8")
                    ),
                    108,
                )
                self.assertIn(model, tmux_args[-1])
                receipt_path = (
                    run_dir
                    / "provenance"
                    / f"{harness}_supervisor"
                    / "launch_receipt.json"
                )
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                self.assertEqual(tmux_args[:2], ["-L", receipt["tmux_name"]])
                self.assertEqual(tmux_args[2], "new-session")
                self.assertEqual(receipt["harness"], harness)
                self.assertEqual(receipt["model"], model)
                self.assertEqual(receipt["reasoning_effort"], effort)
                self.assertEqual(receipt["recovery_mode"], recovery_mode)
                self.assertRegex(receipt["launch_token"], r"^[0-9a-f]{32}$")
                serialized = json.dumps(receipt)
                self.assertNotIn("OPUS_SECRET_SENTINEL", serialized)
                self.assertNotIn("GLM_SECRET_SENTINEL", serialized)
                self.assertNotIn("DEEPSEEK_SECRET_SENTINEL", serialized)
                self.assertNotIn("GEMINI_SECRET_SENTINEL", serialized)
                self.stop_fake_tmux()

    def test_external_agent_detach_rejects_wrong_ready_record(self):
        self.env["FAKE_TMUX_READY_MODE"] = "wrong"
        self.ctl("init-run", "run_claude_wrong_ready")
        run_dir = self.root / "runs" / "run_claude_wrong_ready"
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )

        result = self.ctl(
            "claude-run",
            "run_claude_wrong_ready",
            "--model",
            "example-claude-model",
            "--reasoning-effort",
            "max",
            "--detach",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ready record mismatch", result.stderr)
        self.assertFalse(
            (
                run_dir
                / "provenance/claude_supervisor/launch_receipt.json"
            ).exists()
        )
        self.assertFalse((run_dir / "host_control/supervisor/claude.tmux").exists())

    def test_cancel_request_routes_to_live_broker_without_durable_stop(self):
        run_id = "run_cancel_request"
        request_id = "gpu-request-1"
        self.ctl("init-run", run_id)
        run_dir = self.root / "runs" / run_id
        rpc_root = run_dir / "rpc"
        for name in ("requests", "responses", "processing", "processed"):
            (rpc_root / name).mkdir(parents=True, exist_ok=True)

        target_ready = self.root / "cancel-target.ready"
        self.env["FAKE_CANCEL_TARGET_READY"] = str(target_ready)
        target = self.fake_bin / "cancel-target"
        target.write_text(
            "#!/usr/bin/env bash\n"
            "trap 'exit 130' INT TERM\n"
            "printf 'ready\\n' >\"$FAKE_CANCEL_TARGET_READY\"\n"
            "while :; do sleep 0.1; done\n",
            encoding="utf-8",
        )
        target.chmod(0o755)
        ready_file = rpc_root / "broker.ready.json"
        broker = subprocess.Popen(
            [
                sys.executable,
                str(HARNESS / "lib/rpc_broker.py"),
                "--harness-ctl",
                str(target),
                "--project-root",
                str(self.root),
                "--run-id",
                run_id,
                "--command-profile",
                "full",
                "--request-dir",
                str(rpc_root / "requests"),
                "--response-dir",
                str(rpc_root / "responses"),
                "--processing-dir",
                str(rpc_root / "processing"),
                "--processed-dir",
                str(rpc_root / "processed"),
                "--parent-pid",
                str(os.getpid()),
                "--ready-file",
                str(ready_file),
            ],
            cwd=HARNESS,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            deadline = time.monotonic() + 5
            while not ready_file.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(ready_file.exists(), "broker did not become ready")
            request = {
                "id": request_id,
                "argv": ["gpu-debug", run_id, "--gpus", "1", "--cmd", "true"],
            }
            (rpc_root / "requests" / f"{request_id}.json").write_text(
                json.dumps(request) + "\n", encoding="utf-8"
            )
            deadline = time.monotonic() + 5
            while not target_ready.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(target_ready.exists(), "GPU request did not start")

            result = self.ctl(
                "cancel", run_id, "--request-id", request_id, check=False
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"cancelled request {request_id}", result.stdout)
            self.assertFalse(
                (run_dir / "provenance/operator_cancellation.json").exists()
            )
            self.assertFalse(
                (run_dir / "workspace/operator_intervention.md").exists()
            )
        finally:
            broker.terminate()
            try:
                broker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                broker.kill()
                broker.wait(timeout=5)

    def test_cancel_run_is_durable_and_cleans_owned_runtime_state(self):
        run_id = "run_cancel_all"
        self.env["FAKE_TMUX_READY_MODE"] = "valid"
        self.ctl("init-run", run_id)
        run_dir = self.root / "runs" / run_id
        (run_dir / "workspace/task_prompt.md").write_text(
            "# Task\n", encoding="utf-8"
        )
        self.ctl(
            "codex-run",
            run_id,
            "--model",
            "example-codex-model",
            "--reasoning-effort",
            "high",
            "--detach",
        )

        unrelated = subprocess.Popen(
            ["sleep", "30"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        (run_dir / "host_control/supervisor/dsh.pid").write_text(
            f"{unrelated.pid}\n", encoding="utf-8"
        )
        lease_id = "cancel-lease"
        active_dir = run_dir / "provenance/gpu_quota_active"
        active_dir.mkdir(parents=True, exist_ok=True)
        (active_dir / f"{lease_id}.json").write_text(
            json.dumps(
                {
                    "lease_id": lease_id,
                    "op": "gpu-debug",
                    "gpus": 1,
                    "pid": 999999999,
                    "start_epoch": time.time() - 1,
                    "start_time": "fixture",
                    "timeout_seconds": 60,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.env["FAKE_SQUEUE_STEPS"] = (
            f"123.7|pt_{run_id}_9876\n"
            "123.8|pt_another_run_1234\n"
        )

        try:
            result = self.ctl("cancel", run_id, check=False)

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"Cancelled run: {run_id}", result.stdout)
            self.assertIsNone(
                unrelated.poll(), "cancel killed a PID not owned by the run"
            )
            self.assertFalse(self.tmux_state.exists())
            marker = json.loads(
                (run_dir / "provenance/operator_cancellation.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(marker["run_id"], run_id)
            self.assertEqual(marker["reason"], "operator_cancel")
            intervention = (
                run_dir / "workspace/operator_intervention.md"
            ).read_text(encoding="utf-8")
            self.assertTrue(intervention.startswith("# Operator cancellation\n"))
            # A run on a self-allocating site has no single allocation whose
            # steps could be scancelled: cancel cleans up what it owns here and
            # does not guess at Slurm steps.
            self.assertFalse(self.scancel_args.exists())
            quota = json.loads(
                subprocess.run(
                    [
                        sys.executable,
                        str(HARNESS / "lib/gpu_quota.py"),
                        "summary",
                        "--run-dir",
                        str(run_dir),
                        "--json",
                    ],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True,
                ).stdout
            )
            self.assertEqual(quota["active"], [])
            ledger = [
                json.loads(line)
                for line in (
                    run_dir / "provenance/gpu_quota_ledger.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(ledger[-1]["lease_id"], lease_id)
            self.assertEqual(ledger[-1]["exit_code"], 130)

            second = self.ctl("cancel", run_id)
            self.assertIn("already cancelled", second.stdout)
            blocked = self.ctl("status", run_id, check=False)
            self.assertEqual(blocked.returncode, 125)
            self.assertIn("OPERATOR CANCELLED THIS RUN", blocked.stderr)
        finally:
            if unrelated.poll() is None:
                os.killpg(unrelated.pid, signal.SIGKILL)
            unrelated.wait(timeout=5)

    def test_gpu_operations_restore_the_complete_execution_config_from_init(self):
        self.ctl("init-run", "run_execution_config")
        wrong_root = self.root / "wrong-model-root"
        wrong_root.mkdir()
        self.env.update(
            {
                "IMAGE_PATH": str(self.root / "missing-image.sif"),
                "BASE_MODEL_ROOT": str(wrong_root),
                "DEFAULT_BASE_MODEL": "wrong-model",
                "VERL_CONDA_ENV_PATH": str(self.root / "missing-verl-env"),
                "VERL_SRC_PATH": str(self.root / "missing-verl-source"),
            }
        )

        result = self.ctl(
            "gpu-debug",
            "run_execution_config",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        self.assertIn(str(self.image), args)
        rendered = " ".join(args)
        self.assertIn(str(self.model_root / "base-model"), rendered)
        self.assertIn(str(self.verl_env), rendered)
        self.assertNotIn(str(wrong_root), rendered)

    def test_agent_shell_restores_the_execution_config_recorded_at_init(self):
        self.ctl("init-run", "run_agent_execution_config")
        self.env.update(
            {
                "IMAGE_PATH": str(self.root / "missing-agent-image.sif"),
                "BASE_MODEL_ROOT": str(self.root / "missing-agent-models"),
                "DEFAULT_BASE_MODEL": "wrong-agent-model",
            }
        )

        result = self.ctl(
            "agent-shell",
            "run_agent_execution_config",
            "--",
            "true",
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        self.assertIn(str(self.image), args)
        self.assertIn(
            str(self.model_root / "base-model"),
            " ".join(args),
        )

    def test_run_config_names_the_backend_and_runtime_it_was_initialised_for(self):
        """A record has to say how to run it, not just where its files are."""
        self.ctl("init-run", "run_backend_record")
        config = json.loads(
            (
                self.root / "runs/run_backend_record/provenance/run_config.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(config["resource_backend"], "slurm")
        self.assertEqual(config["container_runtime"], "singularity")
        self.assertEqual(config["scheduler_partition"], "testpart")
        self.assertNotIn("allocation_job_name", config)

    def test_a_self_allocating_run_does_not_claim_a_allocation(self):
        """A run that asks for its own allocation records no allocation fields."""
        self.env["SITE_BACKEND"] = "slurm"
        self.env["SITE_PARTITION"] = "gpu-a100"
        self.ctl("init-run", "run_slurm_record")
        config = json.loads(
            (
                self.root / "runs/run_slurm_record/provenance/run_config.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(config["resource_backend"], "slurm")
        self.assertEqual(config["scheduler_partition"], "gpu-a100")
        self.assertNotIn("allocation_job_name", config)
        self.assertNotIn("allocation_node", config)
        self.assertNotIn("allocation_gpus", config)

    def test_run_reuses_cpu_and_memory_defaults_recorded_at_init(self):
        self.ctl("init-run", "run_resource_config")
        run_dir = self.root / "runs" / "run_resource_config"
        config = json.loads(
            (run_dir / "provenance/run_config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(config["default_cpus_per_gpu"], 3)
        self.assertEqual(config["default_mem_per_gpu_mb"], 1024)

        self.env.update(
            {
                "DEFAULT_CPUS_PER_GPU": "99",
                "DEFAULT_MEM_PER_GPU_MB": "99999",
            }
        )
        status = self.ctl("status", "run_resource_config").stdout

        self.assertIn("default_cpus_per_gpu: 3", status)
        self.assertIn("default_memory_mb_per_gpu: 1024", status)
        self.assertNotIn("default_cpus_per_gpu: 99", status)

    def test_init_records_explicit_physical_gpu_binding(self):
        self.env.update(
            {
                "PHYSICAL_GPU_NODE": "hn1",
                "PHYSICAL_CUDA_VISIBLE_DEVICES": "6",
                "PHYSICAL_GPU_TRANSPORT": "srun",
            }
        )

        self.ctl("init-run", "run_physical_config")

        config = json.loads(
            (
                self.root
                / "runs/run_physical_config/provenance/run_config.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(config["physical_gpu_node"], "hn1")
        self.assertEqual(config["physical_cuda_visible_devices"], "6")
        self.assertEqual(config["physical_gpu_transport"], "srun")

    def test_init_defaults_physical_gpu_transport_to_allocation_srun(self):
        self.env.update(
            {
                "PHYSICAL_GPU_NODE": "hn1",
                "PHYSICAL_CUDA_VISIBLE_DEVICES": "6",
            }
        )
        self.env.pop("PHYSICAL_GPU_TRANSPORT", None)

        self.ctl("init-run", "run_default_allocation_transport")

        config = json.loads(
            (
                self.root
                / "runs/run_default_allocation_transport/provenance/run_config.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(config["physical_gpu_transport"], "srun")

    def test_init_rejects_explicit_ssh_physical_gpu_transport(self):
        self.env.update(
            {
                "PHYSICAL_GPU_NODE": "hn1",
                "PHYSICAL_CUDA_VISIBLE_DEVICES": "6",
                "PHYSICAL_GPU_TRANSPORT": "ssh",
            }
        )

        result = self.ctl(
            "init-run",
            "run_reject_ssh_transport",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be", result.stderr)
        self.assertIn("local", result.stderr)

    def test_required_gpu_isolation_rejects_init_without_a_physical_device(self):
        self.env["REQUIRE_PHYSICAL_GPU_BINDING"] = "1"

        result = self.ctl(
            "init-run",
            "run_missing_physical_binding",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("physical GPU binding is required", result.stderr)

    def test_required_gpu_isolation_rejects_more_than_one_physical_device(self):
        self.env.update(
            {
                "REQUIRE_PHYSICAL_GPU_BINDING": "1",
                "PHYSICAL_GPU_NODE": "hn1",
                "PHYSICAL_CUDA_VISIBLE_DEVICES": "0,1",
                "PHYSICAL_GPU_TRANSPORT": "srun",
            }
        )

        result = self.ctl(
            "init-run",
            "run_multiple_physical_devices",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exactly one physical GPU", result.stderr)

    def test_required_gpu_isolation_fails_closed_for_an_unbound_legacy_run(self):
        self.ctl("init-run", "run_unbound_legacy")
        config_path = self.root / "runs/run_unbound_legacy/provenance/run_config.json"
        config = json.loads(config_path.read_text())
        config.pop("physical_gpu_isolation_required")  # genuinely predates the frozen flag
        config_path.chmod(0o600)
        config_path.write_text(json.dumps(config))
        self.env["REQUIRE_PHYSICAL_GPU_BINDING"] = "1"

        result = self.ctl(
            "gpu-debug",
            "run_unbound_legacy",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("physical GPU binding is required", result.stderr)
        self.assertFalse(self.singularity_args.exists())

    def test_required_gpu_isolation_uses_a_contained_single_device_container(self):
        device_root = self.root / "fake-dev"
        device_root.mkdir()
        for name in (
            "nvidia0",
            "nvidiactl",
            "nvidia-uvm",
            "nvidia-uvm-tools",
        ):
            (device_root / name).touch()
        (device_root / "nvidia-caps").mkdir()
        self.env.update(
            {
                "REQUIRE_PHYSICAL_GPU_BINDING": "1",
                "PHYSICAL_GPU_NODE": "hn1",
                "PHYSICAL_CUDA_VISIBLE_DEVICES": "0",
                "PHYSICAL_GPU_TRANSPORT": "srun",
                "PHYSICAL_GPU_DEVICE_ROOT": str(device_root),
            }
        )
        self.ctl("init-run", "run_contained_physical_gpu")

        self.ctl(
            "operator-gpu-debug",
            "run_contained_physical_gpu",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
        )

        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        self.assertIn("--contain", args)
        self.assertNotIn("--nv", args)
        bind_values = [
            args[index + 1]
            for index, value in enumerate(args[:-1])
            if value == "--bind"
        ]
        rendered_binds = ",".join(bind_values)
        self.assertIn("/dev/nvidia0", rendered_binds)
        self.assertIn("/dev/nvidiactl", rendered_binds)
        self.assertIn("/dev/nvidia-uvm", rendered_binds)
        self.assertNotIn("/dev/nvidia1", rendered_binds)

    def test_gpu_debug_failure_releases_operation_lock(self):
        """A step that never ran must not leave the operation lock behind."""
        self.ctl("init-run", "run_allocation_failure")
        run_dir = self.root / "runs" / "run_allocation_failure"
        legacy_lock = run_dir / ".locks" / "gpu-operation.lock"
        self.env["FAKE_REQUIRED_SRUN_ARG"] = "--definitely-not-passed"

        failed = self.ctl(
            "gpu-debug",
            "run_allocation_failure",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
            check=False,
        )

        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("missing required srun argument", failed.stderr)
        self.assertFalse(legacy_lock.exists())
        self.assert_gpu_lock_available(run_dir)

        del self.env["FAKE_REQUIRED_SRUN_ARG"]
        retried = self.ctl(
            "gpu-debug",
            "run_allocation_failure",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
        )
        self.assertEqual(retried.returncode, 0)
        self.assertFalse(legacy_lock.exists())
        self.assert_gpu_lock_available(run_dir)

    def test_stale_legacy_gpu_lock_directory_does_not_block_new_mutex(self):
        self.ctl("init-run", "run_stale_legacy_gpu_lock")
        run_dir = self.root / "runs" / "run_stale_legacy_gpu_lock"
        legacy_lock = run_dir / ".locks" / "gpu-operation.lock"
        legacy_lock.mkdir()

        result = self.ctl(
            "gpu-debug",
            "run_stale_legacy_gpu_lock",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
        )

        self.assertEqual(result.returncode, 0)
        self.assertTrue(legacy_lock.is_dir())
        self.assert_gpu_lock_available(run_dir)

    def test_gpu_flock_releases_after_controller_process_group_dies(self):
        self.ctl("init-run", "run_killed_gpu_owner")
        run_dir = self.root / "runs" / "run_killed_gpu_owner"
        lock = run_dir / ".locks" / "gpu-operation.flock"
        self.env["FAKE_SINGULARITY_SLEEP_SECONDS"] = "30"
        process = subprocess.Popen(
            [
                str(CTL),
                "gpu-debug",
                "run_killed_gpu_owner",
                "--env",
                "verl",
                "--gpus",
                "1",
                "--cmd",
                "true",
            ],
            cwd=HARNESS,
            env=self.env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                    self.fail(
                        "GPU command exited before acquiring its flock:\n"
                        f"stdout:\n{stdout}\nstderr:\n{stderr}"
                    )
                # Poll the published handle without competing for the very
                # lock the controller is still trying to acquire.
                records = list((run_dir / "provenance/gpu_steps").glob("*.json"))
                if records and json.loads(records[0].read_text()).get("state") == "running":
                    break
                time.sleep(0.05)
            else:
                self.fail("GPU flock was not acquired")

            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
            self.assert_gpu_lock_eventually_available(run_dir)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            process.communicate()

    def test_physical_gpu_node_lock_survives_controller_exit(self):
        device_root = self.root / "fake-dev"
        device_root.mkdir()
        for name in (
            "nvidia0",
            "nvidiactl",
            "nvidia-uvm",
            "nvidia-uvm-tools",
        ):
            (device_root / name).touch()
        (device_root / "nvidia-caps").mkdir()
        node_lock_dir = self.root / "physical-gpu-node-locks"
        self.env.update(
            {
                "REQUIRE_PHYSICAL_GPU_BINDING": "1",
                "PHYSICAL_GPU_NODE": "hn1",
                "PHYSICAL_CUDA_VISIBLE_DEVICES": "0",
                "PHYSICAL_GPU_TRANSPORT": "srun",
                "PHYSICAL_GPU_DEVICE_ROOT": str(device_root),
                "PHYSICAL_GPU_NODE_LOCK_DIR": str(node_lock_dir),
                "FAKE_SINGULARITY_SLEEP_SECONDS": "30",
            }
        )
        self.ctl("init-run", "run_orphaned_controller")
        process = subprocess.Popen(
            [
                str(CTL),
                "operator-gpu-debug",
                "run_orphaned_controller",
                "--env",
                "verl",
                "--gpus",
                "1",
                "--cmd",
                "true",
            ],
            cwd=HARNESS,
            env=self.env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                    self.fail(
                        "GPU command exited before entering the container:\n"
                        f"stdout:\n{stdout}\nstderr:\n{stderr}"
                    )
                if self.singularity_args.exists():
                    break
                time.sleep(0.05)
            else:
                self.fail("GPU command did not enter the container")

            os.kill(process.pid, signal.SIGKILL)
            process.wait(timeout=5)

            node_lock = node_lock_dir / "physical-gpu-0.flock"
            self.assertTrue(node_lock.is_file())
            held = subprocess.run(
                ["flock", "-n", str(node_lock), "true"],
                capture_output=True,
            )
            self.assertNotEqual(
                held.returncode,
                0,
                "the actual GPU process must retain the node-local device lock",
            )
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.poll() is None:
                process.wait(timeout=5)
            process.communicate()

    def test_physical_train_failure_propagates_to_manifest_and_ledger(self):
        self.ctl("init-run", "run_physical_exit")
        run_dir = self.root / "runs" / "run_physical_exit"
        config_path = run_dir / "provenance" / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update(
            {
                "physical_gpu_node": "hn1",
                "physical_cuda_visible_devices": "0",
            }
        )
        config_path.chmod(0o600)
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")
        config_path.chmod(0o444)
        (run_dir / "workspace/train.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
        )
        self.write_valid_experiment_intent(run_dir)
        (run_dir / "data/train.jsonl").write_text(
            '{"prompt":"p","response":"r"}\n', encoding="utf-8"
        )
        self.write_executable(
            "setsid",
            """#!/usr/bin/env bash
set -u
if [ "$1" = "--wait" ]; then
  shift
  exec /usr/bin/setsid --wait "$@"
fi
/usr/bin/setsid --wait "$@"
exit 0
""",
        )
        self.env["FAKE_SINGULARITY_EXIT"] = "1"

        result = self.ctl(
            "train-run",
            "run_physical_exit",
            "--env",
            "base",
            "--gpus",
            "1",
            "--data",
            "/run/data/train.jsonl",
            "--script",
            "train.sh",
            check=False,
        )

        self.assertEqual(result.returncode, 1)
        provenance = run_dir / "provenance/train_runs/train_run_0001"
        manifest = json.loads(
            (provenance / "train_run_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["exit_code"], 1)
        self.assertEqual(manifest["effective_exit_code"], 1)
        self.assertEqual(manifest["completion_status"], "failed")
        ledger = [
            json.loads(line)
            for line in (run_dir / "provenance/gpu_quota_ledger.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(ledger[-1]["exit_code"], 1)
        self.assert_gpu_lock_available(run_dir)
    def test_physical_gpu_session_is_reaped_when_controller_is_terminated(self):
        self.ctl("init-run", "run_physical_cleanup")
        run_dir = self.root / "runs" / "run_physical_cleanup"
        config_path = run_dir / "provenance" / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update(
            {
                "physical_gpu_node": "hn1",
                "physical_cuda_visible_devices": "0",
            }
        )
        config_path.chmod(0o600)
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")
        config_path.chmod(0o444)
        self.env["FAKE_SINGULARITY_SLEEP_SECONDS"] = "30"

        process = subprocess.Popen(
            [
                str(CTL),
                "gpu-debug",
                "run_physical_cleanup",
                "--env",
                "verl",
                "--gpus",
                "1",
                "--cmd",
                "true",
            ],
            cwd=HARNESS,
            env=self.env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        session_id = None
        try:
            deadline = time.monotonic() + 10
            marker = None
            while time.monotonic() < deadline:
                markers = list(run_dir.glob("host_control/gpu_debug_*/physical.session"))
                if markers and markers[0].read_text(encoding="utf-8").strip():
                    marker = markers[0]
                    session_id = int(marker.read_text(encoding="utf-8").strip())
                    quota = json.loads(
                        self.ctl("quota", "run_physical_cleanup", "--json").stdout
                    )
                    if quota["active"]:
                        break
                time.sleep(0.05)
            self.assertIsNotNone(session_id, "physical GPU session marker did not appear")
            self.assertTrue(quota["active"], "quota lease did not become active")

            os.killpg(process.pid, signal.SIGTERM)
            process.communicate(timeout=15)

            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                members = subprocess.run(
                    ["ps", "-s", str(session_id), "-o", "pid="],
                    text=True,
                    stdout=subprocess.PIPE,
                    check=False,
                ).stdout.strip()
                if not members:
                    break
                time.sleep(0.05)
            self.assertEqual(members, "")
            self.assertEqual(list(run_dir.glob("host_control/gpu_debug_*/*.session")), [])
            quota = json.loads(
                self.ctl("quota", "run_physical_cleanup", "--json").stdout
            )
            self.assertEqual(quota["active"], [])
            self.assertEqual(quota["finalized_records"], 1)
            ledger = [
                json.loads(line)
                for line in (
                    run_dir / "provenance" / "gpu_debug_runs.jsonl"
                ).read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger[0]["exit_code"], 143)
            self.assertEqual(ledger[0]["status"], "interrupted")
            self.assertFalse(ledger[0]["record_complete"])
            self.assertTrue(ledger[0]["quota_lease"])
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            if session_id is not None:
                subprocess.run(
                    ["pkill", "-KILL", "-s", str(session_id)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )

    def test_physical_gpu_command_waits_for_its_bound_device(self):
        self.ctl("init-run", "run_physical_busy")
        run_dir = self.root / "runs" / "run_physical_busy"
        config_path = run_dir / "provenance" / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update(
            {
                "physical_gpu_node": "hn1",
                "physical_cuda_visible_devices": "0",
                "physical_gpu_transport": "srun",
            }
        )
        config_path.chmod(0o600)
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")
        config_path.chmod(0o444)
        wait_state = self.root / "gpu-wait-state"
        self.env.update(
            {
                "FAKE_GPU_INVENTORY_SEQUENCE": json.dumps(
                    ["0, 1024", "0, 0"]
                ),
                "FAKE_GPU_INVENTORY_SEQUENCE_STATE": str(wait_state),
                "PHYSICAL_GPU_WAIT_POLL_SECONDS": "0.01",
            }
        )

        result = self.ctl(
            "gpu-debug",
            "run_physical_busy",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreaterEqual(int(wait_state.read_text(encoding="utf-8")), 2)
        self.assertIn("waiting", result.stderr)
        self.assertTrue(self.singularity_args.exists())
        self.assertEqual(list(run_dir.glob("tmp/*.session")), [])
        quota = json.loads(
            self.ctl("quota", "run_physical_busy", "--json").stdout
        )
        self.assertEqual(quota["active"], [])
        self.assertEqual(quota["finalized_records"], 1)

    def _init_physical_idle_check_run(self):
        self.ctl("init-run", "run_idle_check")
        p = self.root / "runs/run_idle_check/provenance/run_config.json"
        config = json.loads(p.read_text())
        config.update(physical_gpu_node="hn1", physical_cuda_visible_devices="0",
                      physical_gpu_transport="srun")
        p.chmod(0o600)
        p.write_text(json.dumps(config) + "\n")
        p.chmod(0o444)
        self.env["FAKE_GPU_COMPUTE_STATE"] = str(self.root / "compute-query-state")
        self.env["FAKE_GPU_INVENTORY_SEQUENCE_STATE"] = str(self.root / "memory-query-state")

    def test_physical_gpu_idle_driver_memory_does_not_block(self):
        self._init_physical_idle_check_run()
        self.env["FAKE_GPU_INVENTORY_SEQUENCE"] = json.dumps(["0, 90", "0, 0"])
        result = self.ctl("gpu-debug", "run_idle_check", "--gpus", "1", "--cmd", "true")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / "memory-query-state").read_text(), "1")
        self.assertNotIn("waiting for the bound device", result.stderr)

    def test_physical_gpu_tiny_live_context_still_blocks(self):
        self._init_physical_idle_check_run()
        self.env["FAKE_GPU_INVENTORY_SEQUENCE"] = json.dumps(["0, 32", "0, 0"])
        self.env["FAKE_GPU_COMPUTE_SEQUENCE"] = json.dumps(["12345", ""])
        result = self.ctl("gpu-debug", "run_idle_check", "--gpus", "1", "--cmd", "true")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreaterEqual(int((self.root / "memory-query-state").read_text()), 2)
        self.assertIn("waiting for the bound device", result.stderr)

    def test_physical_gpu_compute_query_failure_fails_closed(self):
        self._init_physical_idle_check_run()
        self.env["FAKE_GPU_INVENTORY_SEQUENCE"] = json.dumps(["0, 0"])
        self.env["FAKE_GPU_COMPUTE_QUERY_FAIL"] = "1"
        result = self.ctl("gpu-debug", "run_idle_check", "--gpus", "1", "--cmd", "true", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.singularity_args.exists())

    def test_legacy_physical_gpu_binding_defaults_to_srun_transport(self):
        self.ctl("init-run", "run_legacy_allocation_transport")
        run_dir = self.root / "runs" / "run_legacy_allocation_transport"
        config_path = run_dir / "provenance" / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update(
            {
                "physical_gpu_node": "hn1",
                "physical_cuda_visible_devices": "0",
            }
        )
        config_path.chmod(0o600)
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")
        config_path.chmod(0o444)
        self.env["FAKE_SSH_ALWAYS_FAIL"] = "1"
        self.env["FAKE_REQUIRED_SRUN_ARG"] = "--gres=gpu:test-gpu:1"

        self.ctl(
            "gpu-debug",
            "run_legacy_allocation_transport",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
        )

        srun_args = json.loads(self.srun_args.read_text(encoding="utf-8"))
        self.assertIn("--gres=gpu:test-gpu:1", srun_args)
        quota = json.loads(
            self.ctl(
                "quota", "run_legacy_allocation_transport", "--json"
            ).stdout
        )
        self.assertEqual(quota["active"], [])
        self.assertEqual(quota["finalized_records"], 1)

    def test_physical_gpu_srun_transport_bypasses_unavailable_ssh(self):
        self.ctl("init-run", "run_physical_srun")
        run_dir = self.root / "runs" / "run_physical_srun"
        config_path = run_dir / "provenance" / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update(
            {
                "physical_gpu_node": "hn1",
                "physical_cuda_visible_devices": "0",
                "physical_gpu_transport": "srun",
            }
        )
        config_path.chmod(0o600)
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")
        config_path.chmod(0o444)
        self.env["FAKE_SSH_ALWAYS_FAIL"] = "1"
        self.env["FAKE_REQUIRED_SRUN_ARG"] = "--gres=gpu:test-gpu:1"
        self.env["FAKE_SRUN_SET_SLURM_IDENTITY"] = "1"

        result = self.ctl(
            "gpu-debug",
            "run_physical_srun",
            "--env",
            "verl",
            "--gpus",
            "1",
            "--cmd",
            "true",
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        srun_args = json.loads(self.srun_args.read_text(encoding="utf-8"))
        self.assertIn("--partition=testpart", srun_args)
        self.assertIn("--gres=gpu:test-gpu:1", srun_args)
        ledger = [
            json.loads(line)
            for line in (run_dir / "provenance/gpu_quota_ledger.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(ledger[-1]["slurm_step_id"], "123.7")
        self.assertEqual(ledger[-1]["physical_gpu_devices"], [0])
        self.assertEqual(ledger[-1]["slurm_allocated_gpus"], 1)
        self.assert_gpu_lock_available(run_dir)

    def test_physical_gpu_command_exposes_only_the_requested_subset(self):
        self.ctl("init-run", "run_physical_subset")
        run_dir = self.root / "runs" / "run_physical_subset"
        config_path = run_dir / "provenance" / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update(
            {
                "physical_gpu_node": "hn1",
                "physical_cuda_visible_devices": "0,1,2,3",
            }
        )
        config_path.chmod(0o600)
        config_path.write_text(json.dumps(config) + "\n", encoding="utf-8")
        config_path.chmod(0o444)
        self.env["FAKE_GPU_INVENTORY"] = "0, 0\n1, 0\n2, 1024\n3, 1024"

        self.ctl(
            "gpu-debug",
            "run_physical_subset",
            "--env",
            "verl",
            "--gpus",
            "2",
            "--cmd",
            "true",
        )

        scripts = list(run_dir.glob("host_control/gpu_debug_*/physical.sh"))
        self.assertEqual(len(scripts), 1)
        physical_script = scripts[0].read_text(encoding="utf-8")
        self.assertIn("export CUDA_VISIBLE_DEVICES='0,1'", physical_script)
        self.assertNotIn("0,1,2,3", physical_script)




    def test_status_exposes_unified_operational_summary(self):
        self.ctl("init-run", "run_unified_status")
        run_dir = self.root / "runs" / "run_unified_status"
        (run_dir / "provenance/supervisor_failure.json").write_text(
            json.dumps(
                {
                    "run_id": "run_unified_status",
                    "harness": "codex",
                    "reason": "restart_limit_exhausted",
                    "attempts": 4,
                    "max_restarts": 3,
                    "exit_code": 9,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "provenance/gpu_debug_runs.jsonl").write_text(
            json.dumps(
                {
                    "run_id": "run_unified_status",
                    "exit_code": 0,
                    "timestamp_end": "2026-09-03T12:00:00+00:00",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = self.ctl("status", "run_unified_status")

        self.assertIn("unified_status:", result.stdout)
        self.assertIn("current_phase: failed", result.stdout)
        self.assertIn("last_successful_operation: gpu-debug", result.stdout)
        self.assertIn("blocking_reason: restart_limit_exhausted", result.stdout)
        self.assertIn("gpu_status: idle", result.stdout)
        self.assertIn("can_submit: no", result.stdout)

    def test_status_rejects_checkpoint_from_failed_train(self):
        self.ctl("init-run", "run_failed_checkpoint_status")
        run_dir = self.root / "runs" / "run_failed_checkpoint_status"
        train_dir = run_dir / "provenance/train_runs/train_run_0001"
        checkpoint_root = run_dir / "checkpoints/train_run_0001"
        train_dir.mkdir(parents=True)
        checkpoint_root.mkdir(parents=True)
        (train_dir / "train_run_manifest.json").write_text(
            json.dumps(
                {
                    "run_id": "run_failed_checkpoint_status",
                    "train_run_id": "train_run_0001",
                    "completion_status": "failed",
                    "effective_exit_code": 1,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (train_dir / "checkpoint_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "root": str(checkpoint_root),
                    "files": [
                        {
                            "path": "model/config.json",
                            "size": 3,
                            "sha256": "0" * 64,
                        }
                    ],
                    "valid": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = self.ctl("status", "run_failed_checkpoint_status")

        self.assertIn("blocking_reason: no_valid_checkpoint", result.stdout)
        self.assertIn("can_submit: no", result.stdout)

    def test_status_rejects_empty_checkpoint_from_completed_train(self):
        self.ctl("init-run", "run_empty_checkpoint_status")
        run_dir = self.root / "runs" / "run_empty_checkpoint_status"
        train_dir = run_dir / "provenance/train_runs/train_run_0001"
        checkpoint_root = run_dir / "checkpoints/train_run_0001"
        train_dir.mkdir(parents=True)
        checkpoint_root.mkdir(parents=True)
        (train_dir / "train_run_manifest.json").write_text(
            json.dumps(
                {
                    "run_id": "run_empty_checkpoint_status",
                    "train_run_id": "train_run_0001",
                    "completion_status": "completed",
                    "effective_exit_code": 0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (train_dir / "checkpoint_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "root": str(checkpoint_root),
                    "files": [],
                    "valid": True,
                }
            )
            + "\n",
            encoding="utf-8",
        )

        result = self.ctl("status", "run_empty_checkpoint_status")

        self.assertIn("blocking_reason: no_valid_checkpoint", result.stdout)
        self.assertIn("can_submit: no", result.stdout)

    def test_gpu_debug_refuses_without_declared_network_isolation(self):
        """An undeclared site fact must stop the launch, not pick a value."""
        self.ctl("init-run", "run_undeclared_isolation")
        config_path = self.root / "runs/run_undeclared_isolation/provenance/run_config.json"
        config = json.loads(config_path.read_text())
        config.pop("container_network_isolation")  # legacy run has no recorded fact
        config_path.write_text(json.dumps(config))
        declared = self.env.pop("CONTAINER_NETWORK_ISOLATION")
        try:
            result = self.ctl(
                "gpu-debug",
                "run_undeclared_isolation",
                "--gpus",
                "1",
                "--cmd",
                "true",
                check=False,
            )
        finally:
            self.env["CONTAINER_NETWORK_ISOLATION"] = declared
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CONTAINER_NETWORK_ISOLATION is not declared", result.stderr)
        self.assertFalse(self.singularity_args.exists())

    def test_gpu_debug_isolated_mode_adds_namespace_and_self_check(self):
        """isolated evaluators get --net --network=none and the fail-closed probe."""
        self.env["CONTAINER_NETWORK_ISOLATION"] = "isolated"
        self.ctl("init-run", "run_isolated_namespace")
        self.env["CONTAINER_NETWORK_ISOLATION"] = "shared"  # frozen run wins
        try:
            result = self.ctl(
                "gpu-debug", "run_isolated_namespace", "--gpus", "1", "--cmd", "true"
            )
        finally:
            self.env["CONTAINER_NETWORK_ISOLATION"] = "shared"
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        self.assertIn("--net", args)
        self.assertIn("--network=none", args)
        image_index = args.index(str(self.image))
        self.assertLess(args.index("--net"), image_index)
        self.assertLess(args.index("--network=none"), image_index)
        command = args[-1]
        self.assertIn("1.1.1.1", command)
        self.assertIn("refusing to run", command)
        self.assertLess(command.index("net-isolation"), command.index("cd /run/workspace"))

    def test_gpu_debug_shared_mode_keeps_host_network_stack(self):
        """shared sites get no network flags and carry no isolation probe."""
        self.ctl("init-run", "run_shared_network")
        self.ctl("gpu-debug", "run_shared_network", "--gpus", "1", "--cmd", "true")
        args = json.loads(self.singularity_args.read_text(encoding="utf-8"))
        self.assertNotIn("--net", args)
        self.assertNotIn("--network=none", args)
        self.assertNotIn("refusing to run", args[-1])








if __name__ == "__main__":
    unittest.main()
