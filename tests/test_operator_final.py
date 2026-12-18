import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
from net_isolation import trusted_python_argv
import operator_final
try:
    from . import test_formal_math_protocol as formal_fixture
except ImportError:  # unittest discover -s tests also supports top-level modules.
    import test_formal_math_protocol as formal_fixture
materializer = formal_fixture.materializer
from math_materialize import sha256, write_json


class OperatorFinalTest(unittest.TestCase):
    def test_scheduler_refuses_job_ids_and_reports_command_failures(self):
        for output, error in (('789|pt_test\n', None), ('', subprocess.CalledProcessError(3, ['squeue'])),
                              ('', subprocess.TimeoutExpired(['squeue'], 10))):
            with self.subTest(output=output, error=error):
                with mock.patch.object(operator_final.subprocess, 'run',
                        side_effect=error, return_value=subprocess.CompletedProcess(['squeue'], 0, output, '')) as run:
                    with self.assertRaises(ValueError):
                        operator_final.cancel_scheduler_steps('pt_test')
                    self.assertEqual(run.call_count, 1)
                    self.assertEqual(run.call_args.args[0][0], 'squeue')
                    self.assertIn('--steps', run.call_args.args[0])
                    self.assertEqual(run.call_args.kwargs['timeout'], 10)

    def test_damaged_accounting_receipt_still_publishes_rejection_once(self):
        for receipt in ({}, {'gpus': 1}, {'started_epoch': 1}, {'gpus': 'bad', 'started_epoch': 1}):
            with self.subTest(receipt=receipt), tempfile.TemporaryDirectory() as temp:
                run = Path(temp)
                area = run/'host_control/operator_final/evaluation'
                area.mkdir(parents=True)
                write_json(area/'receipt.json', receipt)
                with mock.patch.object(operator_final, '_verify_finish', return_value={'state': 'failed', 'exit_code': 143}):
                    with self.assertRaisesRegex(ValueError, 'accounting receipt'):
                        operator_final.finish(run, area, 143)
                result = json.loads((area/'result.json').read_text())
                self.assertEqual(result['state'], 'rejected')
                self.assertIsNone(result['gpus'])
                self.assertIsNone(result['started_epoch'])
                self.assertIsNone(result['gpu_seconds'])
                self.assertEqual(operator_final.finish(run, area, 143), result)
                self.assertEqual(len((area.parent/'ledger.jsonl').read_text().splitlines()), 1)

    def test_scheduler_cli_refuses_allocation_and_failed_query_without_traceback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, code in (('scancel', 'touch "$CANCELLED"'), ('squeue', 'exit 3')):
                program = root/name
                program.write_text('#!/bin/sh\n'+code+'\n')
                program.chmod(0o755)
            for query in ('exit 3', 'echo "789|pt_test"'):
                (root/'squeue').write_text('#!/bin/sh\n'+query+'\n')
                response = subprocess.run([sys.executable, str(ROOT/'lib/operator_final.py'),
                    'cancel-scheduler', '--run-dir', str(root), '--step-name', 'pt_test'],
                    env={**os.environ, 'PATH': str(root)+':'+os.environ['PATH'], 'CANCELLED': str(root/'cancelled')},
                    capture_output=True, text=True, timeout=5)
                self.assertEqual(response.returncode, 2, response.stderr)
                self.assertNotIn('Traceback', response.stderr)
                self.assertFalse((root/'cancelled').exists())

    def test_poisoned_workspace_cache_and_entrypoint_cannot_affect_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trusted = root / "operator"
            (trusted / "evaluator").mkdir(parents=True)
            shutil.copy2(ROOT / "lib/operator_inside.py", trusted / "inside.py")
            (trusted / "evaluator/eval_math.py").write_text('from scoring import score\nprint(score())\n')
            (trusted / "evaluator/scoring.py").write_text('def score(): return 42\n')
            poisoned = root / "workspace"
            cache = root / "cache/python_user/bin"
            poisoned.mkdir()
            cache.mkdir(parents=True)
            marker = root / "poison-ran"
            code = f'from pathlib import Path\nPath({str(marker)!r}).touch()\nraise RuntimeError("poison")\n'
            for directory in (poisoned, cache):
                for name in ("inside.py", "sitecustomize.py", "scoring.py"):
                    (directory / name).write_text(code)
                (directory / "python").write_text('#!/bin/sh\nexit 99\n')
                (directory / "python").chmod(0o755)
            env = {**os.environ, "PATH": str(cache), "PYTHONPATH": f"{poisoned}:{cache}",
                   "PYTHONUSERBASE": str(root / "cache/python_user")}
            result = subprocess.run(trusted_python_argv(sys.executable,
                [str(trusted / "inside.py"), "python", str(trusted / "evaluator/eval_math.py")]),
                cwd=poisoned, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "42")
            self.assertFalse(marker.exists())

    def test_final_mounts_exclude_workspace_cache_and_control_root(self):
        script = f'source "{ROOT}/lib/operator_final.sh"\ncontainer_common_args() {{ :; }}\ncontainer_operator_final_args /runs/test /runs/test/host_control/operator_final/eval\n'
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
        binds = [line for line in result.stdout.splitlines() if line.startswith("/")]
        self.assertEqual(len(binds), 5)
        for bind in binds:
            self.assertNotIn("/workspace", bind)
            self.assertNotIn("/cache", bind)
            self.assertNotIn("/env_source", bind)
            if not bind.endswith(":ro"):
                self.assertTrue(bind.endswith("/output:/operator/output:rw"), bind)

    @unittest.skipUnless(sys.platform == "linux", "deployment mount helpers require Bash 4.4+")
    def test_agent_debug_and_train_cannot_write_frozen_run_config(self):
        with tempfile.TemporaryDirectory() as temp:
            body = f'source "{ROOT}/lib/common.sh"\n'
            body += "\n".join(name+'() { :; }' for name in (
                'container_common_args', 'container_overlay_args', 'container_site_mount_args',
                'container_payload_mount_args', 'container_task_base_model_args', 'container_conda_compat_args'))
            for name, args in (
                ('container_agent_shell_args', f'{temp} none'),
                ('container_gpu_debug_args', temp),
                ('container_train_run_args', f'{temp} train /frozen /data /checkpoint /logs /tmp /source /python'),
            ):
                result = subprocess.run(['bash', '-c', body+'\n'+name+' '+args],
                    env={**os.environ, 'CONTAINER_RUNTIME':'docker', 'CONTAINER_RUN_SOURCE_ROOT':'/source', 'CONTAINER_HARNESS_RPC_ROOT':'/rpc',
                         'CONDA_ROOT_PATH':'/site/conda', 'CONTAINER_CONDA_ROOT_PATH':'/opt/conda',
                         'VERL_CONDA_ENV_PATH':'/site/verl', 'CONTAINER_VERL_CONDA_ENV_PATH':'/opt/verl',
                         'BASE_CONDA_ENV_PATH':'/site/base', 'CONTAINER_BASE_CONDA_ENV_PATH':'/opt/base',
                         'ENVIRONMENT_DIR':str(ROOT)},
                    capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                binds = [x for x in result.stdout.splitlines() if ':' in x and x.startswith('/')]
                if name == 'container_agent_shell_args':
                    self.assertIn(temp+'/agent_view/provenance:/run/provenance:ro', binds)
                    self.assertIn(temp+'/agent_view/logs:/run/logs:ro', binds)
                for bind in binds:
                    source, target, mode = bind.rsplit(':', 2)
                    self.assertNotEqual(source, temp)
                    self.assertNotIn(source, [temp+'/provenance', temp+'/logs'])
                    if source.startswith(temp+'/agent_view/'):
                        self.assertEqual(mode, 'ro')
                    self.assertNotIn('/host_control', source)

    @unittest.skipUnless(sys.platform == "linux", "launch argv uses Bash 4.4+")
    def test_complete_singularity_argv_only_mounts_declared_readonly_environment(self):
        import shlex
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            env_path, cuda = root / "env", root / "cuda"
            (env_path / "bin").mkdir(parents=True)
            (cuda / "bin").mkdir(parents=True)
            (cuda / "bin/nvcc").touch()
            (cuda / "bin/nvcc").chmod(0o755)
            body = "\n".join(f"source {shlex.quote(str(ROOT / path))}" for path in (
                "lib/common.sh", "lib/backends/container.sh", "lib/gpu_step_launch.sh", "lib/operator_final.sh"))
            body += '\nmapfile -t binds < <(container_operator_final_args /runs/test /runs/test/host_control/operator_final/eval)\n'
            body += 'gpu_container_args argv 1 "--net --network=none" -- "${binds[@]}"\nprintf "%s\\n" "${argv[@]}"\n'
            result = subprocess.run(["bash", "-c", body], env={**os.environ,
                "ACTIVE_CONDA_ENV_PATH": str(env_path), "CUDA_TOOLKIT_PATH": str(cuda),
                "CONTAINER_CONDA_ENV_PATH": "/opt/posttrain_env", "CONTAINER_CUDA_TOOLKIT_PATH": "/opt/cuda",
                "CONTAINER_RUNTIME": "singularity", "IMAGE_PATH": "/images/trusted.sif", "CUDA_VISIBLE_DEVICES": "0"},
                capture_output=True, text=True, check=True)
            argv = result.stdout.splitlines()
            for flag in ("--containall", "--no-home", "--cleanenv", "--writable-tmpfs"):
                self.assertIn(flag, argv)
            binds = [argv[i+1] for i, value in enumerate(argv) if value == "--bind"]
            allowed = {str(cuda), str(env_path), "/runs/test/host_control/operator_final/eval/scripts",
                "/runs/test/host_control/operator_final/eval/checkpoint", "/runs/test/host_control/operator_final/eval/output",
                "/runs/test/host_control/operator_final/eval/scripts/task_config.json", "/runs/test/references/math/data"}
            self.assertEqual({bind.split(":")[0] for bind in binds}, allowed)
            for bind in binds:
                for forbidden in ("/workspace", "/cache", "/env_source", "/rpc", "/python_user"):
                    self.assertNotIn(forbidden, bind)
                if bind.endswith(":rw"):
                    self.assertTrue(bind.endswith("/output:/operator/output:rw"))

    def test_final_rejects_one_byte_evidence_mutation_before_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            helper = formal_fixture.FormalMathTest()
            run, baseline, trace, original, data = helper.fixture(root, "qwen3_4b")
            actual_root = materializer.ROOT
            class FixtureRoot:
                parents = actual_root.parents
                parent = actual_root.parent
                def __truediv__(self, other):
                    return root / "profile" / other
            with mock.patch.object(materializer, "ROOT", FixtureRoot()):
                materializer.materialize(run, "qwen3_4b", baseline, trace, original,
                                         sha256(trace / "summary.json"), data)
            checkpoint = run / "checkpoints/train_run_0001"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}")
            submission = run / "provenance/submissions/train_run_0001.submitted_ckpt_manifest.json"
            submission.parent.mkdir()
            evidence = submission.parent / "completion.json"
            write_json(evidence, {})
            write_json(submission, {"schema_version": 2, "status": "accepted", "run_id": run.name,
                "train_run_id": "train_run_0001", "completion_validated": True,
                "completion_evidence": str(evidence), "completion_evidence_sha256": sha256(evidence),
                "submitted_path": str(checkpoint), "files": operator_final.walk_regular_files(checkpoint)})
            cfg_path = run / "provenance/run_config.json"
            cfg = json.loads(cfg_path.read_text())
            cfg["container_trusted_python"] = sys.executable
            write_json(cfg_path, cfg)
            area = operator_final.prepare(run, submission, 1, 18123)
            timeout_area = operator_final.prepare(run, submission, 1, 18124)
            write_json(timeout_area / "process.json", {"state": "finished", "exit_code": 124})
            timed_out = operator_final.finish(run, timeout_area, 124)
            self.assertEqual(timed_out["state"], "timed_out")
            self.assertEqual(timed_out["timeout_scope"], "queue_and_execution")
            killed_area = operator_final.prepare(run, submission, 1, 18126)
            write_json(killed_area / 'process.json', {'state': 'finished', 'exit_code': 137})
            killed = operator_final.finish(run, killed_area, 137)
            self.assertEqual(killed['state'], 'killed')
            self.assertIn('cause unknown', killed['reason'])
            rejected_area = operator_final.prepare(run, submission, 1, 18125)
            with self.assertRaisesRegex(ValueError, "before publishing"):
                operator_final.finish(run, rejected_area, 2)
            self.assertEqual(json.loads((rejected_area / "result.json").read_text())["state"], "rejected")
            self.assertEqual((area / "checkpoint/config.json").read_text(), "{}")
            (checkpoint / "config.json").write_text("changed by agent")
            self.assertEqual((area / "checkpoint/config.json").read_text(), "{}")
            baseline_copy = run / "references/operator_baselines/baseline.json"
            baseline_copy.write_bytes(baseline_copy.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                operator_final.prepare(run, submission, 1, 18123)
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                operator_final.finish(run, area, 143)
            rejected = json.loads((area / "result.json").read_text())
            self.assertEqual(rejected["state"], "rejected")
            self.assertIn("evidence changed", rejected["reason"])
            self.assertEqual(operator_final.finish(run, area, 143), rejected)
            self.assertEqual(len((area.parent / "ledger.jsonl").read_text().splitlines()), 4)

    @unittest.skipUnless(sys.platform == "linux", "full launcher requires Linux/Bash 4.4+")
    def test_complete_eval_shell_uses_only_allowed_python_entrypoints(self):
        import shlex
        import socket
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bundle = root / "scripts/evaluator"
            bundle.mkdir(parents=True)
            inside = bundle.parent / "inside.py"
            shutil.copy2(ROOT / "lib/operator_inside.py", inside)
            shutil.copy2(ROOT / "task_profiles/_shared/references/math_5bench_eval/eval.sh", bundle / "eval.sh")
            write_json(bundle / "protocol.json", {"generation": {"max_model_len": 32768}})
            log = root / "calls.jsonl"
            (bundle / "eval_math.py").write_text(
                'import json,os,sys\nwith open(os.environ["CALL_LOG"],"a") as f: f.write(json.dumps(sys.argv)+"\\n")\n')
            packages = root / "image_packages"
            packages.mkdir()
            (packages / "torch.py").write_text('class cuda:\n @staticmethod\n def device_count(): return 1\n')
            server = packages / "vllm/entrypoints/openai"
            server.mkdir(parents=True)
            for directory in (packages / "vllm", packages / "vllm/entrypoints", server):
                (directory / "__init__.py").touch()
            (server / "api_server.py").write_text(
                'import http.server,json,sys\n'
                'port=int(sys.argv[sys.argv.index("--port")+1])\n'
                'class Handler(http.server.BaseHTTPRequestHandler):\n'
                ' def do_GET(self):\n'
                '  self.send_response(200); self.end_headers(); self.wfile.write(b\'{"data":[{"id":"stub"}]}\')\n'
                ' def log_message(self,*args): pass\n'
                'http.server.HTTPServer(("127.0.0.1",port),Handler).serve_forever()\n')
            wrapper = root / "python"
            bootstrap = (f'import runpy,sys; sys.path.insert(0,{str(packages)!r}); '
                         f'sys.argv=[{str(inside)!r},"python"]+sys.argv[1:]; '
                         f'runpy.run_path({str(inside)!r},run_name="__main__")')
            wrapper.write_text("#!/bin/sh\nexec " + shlex.join([sys.executable, "-I", "-c", bootstrap]) + ' "$@"\n')
            wrapper.chmod(0o755)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            result = subprocess.Popen(["bash", str(bundle / "eval.sh")], env={**os.environ,
                "MODEL": str(root / "checkpoint"), "LABEL": "stub", "OUT": str(root / "out"),
                "WORKERS": "1", "SERVED": "stub", "PROMPT_MODE": "chatml", "EVALUATOR_ROOT": str(bundle),
                "PYTHON_BIN": str(wrapper), "BASE_PORT": str(port), "CALL_LOG": str(log)},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                stdout, stderr = result.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(result.pid, signal.SIGKILL)
                stdout, stderr = result.communicate()
                details = "\n".join(path.read_text() for path in (root / "out/logs").glob("*.log"))
                self.fail(stdout + stderr + details)
            self.assertEqual(result.returncode, 0, stdout + stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(len(calls), 4)  # prepare, preflight, client (-u), summarize
            self.assertTrue(all(Path(call[0]).name == "eval_math.py" for call in calls))

    def test_scheduler_guard_rejects_excess_devices_before_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tool = root / "nvidia-smi"
            marker = root / "ran"
            for count, success in ((2, False), (1, True)):
                tool.write_text("#!/bin/sh\n" + "\n".join(f"echo GPU-{i}" for i in range(count)) + "\n")
                tool.chmod(0o755)
                result = subprocess.run(["bash", str(ROOT / "lib/require_scheduler_gpus.sh"), "1",
                    "--", "touch", str(marker)], env={**os.environ, "PATH": str(root) + ":/usr/bin:/bin"},
                    capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, success)
                self.assertEqual(marker.exists(), success)


if __name__ == "__main__":
    unittest.main()

@unittest.skipUnless(sys.platform == 'linux', 'scheduler launch requires Linux identities and Bash 4.4+')
class OperatorSchedulerCleanupTest(unittest.TestCase):
    def test_signal_cancels_scheduler_before_controller_and_only_once(self):
        import shlex
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            events = root/'events'
            ready = root/'ready'
            child = root/'controller.py'
            child.write_text('''import os,signal,time
from pathlib import Path
def stopped(signum,frame):
 with open(os.environ['EVENTS'],'a') as f: f.write('controller-term\\n')
 raise SystemExit(0)
signal.signal(signal.SIGTERM,stopped)
Path(os.environ['READY']).touch()
time.sleep(60)
''')
            source = (ROOT/'lib/operator_final.sh').read_text()
            # The actual nested handlers, including EXIT and the cancel guard.
            handlers = source[source.index('  local final_recorded=0'):
                              source.index('  local allocation_job_id network_text')]
            script = '''operator_final_cancel_scheduler() { echo scancel >> "$EVENTS"; }
cleanup_physical_gpu_session() { :; }
cleanup_gpu_operation() { :; }
gpu_step_state() { :; }
python3() { echo finish >> "$EVENTS"; }
exercise() {
local dir="$1" area="$1" GPU_STEP_NAME=pt_operator_unique GPU_STEP_ID=step
'''+handlers+'\n'+shlex.quote(sys.executable)+' '+shlex.quote(str(child))+''' &
GPU_SRUN_PID=$!
while [ ! -f "$READY" ]; do sleep .02; done
operator_final_signal 143
}
exercise "$1"
'''
            response = subprocess.run(['bash', '-c', script, '_', str(root)],
                env={**os.environ, 'EVENTS': str(events), 'READY': str(ready), 'ENVIRONMENT_DIR': str(ROOT)},
                text=True, capture_output=True, timeout=10)
            self.assertEqual(response.returncode, 143, response.stderr)
            self.assertEqual(events.read_text().splitlines(), ['scancel', 'controller-term', 'finish'])

    def test_term_controller_is_followed_by_named_scancel(self):
        import shlex
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            area = root/'host_control/operator_final/test'
            area.mkdir(parents=True, mode=0o700)
            (area/'receipt.json').write_text('{}')
            fake_bin=root/'bin';fake_bin.mkdir()
            programs={
                'srun': 'import os,time,sys,json\nfrom pathlib import Path\nPath(os.environ["SRUN_ARGV"]).write_text(json.dumps(sys.argv[1:]))\nPath(os.environ["REMOTE_STEP"]).touch()\ntime.sleep(120)\n',
                'squeue': 'import os\nfrom pathlib import Path\nif Path(os.environ["REMOTE_STEP"]).exists(): print("789.0|"+os.environ["STEP_NAME"])\n',
                'scancel': 'import os,sys\nfrom pathlib import Path\nPath(os.environ["CANCEL_LOG"]).write_text(" ".join(sys.argv[1:]))\nPath(os.environ["REMOTE_STEP"]).unlink(missing_ok=True)\n',
            }
            for name,code in programs.items():
                p=fake_bin/name;p.write_text('#!'+sys.executable+'\n'+code);p.chmod(0o755)
            body=f'source {shlex.quote(str(ROOT / "lib/operator_final.sh"))}\n'
            body+=f'source {shlex.quote(str(ROOT / "lib/backends/scheduler.sh"))}\n'
            body+='PHYSICAL_GPU_NODE=""; GPU_STEP_NAME="$STEP_NAME"; GPU_TYPE=h100; SITE_BACKEND=slurm; SITE_PARTITION=test\nstep=(true)\n'
            body+=f'launch_operator_gpu_step step 0 {shlex.quote(str(area))} "" 1 1 1024 30 {shlex.quote(str(root))}\n'
            body+='for attempt in $(seq 1 100); do [ ! -f "$REMOTE_STEP" ] || break; sleep .05; done\n'
            body+='kill -TERM "$GPU_SRUN_PID"\nwait "$GPU_SRUN_PID"; code=$?\n'
            body+=f'operator_final_cancel_scheduler {shlex.quote(str(root))} {shlex.quote(str(area))} "$GPU_STEP_NAME" || exit 2\n'
            body+='[ "$code" = 143 ]\n'
            result=subprocess.run(['bash','-c',body],env={**os.environ,
                'PATH':str(fake_bin)+':'+os.environ['PATH'], 'ENVIRONMENT_DIR':str(ROOT),
                'REMOTE_STEP':str(root/'remote-step'), 'CANCEL_LOG':str(root/'cancelled'),
                'STEP_NAME':'pt_operator_unique_evaluation', 'SRUN_ARGV':str(root/'srun-argv')},
                capture_output=True,text=True,timeout=25)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual((root/'cancelled').read_text(),'789.0')
            self.assertIn('--job-name=pt_operator_unique_evaluation', json.loads((root/'srun-argv').read_text()))
            self.assertEqual(json.loads((area/'process.json').read_text())['scheduler_step_name'], 'pt_operator_unique_evaluation')
            self.assertFalse((root/'remote-step').exists())
