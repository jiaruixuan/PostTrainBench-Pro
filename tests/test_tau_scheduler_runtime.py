"""Exercise Tau's node-side launch without GPUs or external API calls."""
import fcntl
import importlib.util
import io
import json
import os
import signal
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = (ROOT / 'task_profiles/_shared/references/eval_tooluse_four_gpu',)

class TauSchedulerRuntimeTest(unittest.TestCase):
    def test_tau_eval_runner_cli_help(self):
        result = subprocess.run(
            [sys.executable, "-E", "-s", str(ROOT / "lib/tau_eval_runner.py"), "--help"],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(sys.platform == "linux", "quota uses Linux process identity")
    def test_tau_eval_runner_quota_accounting_and_no_output_symlinks(self):
        run = self.root / "tau_quota_run"
        (run / "checkpoints/train_run_0001").mkdir(parents=True)
        (run / "references/tau_data/tau2/domains/airline").mkdir(parents=True)
        (run / "references/tau_data/tau2/domains/retail").mkdir(parents=True)
        (run / "references/eval_tooluse").mkdir(parents=True)
        (run / "task_config.json").write_text(
            json.dumps(
                {
                    "resource_policy": {"max_gpu_hours": 1.0, "max_gpus": 1},
                    "evaluation": {"tool_call_parser": "hermes"},
                }
            ),
            encoding="utf-8",
        )
        # Stub driver that exercises TAU_QUOTA_GATE and writes a valid proxy result.
        fake_driver = run / "references/eval_tooluse/run_tau_clean_tools_accounted_host.sh"
        fake_driver.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "if [[ -n \"${TAU_QUOTA_GATE:-}\" ]]; then\n"
            "  mkdir -p \"$TAU_QUOTA_GATE\"\n"
            "  touch \"$TAU_QUOTA_GATE/allocated\"\n"
            "  until [[ -f \"$TAU_QUOTA_GATE/authorized\" ]]; do sleep 0.02; done\n"
            "fi\n"
            "mkdir -p \"$TAU2_DATA_DIR/simulations/${RUN_PREFIX}_clean_tools_airline_${TASK_SPLIT}_all\"\n"
            "cat >\"$TAU2_DATA_DIR/simulations/${RUN_PREFIX}_clean_tools_airline_${TASK_SPLIT}_all/results.json\" <<'JSON'\n"
            "{\"simulations\": [{\"task_id\": \"2\", \"termination_reason\": \"user_stop\", \"reward_info\": {\"reward\": 1.0}, \"messages\": []}]}\n"
            "JSON\n",
            encoding="utf-8",
        )
        fake_driver.chmod(0o755)
        env = {
            **os.environ,
            "TAU_EXTERNAL_API_BASE": "https://example.invalid/v1",
            "TAU_EXTERNAL_API_KEY": "secret-key",
        }
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "lib/tau_eval_runner.py"),
                "--run-dir",
                str(run),
                "--model",
                "/run/checkpoints/train_run_0001",
                "--label",
                "proxy_smoke",
                "--domains",
                "airline",
                "--limit",
                "1",
                "--concurrency",
                "2",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out_dir = run / "outputs/tau_eval/proxy_smoke"
        summary = json.loads((out_dir / "tau_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["scope"], "proxy")
        self.assertAlmostEqual(summary["micro_average_reward"], 1.0)
        # Ensure isolated TAU2_DATA_DIR symlinks never enter output_dir.
        self.assertEqual([p for p in out_dir.rglob("*") if p.is_symlink()], [])
        # Verify agent GPU-hour lease was reserved and finalized cleanly.
        self.assertEqual(list((run / "provenance/gpu_quota_active").glob("*.json")), [])
        finalized = list((run / "provenance/gpu_quota_finalized").glob("*.json"))
        self.assertEqual(len(finalized), 1)
        self.assertEqual(json.loads(finalized[0].read_text(encoding="utf-8"))["op"], "eval-tau")

    def test_wrapper_cleanup_reaches_scheduler_client_on_exit_and_term(self):
        # Exercise the wrappers' actual cleanup/traps with the actual scheduler
        # seam, substituting only the remote service (no GPU or API requests).
        service = self.executable('srun', '''
import os,signal,time
from pathlib import Path
def stop(signum, frame):
 Path(os.environ['STOPPED']).write_text(str(signum))
 raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
Path(os.environ['STARTED']).write_text(str(os.getpid()))
while True: time.sleep(.05)
''')
        self.executable('squeue', '''
import os,sys
from pathlib import Path
if not Path(os.environ['CANCELLED']).exists():
 print('789.0|tau-test-0')
 print('789.1|unrelated')
''')
        self.executable('scancel', '''
import os,sys
from pathlib import Path
Path(os.environ['CANCELLED']).write_text(' '.join(sys.argv[1:]))
''')
        for index, family in enumerate(FAMILIES):
            source = (family/'run_tau_clean_tools_accounted_host.sh').read_text()
            cleanup = source[source.index('declare -a vllm_pids=()'):
                             source.index("trap 'exit 129' HUP") + len("trap 'exit 129' HUP")]
            for backend in ('slurm', 'local'):
                for mode in ('normal', 'term', 'post_worker_term'):
                    with self.subTest(family=family, backend=backend, mode=mode):
                        prefix = self.root/f'{index}-{backend}-{mode}'
                        started, stopped, published = [Path(str(prefix)+suffix)
                                                       for suffix in ('.started', '.stopped', '.pid')]
                        worker = source[source.index('run_worker() {'):source.index('\nfor worker in 0; do\n  run_worker')]
                        script = ('set -euo pipefail\nsource "$1"\n' + cleanup + '\n' + worker + '''
kill() {
 if [ "${1:-}" = -9 ] && [ "$SITE_BACKEND" = slurm ]; then
   [ -f "$CANCELLED" ] || exit 98
 fi
 builtin kill "$@"
}
scheduler_exec '' tau-test-0 h100 1 1 1024 -- "$2" &
vllm_pids=("$!")
printf '%s' "$!" > "$PUBLISHED"
while [ ! -f "$STARTED" ]; do sleep .02; done
if [ "$MODE" = post_worker_term ]; then
  TASK_PLAN=/dev/null
  before="$(trap -p TERM INT HUP)"
  run_worker 0
  [ "$before" = "$(trap -p TERM INT HUP)" ] || exit 99
fi
touch "$PUBLISHED.ready"
if [ "$MODE" != normal ]; then wait "${vllm_pids[0]}"; fi
''')
                        proc = subprocess.Popen(['bash', '-c', script, '_',
                            str(ROOT/'lib/backends/scheduler.sh'), str(service)],
                            env={**self.env, 'SITE_BACKEND': backend, 'SITE_PARTITION': 'test',
                                 'STARTED': str(started), 'STOPPED': str(stopped),
                                 'PUBLISHED': str(published), 'MODE': mode,
                                 'HARNESS_ROOT': str(ROOT), 'RUN_DIR': str(self.root), 'RUN_ID': 'test',
                                 'CANCELLED': str(prefix)+'.cancelled'},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                        try:
                            deadline = time.monotonic()+5
                            while not Path(str(published)+'.ready').exists() and proc.poll() is None and time.monotonic()<deadline:
                                time.sleep(.02)
                            self.assertTrue(started.exists(), 'scheduler client did not start')
                            self.assertEqual(started.read_text(), published.read_text())
                            if mode != 'normal':
                                proc.send_signal(signal.SIGTERM)
                            out, err = proc.communicate(timeout=20)
                            self.assertEqual(proc.returncode, 0 if mode == 'normal' else 143, out+err)
                            self.assertEqual(int(stopped.read_text()), signal.SIGTERM)
                            if backend == 'slurm':
                                self.assertEqual(Path(str(prefix)+'.cancelled').read_text(), '789.0')
                            with self.assertRaises(ProcessLookupError):
                                os.kill(int(started.read_text()), 0)
                        finally:
                            if proc.poll() is None:
                                proc.kill()
                                proc.communicate()
                            if started.exists():
                                try:
                                    os.kill(int(started.read_text()), signal.SIGKILL)
                                except ProcessLookupError:
                                    pass

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.log = self.root / 'calls.jsonl'
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.executable('nvidia-smi', '''
import json,os,sys
with open(os.environ['CALLS'],'a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')
if '--query-gpu=uuid' in sys.argv:
 print('\\n'.join('GPU-'+str(i) for i in range(int(os.environ['DEVICE_COUNT']))))
elif '--query-compute-apps=pid' not in sys.argv: print('GPU inventory')
''')
        self.executable('python', '''
import json,os,sys
if sys.argv[1:2] == ['-']: sys.stdin.read()
if sys.argv[1:2] == ['-m']:
 with open(os.environ['SERVER_RECORD'],'w') as f:
  json.dump({'argv':sys.argv[1:],'cvd':os.environ.get('CUDA_VISIBLE_DEVICES'),'path':os.environ['PATH']},f)
''')
        self.env = {**os.environ, 'PATH': str(self.bin)+':'+os.environ['PATH'],
                    'DEVICE_COUNT': '1', 'CUDA_VISIBLE_DEVICES': 'GPU-granted-uuid',
                    'CALLS': str(self.log), 'SERVER_RECORD': str(self.root / 'server.json')}
        candidate = self.root/'quoted candidate'
        candidate.mkdir()
        (candidate/'config.json').write_text('{}')
        self.area = Path(subprocess.check_output([sys.executable, '-I', str(ROOT/'lib/tau_candidate.py'),
            '--run-dir', str(self.root), '--model', str(candidate), '--tokenizer', str(candidate)], text=True).strip())

    def executable(self, name, body):
        p = self.bin / name
        p.write_text('#!'+sys.executable+'\n'+body)
        p.chmod(0o755)
        return p

    @unittest.skipUnless(sys.platform == "linux", "Linux GPU worker")
    def test_worker_waits_for_host_quota_after_device_grant(self):
        from concurrent.futures import ThreadPoolExecutor

        gate = self.area / "vllm"
        (gate / "require_quota").touch()
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(self.launch)
            try:
                for _ in range(200):
                    if (gate / "allocated").exists() or worker.done():
                        break
                    time.sleep(.02)
                self.assertTrue((gate / "allocated").exists())
                self.assertFalse(worker.done())
                self.assertFalse((self.root / "server.json").exists())
            finally:
                (gate / "authorized").touch()
            result = worker.result()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((self.root / "server.json").exists())

    @unittest.skipUnless(sys.platform == "linux", "Docker device flock requires Linux")
    def test_docker_mode_locks_host_device_and_verifies_single_container_gpu(self):
        env_no_cvd = dict(self.env)
        env_no_cvd.pop("CUDA_VISIBLE_DEVICES", None)
        result = subprocess.run(
            ['bash', str(ROOT / 'lib/tau_server_step.sh'), str(ROOT), str(self.area),
             str(self.bin/'python'), str(self.area/'model'), str(self.area/'tokenizer'), 'hermes', '32768',
             'tau-docker-a', '9811', str(self.root/'hostname'), '__docker__', '4',
             str(self.root/'locks')],
            env=env_no_cvd, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / 'locks/physical-gpu-4.flock').exists())
        record = json.loads((self.root / 'server.json').read_text())
        self.assertIsNone(record['cvd'])
        # Multiple visible GPUs inside Docker must be rejected before starting vLLM.
        (self.root / 'server.json').unlink()
        env_two = dict(env_no_cvd, DEVICE_COUNT='2')
        bad = subprocess.run(
            ['bash', str(ROOT / 'lib/tau_server_step.sh'), str(ROOT), str(self.area),
             str(self.bin/'python'), str(self.area/'model'), str(self.area/'tokenizer'), 'hermes', '32768',
             'tau-docker-b', '9811', str(self.root/'hostname'), '__docker__', '4',
             str(self.root/'locks')],
            env=env_two, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(bad.returncode, 69, bad.stderr)
        self.assertFalse((self.root / 'server.json').exists())

    def launch(self, physical=''):
        return subprocess.run(['bash', str(ROOT / 'lib/tau_server_step.sh'), str(ROOT), str(self.area),
            str(self.bin/'python'), str(self.area/'model'), str(self.area/'tokenizer'), 'hermes', '32768',
            'tau-request-a', '9811', str(self.root/'hostname'), physical, '4',
            str(self.root/'locks')], env=self.env, capture_output=True, text=True, timeout=10)

    @unittest.skipUnless(sys.platform == "linux", "deployment requires Bash 4.4+, macOS system Bash is 3")
    def test_scheduler_uuid_is_preserved_and_never_replaced_by_zero(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads((self.root/'server.json').read_text())
        self.assertEqual(record['cvd'], 'GPU-granted-uuid')
        self.assertIn(str(self.area/'model'), record['argv'])
        self.assertEqual(record['argv'][record['argv'].index('--served-model-name')+1], 'tau-request-a')
        self.assertTrue(record['path'].startswith(str(self.bin)+':'))
        self.assertTrue((self.root/'hostname').read_text().strip())
        for args in map(json.loads, self.log.read_text().splitlines()):
            if '--query-gpu=uuid' not in args:
                self.assertEqual(args[:2], ['-i', 'GPU-granted-uuid'])

    def test_excess_visible_devices_reject_before_server_start(self):
        self.env['DEVICE_COUNT'] = '2'
        result = self.launch()
        self.assertEqual(result.returncode, 69, result.stderr)
        self.assertFalse((self.root/'server.json').exists())

    def test_missing_scheduler_device_assignment_rejects(self):
        del self.env['CUDA_VISIBLE_DEVICES']
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root/'server.json').exists())

    @unittest.skipUnless(sys.platform == 'linux', 'node flock requires Linux utilities')
    def test_physical_mode_uses_selected_card_and_shared_node_lock(self):
        result = self.launch('compute-node')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((self.root/'server.json').read_text())['cvd'], '4')
        self.assertTrue((self.root/'locks/physical-gpu-4.flock').exists())
        for args in map(json.loads, self.log.read_text().splitlines()):
            self.assertEqual(args[:2], ['-i', '4'])

    @unittest.skipUnless(sys.platform == 'linux', 'node flock requires Linux utilities')
    def test_busy_physical_lock_fails_promptly_and_exit_releases_lock(self):
        locks = self.root / 'locks'
        locks.mkdir()
        with (locks / 'physical-gpu-4.flock').open('a') as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.launch('compute-node')
            self.assertEqual(result.returncode, 75, result.stderr)
            self.assertFalse((self.root/'server.json').exists())
            fcntl.flock(held, fcntl.LOCK_UN)
            result = self.launch('compute-node')
            self.assertEqual(result.returncode, 0, result.stderr)
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)

    @unittest.skipUnless(sys.platform == 'linux', 'protocol loader requires Bash mapfile')
    def test_each_family_loads_its_own_frozen_protocol(self):
        for family in (*FAMILIES, ROOT/'task_profiles/_shared/references'):
            result = subprocess.run(['bash', '-c',
                'source "$1"; printf "%s\\n" "$USER_MODEL" "$JUDGE_MODEL" "$MAX_TOKENS_AGENT" "$MAX_TOKENS_USER" "$MAX_TOKENS_JUDGE" "$TAU_EXTERNAL_EXTRA_BODY" "$MAX_STEPS" "$TIMEOUT" "$MAX_RETRIES" "$MAX_CONCURRENCY"',
                '_', str(family/'tau_protocol_env.sh')],
                env={**os.environ, 'USER_MODEL':'wrong', 'MAX_CONCURRENCY':'99'},
                capture_output=True, text=True, check=True)
            path = family/'tau_external_protocol.json'
            if not path.exists():
                path = family/'tau_protocol.json'
            descriptor=json.loads(path.read_text())
            keys = ('user_model', 'judge_model', 'max_tokens_agent', 'max_tokens_user', 'max_tokens_judge',
                    'external_request_extra_body', 'max_steps', 'task_timeout_seconds', 'max_retries', 'task_concurrency')
            expected = [json.dumps(descriptor[k], separators=(',', ':')) if isinstance(descriptor[k], dict)
                        else str(descriptor[k]) for k in keys]
            self.assertEqual(result.stdout.splitlines(), expected)

    def test_protocol_and_loader_are_single_sources(self):
        shared = ROOT/'task_profiles/_shared/references'
        self.assertEqual((FAMILIES[0]/'tau_external_protocol.json').resolve(), shared/'tau_protocol.json')
        for family in FAMILIES:
            self.assertEqual((family/'tau_protocol_env.sh').resolve(), shared/'tau_protocol_env.sh')

    @unittest.skipUnless(sys.platform == 'linux', 'actual wrappers require Bash 4.4+')
    def test_hostname_and_http_response_do_not_bypass_exact_served_alias(self):
        self.executable('curl', '''
import json,os
print(json.dumps({'data':[{'id':os.environ['RESPONSE_ALIAS']}]}))
''')
        for index, family in enumerate(FAMILIES):
            source = (family/'run_tau_clean_tools_accounted_host.sh').read_text()
            readiness = source[source.index('readiness_checks=300'):source.index('TASK_PLAN=')]
            for alias in ('wrong-model', 'expected-request'):
                with self.subTest(family=family, alias=alias):
                    marker = self.root/f'{index}-{alias}.allowed'
                    script = ('set -euo pipefail\nPORTS=(9001); GPUS=(0);\n'+readiness+
                              '\ntouch "$ALLOWED"\n')
                    result = subprocess.run(['bash', '-c', script], env={**self.env,
                        'HOST_NODE': 'published-host', 'USE_PRELAUNCHED_VLLM': 'true',
                        'LOGDIR': str(self.root), 'PY_TAU': sys.executable,
                        'SERVED_MODEL': 'expected-request', 'RESPONSE_ALIAS': alias,
                        'ALLOWED': str(marker)}, capture_output=True, text=True, timeout=5)
                    self.assertEqual(marker.exists(), alias == 'expected-request', result.stderr)
                    if alias != 'expected-request':
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn('different model', result.stderr)

    @unittest.skipUnless(sys.platform == 'linux', 'requires Linux process identity')
    def test_missing_tau_lease_never_releases_driver(self):
        sys.path.insert(0, str(ROOT/'lib'))
        self.addCleanup(sys.path.remove, str(ROOT/'lib'))
        from tau_driver import launch
        marker = self.root/'must-not-execute'
        with (self.root/'test.flock').open('a') as held:
            with self.assertRaisesRegex(ValueError, 'lease is missing'):
                launch(self.root, 'missing', held.fileno(), [sys.executable, '-c',
                    'from pathlib import Path; Path('+repr(str(marker))+').touch()'])
        self.assertFalse(marker.exists())

    @unittest.skipUnless(sys.platform == 'linux', 'node launch requires Bash mapfile')
    def test_changed_snapshot_is_rejected_before_loading_model(self):
        config = self.area/'model/config.json'
        config.chmod(0o600)
        config.write_text('changed snapshot')
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('snapshot changed before launch', result.stderr)
        self.assertFalse((self.root/'server.json').exists())

    def test_candidate_snapshot_is_private_and_rejects_links(self):
        sys.path.insert(0, str(ROOT/'lib'))
        self.addCleanup(sys.path.remove, str(ROOT/'lib'))
        import tau_candidate
        source = self.root/'candidate'
        source.mkdir()
        (source/'config.json').write_text('{}')
        area = tau_candidate.prepare(self.root, source, source)
        self.assertTrue(area.is_relative_to(self.root/'host_control'))
        (source/'config.json').write_text('changed')
        self.assertEqual((area/'model/config.json').read_text(), '{}')
        self.assertEqual((area/'model/config.json').stat().st_mode & 0o222, 0)
        (source/'link').symlink_to(self.root/'calls.jsonl')
        with self.assertRaises((ValueError, SystemExit)):
            tau_candidate.prepare(self.root, source, source)
        # P0-5 / P2: snapshot.json must have no group/world write bits (0600) and cleanup removes snapshot.
        self.assertEqual((area / 'snapshot.json').stat().st_mode & 0o022, 0)
        tau_candidate.cleanup_area(self.root, area)
        self.assertFalse(area.exists())
        with self.assertRaises(ValueError):
            tau_candidate.cleanup_area(self.root, source)

    def test_docker_cleanup_failure_exits_70_and_writes_marker(self):
        # Fake docker binary where `rm -f` fails and `inspect` still reports the container alive.
        self.executable('docker', '''
import sys
if sys.argv[1:3] == ['rm', '-f']:
 sys.exit(1)
if sys.argv[1:2] == ['inspect']:
 sys.exit(0)
sys.exit(0)
''')
        source = (FAMILIES[0] / 'run_tau_clean_tools_accounted_host.sh').read_text()
        cleanup = source[source.index('declare -a vllm_pids=()'):
                         source.index("trap 'exit 129' HUP") + len("trap 'exit 129' HUP")]
        gate = self.root / 'gate_worker'
        script = (
            'set -euo pipefail\nsource "$1"\n'
            'TAU_DOCKER_CONTAINERS=(pt_tau_stuck_container)\n'
            + cleanup + '\nexit 0\n'
        )
        res = subprocess.run(
            ['bash', '-c', script, '_', str(ROOT / 'lib/backends/scheduler.sh')],
            env={
                **self.env,
                'SITE_BACKEND': 'local',
                'HARNESS_ROOT': str(ROOT),
                'RUN_DIR': str(self.root),
                'RUN_ID': 'test',
                'TAU_QUOTA_GATE': str(gate),
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 70, res.stdout + res.stderr)
        self.assertTrue(Path(f'{gate}.cleanup_failed').is_file())

        # Simultaneous Docker rm + inspect daemon failure (not "No such container") must ALSO exit 70!
        self.executable('docker', '''
import sys
print("Cannot connect to the Docker daemon", file=sys.stderr)
sys.exit(1)
''')
        gate2 = self.root / 'gate_worker_daemon_err'
        res2 = subprocess.run(
            ['bash', '-c', script, '_', str(ROOT / 'lib/backends/scheduler.sh')],
            env={
                **self.env,
                'SITE_BACKEND': 'local',
                'HARNESS_ROOT': str(ROOT),
                'RUN_DIR': str(self.root),
                'RUN_ID': 'test',
                'TAU_QUOTA_GATE': str(gate2),
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res2.returncode, 70, res2.stdout + res2.stderr)
        self.assertTrue(Path(f'{gate2}.cleanup_failed').is_file())

        # Docker missing socket ("no such file or directory") MUST NOT be mistaken for "No such container"!
        self.executable('docker', '''
import sys
print("Cannot connect to the Docker daemon at unix:///var/run/docker.sock. dial unix /var/run/docker.sock: connect: no such file or directory", file=sys.stderr)
sys.exit(1)
''')
        gate3 = self.root / 'gate_worker_socket_err'
        res3 = subprocess.run(
            ['bash', '-c', script, '_', str(ROOT / 'lib/backends/scheduler.sh')],
            env={
                **self.env,
                'SITE_BACKEND': 'local',
                'HARNESS_ROOT': str(ROOT),
                'RUN_DIR': str(self.root),
                'RUN_ID': 'test',
                'TAU_QUOTA_GATE': str(gate3),
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res3.returncode, 70, res3.stdout + res3.stderr)
        self.assertTrue(Path(f'{gate3}.cleanup_failed').is_file())

        # Explicit "Error response from daemon: No such container: ..." confirms absence -> exit 0, no marker!
        self.executable('docker', '''
import sys
if sys.argv[1:3] == ['rm', '-f']:
 print("Error response from daemon: No such container: pt_tau_stuck_container", file=sys.stderr)
 sys.exit(1)
if sys.argv[1:2] == ['inspect']:
 print("Error response from daemon: No such container: pt_tau_stuck_container", file=sys.stderr)
 sys.exit(1)
sys.exit(0)
''')
        gate4 = self.root / 'gate_worker_absent_ok'
        res4 = subprocess.run(
            ['bash', '-c', script, '_', str(ROOT / 'lib/backends/scheduler.sh')],
            env={
                **self.env,
                'SITE_BACKEND': 'local',
                'HARNESS_ROOT': str(ROOT),
                'RUN_DIR': str(self.root),
                'RUN_ID': 'test',
                'TAU_QUOTA_GATE': str(gate4),
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res4.returncode, 0, res4.stdout + res4.stderr)
        self.assertFalse(Path(f'{gate4}.cleanup_failed').exists())

if __name__ == '__main__':
    unittest.main()
