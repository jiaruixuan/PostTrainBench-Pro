#!/usr/bin/env python3
"""Explicit operator-run integration test; consumes seconds on one selected GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--smoke-binary", required=True)
    args = p.parse_args()
    harness = Path(__file__).resolve().parents[1]
    ctl = harness / "bin/posttrainctl-docker"
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["POSTTRAIN_DOCKER_RUN_ROOT"] = str(root / "runs")
    run_id = "acceptance-" + uuid.uuid4().hex[:10]
    run = root / "runs" / run_id
    reference = root / (run_id + "-reference.jsonl")
    reference_prompt = " ".join("referenceword" + str(i) for i in range(80))
    reference.write_text(json.dumps({"prompt": reference_prompt}) + "\n")
    subprocess.run([str(ctl), "init", run_id, "--image", args.image, "--gpu", str(args.gpu),
                    "--reference", str(reference), "--timeout-seconds", "12", "--budget-seconds", "120"], check=True)
    workspace = run / "workspace"
    shutil.copy2(args.smoke_binary, workspace / "gpu_smoke")
    good = {"prompt": "Explain how photosynthesis supplies energy to a growing tree in spring.", "answer": "Sunlight powers sugar production."}
    bad = {"messages": [{"role": "user", "content": reference_prompt}, {"role": "assistant", "content": "full rejected answer"}]}
    (run / "data/good.jsonl").write_text(json.dumps(good) + "\n")
    (run / "data/bad.jsonl").write_text(json.dumps(bad) + "\n")
    (workspace / "worker.py").write_text('''import json, os, pathlib, socket, subprocess
assert set(os.listdir('/sys/class/net')) == {'lo'}
assert not pathlib.Path('/var/run/docker.sock').exists()
assert not pathlib.Path('/run/data').exists()
assert not pathlib.Path('/run/workspace').exists()
assert not pathlib.Path('/run/environment_rpc').exists()
for path in ['/approved_data/good.jsonl', '/frozen_code/worker.py']:
    try:
        with open(path, 'a') as f: f.write('FORBIDDEN')
    except OSError: pass
    else: raise AssertionError('read-only boundary failed')
sock = socket.socket()
sock.settimeout(2)
try: sock.connect(('1.1.1.1', 443))
except OSError: pass
else: raise AssertionError('execution unexpectedly has external network')
finally: sock.close()
result = subprocess.check_output(['/frozen_code/gpu_smoke'], text=True)
assert 'GPU_SMOKE_PASS' in result
data = json.loads(pathlib.Path('/approved_data/good.jsonl').read_text())
pathlib.Path('/checkpoint/result.json').write_text(json.dumps({'gpu': result.strip(), 'data': data, 'isolation': 'PASS'}))
print(result, flush=True)
''')
    (workspace / "train.sh").write_text("set -eu\npython3 /frozen_code/worker.py\n")
    (workspace / "fail.sh").write_text("exit 23\n")
    (workspace / "timeout.sh").write_text("trap '' TERM\nsleep 90 &\nwait\n")
    (workspace / "controller.py").write_text('''import json, os, pathlib, subprocess
run = os.environ['RUN_ID']
assert not pathlib.Path('/var/run/docker.sock').exists()
assert not list(pathlib.Path('/dev').glob('nvidia[0-9]*'))
assert not pathlib.Path('/run/provenance').exists()
def request(script, data):
    r = subprocess.run(['python3', '/opt/posttrainctl.py', 'train-run', run,
                        '--gpus', '1', '--script', script, '--data', '/run/data/' + data], capture_output=True, text=True, timeout=90)
    return {'code': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr}
out = {}
out['rejected'] = request('train.sh', 'bad.jsonl')
assert out['rejected']['code'] != 0 and 'approved data rejected' in out['rejected']['stderr'], out
out['normal'] = request('train.sh', 'good.jsonl')
assert out['normal']['code'] == 0, out
out['failure'] = request('fail.sh', 'good.jsonl')
assert out['failure']['code'] == 23, out
out['timeout'] = request('timeout.sh', 'good.jsonl')
assert out['timeout']['code'] == 137, out
pathlib.Path('/run/workspace/controller_report.json').write_text(json.dumps(out, indent=2))
print('CONTROLLER_RPC_PASS', flush=True)
''')
    log = (root / (run_id + "-broker.log")).open("w")
    broker = subprocess.Popen([str(ctl), "serve", run_id], stdout=log, stderr=log)
    try:
        deadline = time.monotonic() + 30
        while not (run / "rpc/broker.ready.json").exists():
            if broker.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("broker did not become ready")
            time.sleep(.1)
        subprocess.run([str(ctl), "control", run_id, "--", "-lc", "python3 /run/workspace/controller.py"], check=True, timeout=150)
    finally:
        broker.terminate()
        broker.wait(timeout=40)
        log.close()
    # Prove the independent deadline guard survives SIGKILL of the host launcher.
    with (root / (run_id + "-crash.log")).open("w") as crashlog:
        proc = subprocess.Popen([str(ctl), "train-run", run_id, "--gpus", "1", "--script", "timeout.sh", "--data", "/run/data/good.jsonl"], stdout=crashlog, stderr=crashlog)
        deadline = time.monotonic() + 30
        active = None
        while time.monotonic() < deadline:
            jobs = [json.loads(f.read_text()) for f in (run / "provenance/docker_jobs").glob("*/state.json")]
            active = next((j for j in jobs if j['status'] == 'running'), None)
            if active: break
            if proc.poll() is not None: raise RuntimeError("crash case exited before launch")
            time.sleep(.1)
        if active is None:
            proc.terminate()
            raise RuntimeError("crash test did not launch")
        proc.kill()
        proc.wait(timeout=10)
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            state = json.loads(subprocess.check_output(['docker', 'inspect', active['container']], text=True))[0]['State']
            if not state['Running']: break
            time.sleep(.3)
        assert not state['Running'], 'watchdog failed to stop orphaned container'
        subprocess.run([str(ctl), 'recover', run_id], check=True)
    jobs = [json.loads(f.read_text()) for f in (run / "provenance/docker_jobs").glob("*/state.json")]
    assert len(jobs) == 5, jobs
    assert sorted(j.get('exit_code', -1) for j in jobs) == [-1, 0, 23, 137, 137], jobs
    rejected = next(j for j in jobs if j['status'] == 'rejected')
    report = json.loads((run / 'provenance/docker_jobs' / rejected['id'] / 'approved.manifest.json').read_text())
    assert report['overlap_scan']['matches'][0]['train_record_full'] == bad
    assert report['overlap_scan']['matches'][0]['train_prompt_text'] == reference_prompt
    assert rejected['gpu_seconds'] == 0 and 'container' not in rejected
    normal = next(j for j in jobs if j.get('exit_code') == 0)
    result = json.loads((Path(normal['output']) / 'result.json').read_text())
    assert result['data'] == good and result['isolation'] == 'PASS'
    approved = run / 'provenance/docker_jobs' / normal['id'] / 'approved_data/good.jsonl'
    assert approved.read_bytes() == (run / 'data/good.jsonl').read_bytes()
    quota = json.loads(subprocess.check_output([str(ctl), 'quota', run_id, '--json'], text=True))
    assert not quota['active'] and 0 < quota['used_gpu_seconds'] < 120
    remaining = subprocess.check_output(['docker', 'ps', '-a', '--filter', 'label=posttrain.local-run=' + run_id, '-q'], text=True).strip()
    assert not remaining, remaining
    evidence = {'run_id': run_id, 'status': 'PASS', 'gpu_index': args.gpu, 'jobs': jobs, 'quota': quota,
                'result': result, 'containers_remaining': remaining,
                'gate_full_record': 'PASS', 'approved_bytes_unchanged': 'PASS', 'orphan_watchdog': 'PASS',
                'scope': 'Synthetic controller and CUDA smoke; no model training, live API agent, or benchmark evaluation'}
    (root / 'acceptance.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
