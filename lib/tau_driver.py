"""Bind Tau's existing lease before releasing the shared execution gate."""
import os
from pathlib import Path
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from allocated_step import spawn_gated
from gpu_quota import active_dir, atomic_write_json, quota_lock, read_json
from process_identity import identity


def launch(run_dir, lease_id, lock_fd, command, **popen_options):
    if not lease_id or Path(lease_id).name != lease_id:
        raise ValueError('invalid Tau lease id')
    owner = identity(os.getpid())
    if owner is None:
        raise ValueError('Tau driver requires Linux process identity')
    child, observed, gate = spawn_gated(command, pass_fds=(lock_fd,), **popen_options)
    try:
        path = active_dir(run_dir) / (lease_id + '.json')
        with quota_lock(run_dir / 'provenance/gpu_quota.lock'):
            record = read_json(path, None)
            if record is None or record.get('pid') != os.getpid():
                raise ValueError('Tau lease is missing or belongs to another owner')
            record.update(owner_pid=os.getpid(), owner_start_ticks=owner['start_ticks'],
                          owner_host=socket.gethostname(), pgid=child.pid,
                          pgid_start_ticks=observed['start_ticks'], pgid_created_by_run=True,
                          exec_start_epoch=time.time(), reconcile_status='local_owner_active')
            atomic_write_json(path, record)
        os.write(gate, b'1')
    except BaseException:
        os.close(gate)
        child.wait()
        raise
    else:
        os.close(gate)
    return child
