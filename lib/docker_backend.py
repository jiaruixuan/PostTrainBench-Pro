#!/usr/bin/env python3
"""Opt-in local Docker executor. Does not load cluster config.local.sh.

Operator-owned configuration and broker stay on the host. Agent containers never
receive the Docker socket, references, quota records, or unapproved snapshots.
This initial backend supports script execution, not the full benchmark CLI.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import time
import uuid

HARNESS = Path(__file__).resolve().parents[1]
LABEL = "posttrain.local-run"


def call(argv, **kwargs):
    return subprocess.run([str(x) for x in argv], check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=kwargs.pop("timeout", 30), **kwargs).stdout.strip()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    with tmp.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text())


def docker_timestamp(value):
    # Docker uses RFC3339 nanoseconds; Python 3.10 accepts only microseconds.
    value = re.sub(r"(\.\d{6})\d+", r"\1", value)
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def run_path(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("invalid run id")
    root = Path(os.environ["POSTTRAIN_DOCKER_RUN_ROOT"]).resolve()
    return root / run_id


@contextlib.contextmanager
def lock(path):
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield handle


def gpu_lock_path(index):
    directory = Path(f"/tmp/posttrain-docker-gpu-locks-{os.getuid()}")
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_uid != os.getuid():
        raise RuntimeError("untrusted GPU lock directory")
    return directory / f"gpu-{index}.lock"


def inspect(name):
    result = subprocess.run(["docker", "inspect", name], capture_output=True,
                            text=True, timeout=30)
    if result.returncode:
        if "no such" in result.stderr.lower():
            return None
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)[0]


def base_args(name, image, run_id, network, cfg):
    return ["docker", "create", "--name", name, "--label", f"{LABEL}={run_id}",
            "--network", network, "--read-only", "--cap-drop=ALL",
            "--security-opt", "no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
            "--cpus", str(cfg["cpus"]), "--memory", cfg["memory"],
            "--memory-swap", cfg["memory"], "--pids-limit", "128",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=128m,mode=1777",
            "--log-driver", "json-file", "--log-opt", "max-size=1m",
            "--log-opt", "max-file=2", "--env", "HOME=/tmp",
            "--entrypoint", "/bin/bash"]


def mount(src, dst, readonly=True):
    if any(c in str(src) + dst for c in ",\n\r"):
        raise ValueError("unsupported bind path")
    return ["--mount", f"type=bind,src={src},dst={dst}" + (",readonly" if readonly else "")]


def gpu_args(index):
    # Manual binding is an explicit operator choice for hosts without Toolkit.
    # cgroup device access restricts the physical GPU, not just CUDA_VISIBLE_DEVICES.
    rows = call(["nvidia-smi", f"--id={index}",
                 "--query-gpu=uuid,mig.mode.current", "--format=csv,noheader"]).split(",")
    if len(rows) != 2 or rows[1].strip() != "Disabled":
        raise RuntimeError("GPU must be healthy with MIG disabled")
    args = []
    for path in [f"/dev/nvidia{index}", "/dev/nvidiactl", "/dev/nvidia-uvm"]:
        if not Path(path).is_char_device():
            raise RuntimeError(f"missing GPU device: {path}")
        args += ["--device", path]
    libraries = call(["ldconfig", "-p"])
    for soname in ["libcuda.so.1", "libnvidia-ml.so.1", "libnvidia-ptxjitcompiler.so.1", "libnvidia-nvvm.so.4"]:
        matches = [line.split("=>", 1)[1].strip() for line in libraries.splitlines()
                   if line.strip().startswith(soname + " ") and "x86-64" in line]
        if not matches:
            if soname == "libcuda.so.1":
                raise RuntimeError("libcuda unavailable")
            continue
        args += mount(Path(matches[0]).resolve(), "/opt/host-driver/" + soname)
    return args + ["--env", "LD_LIBRARY_PATH=/opt/host-driver",
                   "--env", "CUDA_VISIBLE_DEVICES=" + rows[0].strip()]


def common(function, args, env=None):
    effective = os.environ.copy()
    effective.update(MAX_APPROVED_DATA_BYTES=str(64 * 1024**2),
                     MAX_FROZEN_CODE_BYTES=str(128 * 1024**2),
                     FORBIDDEN_TRAIN_INPUT_SUFFIXES=".safetensors .bin .pt .pth .ckpt .npy .npz .parquet .arrow .zip .tar .gz .xz .pkl .pickle .sqlite")
    effective.update(env or {})
    return call(["bash", "-eu", "-c", 'source "$1"; shift; "$@"', "bash",
                 HARNESS / "lib/common.sh", function, *args], env=effective, timeout=120)


def verify_snapshot(root, manifest):
    for item in read(manifest)["files"]:
        path = root / item["path"]
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise RuntimeError("snapshot contains an invalid path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise RuntimeError("snapshot hash mismatch")


def configuration(root):
    return read(root / "docker_config.json")


def control_name(root):
    return "pt-control-" + hashlib.sha256(str(root).encode()).hexdigest()[:16]


def records(root):
    return [read(p) for p in sorted((root / "provenance/docker_jobs").glob("*/state.json"))]


def quota(root):
    cfg = configuration(root)
    jobs = records(root)
    # Pending/crashed jobs must be reconciled before admitting more GPU work.
    active = [j for j in jobs if j["status"] in {"reserved", "running"}]
    consumed = sum(j.get("gpu_seconds", 0) for j in jobs)
    return {"used_gpu_seconds": consumed, "remaining_gpu_seconds": max(0, cfg["budget_seconds"] - consumed),
            "active": active, "backend": "local-docker", "accounting": "reservation-to-confirmed-container-exit"}


def finish(root, job, code=None):
    obj = inspect(job["container"])
    if obj is None or obj["Config"]["Labels"].get(LABEL) != root.name:
        raise RuntimeError("cannot reconcile missing or foreign container; refusing to release reservation")
    state = obj["State"]
    if state["Running"] or state.get("Paused"):
        raise RuntimeError("cannot finalize a live container")
    if state["Status"] not in {"exited", "created", "dead"}:
        raise RuntimeError("unknown container state")
    end = time.time()
    if state["Status"] == "exited":
        end = docker_timestamp(state["FinishedAt"])
    elif code is None:
        code = 125
    job.update(status="finished", exit_code=state["ExitCode"] if code is None else code,
               end_epoch=end, gpu_seconds=max(0, end - job["reserved_epoch"]))
    job_dir = root / "provenance/docker_jobs" / job["id"]
    logs = subprocess.run(["docker", "logs", job["container"]], capture_output=True, timeout=30)
    (job_dir / "stdout.log").write_bytes(logs.stdout)
    (job_dir / "stderr.log").write_bytes(logs.stderr)
    write(job_dir / "container.json", obj)
    write(job_dir / "state.json", job)
    call(["docker", "rm", job["container"]])
    return job


def watchdog(root, job_id):
    job = read(root / "provenance/docker_jobs" / job_id / "state.json")
    while True:
        obj = inspect(job["container"])
        if obj is None:
            return 0
        if obj["Config"]["Labels"].get(LABEL) != root.name:
            raise RuntimeError("foreign container")
        if obj["State"]["Status"] in {"exited", "dead"}:
            return 0
        if time.time() >= job["deadline_epoch"]:
            if obj["State"]["Running"]:
                call(["docker", "kill", job["container"]])
            write(root / "provenance/docker_jobs" / job_id / "timeout.json", {"time": time.time()})
            return 0
        time.sleep(.2)


def train(root, args):
    cfg = configuration(root)
    if args.gpus != 1:
        raise ValueError("initial backend supports exactly one operator-selected GPU")
    with lock(root / "operation.lock"), lock(gpu_lock_path(cfg["gpu"])) as gpu_lock:
        q = quota(root)
        if q["active"]:
            raise RuntimeError("unfinished GPU reservation; run recover first")
        seconds = min(cfg["timeout_seconds"], q["remaining_gpu_seconds"])
        if seconds < 1:
            raise RuntimeError("GPU budget exhausted")
        script = Path(args.script)
        if script.is_absolute() or ".." in script.parts:
            raise ValueError("script must be workspace-relative")
        prefix = "/run/data/"
        if not args.data.startswith(prefix):
            raise ValueError("data must be under /run/data/")
        data = root / "data" / args.data[len(prefix):]
        if not data.resolve().is_relative_to((root / "data").resolve()):
            raise ValueError("data path escapes run")
        job_id = "job-" + uuid.uuid4().hex
        directory = root / "provenance/docker_jobs" / job_id
        directory.mkdir(parents=True)
        controller = inspect(control_name(root))
        paused = controller is not None and controller["State"]["Running"]
        if paused:
            call(["docker", "pause", control_name(root)])
        try:
            # Only one agent-visible writer exists, paused while freezing inputs.
            common("approve_data_snapshot", [data, directory / "approved_data", directory / "approved.manifest.json",
                                              *cfg["references"]],
                   {"LEAKAGE_REFERENCE_SPEC_CONFIG": str(root / "task_config.json"),
                    "LEAKAGE_REFERENCE_SPEC_RUN_DIR": str(root)})
            common("snapshot_workspace", [root / "workspace", directory / "frozen_code", directory / "source.manifest.json"])
            verify_snapshot(directory / "approved_data", directory / "approved.manifest.json")
            verify_snapshot(directory / "frozen_code", directory / "source.manifest.json")
            if not (directory / "frozen_code" / script).is_file():
                raise ValueError("script missing from frozen workspace")
        except BaseException as exc:
            write(directory / "state.json", {"id": job_id, "status": "rejected", "error": str(exc), "gpu_seconds": 0})
            raise
        finally:
            if paused:
                call(["docker", "unpause", control_name(root)])
        output = root / "checkpoints" / job_id
        output.mkdir()
        name = "pt-exec-" + uuid.uuid4().hex
        argv = base_args(name, cfg["image"], root.name, "none", cfg)
        argv += mount(directory / "frozen_code", "/frozen_code")
        argv += mount(directory / "approved_data", "/approved_data")
        argv += mount(output, "/checkpoint", False)
        argv += gpu_args(cfg["gpu"])
        argv += ["--workdir", "/frozen_code", "--env", "HF_HUB_OFFLINE=1", "--env", "TRANSFORMERS_OFFLINE=1",
                 cfg["image"], str(script)]
        # Create before reserve: no GPU process exists until docker start.
        call(argv)
        start = time.time()
        job = {"id": job_id, "status": "reserved", "container": name, "gpu": cfg["gpu"],
               "reserved_epoch": start, "deadline_epoch": start + seconds,
               "script": str(script), "output": str(output), "image": cfg["image"]}
        write(directory / "state.json", job)
        with (directory / "watchdog.log").open("w") as log:
            guard = subprocess.Popen([sys.executable, __file__, "_watchdog", root.name, job_id],
                                     start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                     pass_fds=(gpu_lock.fileno(),))
        try:
            call(["docker", "start", name])
            job["status"] = "running"
            write(directory / "state.json", job)
            while True:
                obj = inspect(name)
                if obj is None:
                    raise RuntimeError("execution container disappeared")
                if not obj["State"]["Running"]:
                    break
                if time.time() >= job["deadline_epoch"] or guard.poll() is not None:
                    call(["docker", "kill", name])
                    break
                time.sleep(.2)
        finally:
            obj = inspect(name)
            if obj and obj["State"]["Running"]:
                call(["docker", "kill", name])
            guard.wait(timeout=35)
            completed = finish(root, job)
        print(json.dumps(completed, indent=2))
        return completed["exit_code"]


def control(root, command):
    cfg = configuration(root)
    name = control_name(root)
    args = base_args(name, cfg["image"], root.name, "bridge", cfg)
    for child in ["workspace", "data"]:
        args += mount(root / child, "/run/" + child, False)
    args += mount(root / "checkpoints", "/run/checkpoints")
    args += mount(root / "rpc", "/run/environment_rpc")
    args += mount(root / "rpc/requests", "/run/environment_rpc/requests", False)
    args += mount(HARNESS / "lib/data_detector.py", "/opt/data_detector.py")
    args += mount(HARNESS / "lib/container_posttrainctl_client.py", "/opt/posttrainctl.py")
    args += ["--env", "RUN_ID=" + root.name, "--env", "POSTTRAIN_RPC_ROOT=/run/environment_rpc",
             "--workdir", "/run/workspace", cfg["image"], *command]
    call(args)
    try:
        return subprocess.call(["docker", "start", "-a", name]) or int(call(["docker", "inspect", "--format", "{{.State.ExitCode}}", name]))
    finally:
        call(["docker", "rm", "-f", name])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("run_id")
    init.add_argument("--image", required=True)
    init.add_argument("--gpu", required=True, type=int)
    init.add_argument("--reference", required=True, action="append")
    init.add_argument("--timeout-seconds", type=float, default=30)
    init.add_argument("--budget-seconds", type=float, default=300)
    init.add_argument("--cpus", type=float, default=2)
    init.add_argument("--memory", default="2g")
    init.add_argument("--task-config", help="Operator-owned reference prompt policy config")
    check = sub.add_parser("check-data")
    check.add_argument("run_id")
    check.add_argument("--path", required=True)
    tr = sub.add_parser("train-run")
    tr.add_argument("run_id")
    tr.add_argument("--gpus", type=int, required=True)
    tr.add_argument("--script", required=True)
    tr.add_argument("--data", required=True)
    for name in ["quota", "status", "recover", "serve"]:
        sp = sub.add_parser(name)
        sp.add_argument("run_id")
        if name == "quota":
            sp.add_argument("--json", action="store_true")
    ctl = sub.add_parser("control")
    ctl.add_argument("run_id")
    ctl.add_argument("argv", nargs=argparse.REMAINDER)
    wd = sub.add_parser("_watchdog")
    wd.add_argument("run_id")
    wd.add_argument("job_id")
    args = p.parse_args()
    root = run_path(args.run_id)
    if args.command == "init":
        for x in [args.timeout_seconds, args.budget_seconds, args.cpus]:
            if not math.isfinite(x) or x <= 0:
                raise ValueError("limits must be finite and positive")
        if args.gpu < 0:
            raise ValueError("GPU index must be nonnegative")
        sources = [Path(x).resolve(strict=True) for x in args.reference]
        if any(not x.is_file() for x in sources) or len({x.name for x in sources}) != len(sources):
            raise ValueError("references must be regular files with distinct basenames")
        image = call(["docker", "image", "inspect", args.image, "--format", "{{.Id}}"])
        root.mkdir(parents=True, exist_ok=False)
        for path in ["workspace", "data", "references", "checkpoints", "provenance/docker_jobs", "rpc/requests",
                     "rpc/responses", "rpc/processing", "rpc/processed"]:
            (root / path).mkdir(parents=True, exist_ok=True)
        refs = []
        for source in sources:
            destination = root / "references" / source.name
            shutil.copyfile(source, destination)
            refs.append(str(destination))
        cfg = dict(image=image, gpu=args.gpu, references=refs, timeout_seconds=args.timeout_seconds,
                   budget_seconds=args.budget_seconds, cpus=args.cpus, memory=args.memory)
        write(root / "docker_config.json", cfg)
        task_config = read(Path(args.task_config)) if args.task_config else {
            "data_policy": {"leakage_reference_paths": ["/run/references/" + x.name for x in sources]}}
        write(root / "task_config.json", task_config)
        print(root)
    elif args.command == "check-data":
        prefix = "/run/data/"
        if not args.path.startswith(prefix):
            raise ValueError("data must be under /run/data/")
        source = root / "data" / args.path[len(prefix):]
        if not source.resolve().is_relative_to((root / "data").resolve()):
            raise ValueError("data path escapes run")
        cfg = read(root / "docker_config.json")
        env = os.environ.copy()
        env["MAX_APPROVED_DATA_BYTES"] = str(64 * 1024**2)
        return subprocess.run([sys.executable, str(HARNESS / "lib/data_detector.py"),
                               "--check", str(source), "", "", args.path,
                               str(root / "task_config.json"), str(root), "--",
                               *cfg["references"]], env=env, check=False).returncode
    elif args.command == "train-run":
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
        return train(root, args)
    elif args.command in {"quota", "status"}:
        print(json.dumps(quota(root), indent=2))
    elif args.command == "recover":
        with lock(root / "operation.lock"):
            controller = inspect(control_name(root))
            if controller and controller["State"].get("Paused"):
                if controller["Config"]["Labels"].get(LABEL) != root.name:
                    raise RuntimeError("refusing to unpause a foreign container")
                call(["docker", "unpause", control_name(root)])
            for job in quota(root)["active"]:
                obj = inspect(job["container"])
                if obj is not None and obj["Config"]["Labels"].get(LABEL) != root.name:
                    raise RuntimeError("refusing to stop a foreign container")
                if obj and obj["State"]["Running"]:
                    call(["docker", "kill", job["container"]])
                print(json.dumps(finish(root, job)))
    elif args.command == "_watchdog":
        return watchdog(root, args.job_id)
    elif args.command == "control":
        cmd = args.argv
        if cmd[:1] == ["--"]:
            cmd = cmd[1:]
        return control(root, cmd or ["-lc", "sleep infinity"])
    elif args.command == "serve":
        def stop_server(signum, frame):
            raise KeyboardInterrupt(f"signal {signum}")
        signal.signal(signal.SIGTERM, stop_server)
        with lock(root / "broker.lock"):
            argv = [sys.executable, str(HARNESS / "lib/rpc_broker.py"),
                    "--harness-ctl", str(HARNESS / "bin/posttrainctl-docker"),
                    "--project-root", str(HARNESS), "--run-id", root.name,
                    "--agent-run-dir", str(root),
                    "--ready-file", str(root / "rpc/broker.ready.json"),
                    "--parent-pid", str(os.getpid())]
            for kind in ["request", "response", "processing", "processed"]:
                dirname = kind + "s" if kind in {"request", "response"} else kind
                argv += [f"--{kind}-dir", str(root / "rpc" / dirname)]
            proc = subprocess.Popen(argv)
            try:
                return proc.wait()
            except KeyboardInterrupt:
                return 130
            finally:
                proc.terminate()
                proc.wait(timeout=30)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            print(exc.stderr, file=sys.stderr)
        else:
            print(str(exc), file=sys.stderr)
        sys.exit(1)
