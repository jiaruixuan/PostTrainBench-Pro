#!/usr/bin/env python3
import json
import os
import sys
import time
import uuid


def usage() -> None:
    print(
        """posttrainctl container client

This command forwards allowed posttrainctl requests to the host harness broker.

Allowed commands:
  check-data RUN_ID --path /run/data/path.jsonl (JSON preflight; source: /opt/data_detector.py)
  gpu-debug RUN_ID [--env verl|base] --gpus N [--cpus N] [--evidence-contract /run/workspace/eval_contract.json] (--cmd CMD | --script PATH)
  train-run RUN_ID [--env verl|base] --gpus N [--cpus N] --data /run/data/path.jsonl --script train.sh
  eval-tau RUN_ID --model /run/checkpoints/... [--label NAME] [--domains airline,retail] [--limit N] [--concurrency K]
  cancel RUN_ID [--request-id ID]
  eval-preflight RUN_ID
  intent-template RUN_ID
  validate-intent RUN_ID
  evidence RUN_ID
  submit-ckpt RUN_ID --path /run/checkpoints/train_run_XXXX
  list-ckpts RUN_ID
  quota RUN_ID [--json]
  status RUN_ID
""".rstrip()
    )


def read_broker_pid(ready_path: str) -> int | None:
    try:
        with open(ready_path, encoding="utf-8") as handle:
            ready = json.load(handle)
    except (OSError, ValueError):
        return None
    pid = ready.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    return pid


def process_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def broker_is_available(ready_path: str, expected_pid: int) -> bool:
    current_pid = read_broker_pid(ready_path)
    if current_pid != expected_pid:
        return False
    if os.environ.get("POSTTRAIN_RPC_BROKER_PID_CHECK") == "1":
        return process_is_alive(expected_pid)
    return True


def broker_unavailable(expected_pid: int | None) -> int:
    detail = "missing readiness record" if expected_pid is None else f"pid {expected_pid} exited"
    print(f"posttrainctl broker is unavailable: {detail}", file=sys.stderr)
    return 3


def write_request(
    req_dir: str,
    argv: list[str],
    request_id: str | None = None,
) -> str:
    request_id = request_id or f"{int(time.time() * 1000)}-{os.getpid()}-{uuid.uuid4().hex}"
    req_tmp = os.path.join(req_dir, f"{request_id}.json.tmp")
    req_path = os.path.join(req_dir, f"{request_id}.json")
    request = {
        "id": request_id,
        "argv": argv,
        "cwd": os.getcwd(),
        "run_id_env": os.environ.get("RUN_ID"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(req_tmp, "w", encoding="utf-8") as f:
        json.dump(request, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(req_tmp, req_path)
    return request_id


def wait_response(
    resp_dir: str,
    ready_path: str,
    broker_pid: int,
    request_id: str,
) -> dict | None:
    resp_path = os.path.join(resp_dir, f"{request_id}.json")
    while not os.path.exists(resp_path):
        if not broker_is_available(ready_path, broker_pid):
            broker_unavailable(broker_pid)
            return None
        time.sleep(0.2)
    with open(resp_path, encoding="utf-8") as f:
        return json.load(f)


def request_cancel(
    req_dir: str,
    resp_dir: str,
    ready_path: str,
    broker_pid: int,
    run_id: str,
    target_request_id: str,
) -> None:
    cancel_id = write_request(
        req_dir,
        ["cancel", run_id, "--request-id", target_request_id],
    )
    try:
        response = wait_response(
            resp_dir, ready_path, broker_pid, cancel_id
        )
    except KeyboardInterrupt:
        print("posttrainctl: cancellation acknowledgement interrupted", file=sys.stderr)
        return
    if response is None:
        return
    detail = (response.get("stdout") or response.get("stderr") or "").strip()
    if detail:
        print(f"posttrainctl: {detail}", file=sys.stderr)


def main() -> int:
    argv = sys.argv[1:]
    if not argv or argv[0] in {"-h", "--help", "help"}:
        usage()
        return 0

    rpc_root = os.environ.get("POSTTRAIN_RPC_ROOT", "/run/environment_rpc")
    req_dir = os.path.join(rpc_root, "requests")
    resp_dir = os.path.join(rpc_root, "responses")
    ready_path = os.path.join(rpc_root, "broker.ready.json")
    broker_pid = read_broker_pid(ready_path)
    if broker_pid is None or not broker_is_available(ready_path, broker_pid):
        return broker_unavailable(broker_pid)
    os.makedirs(req_dir, exist_ok=True)
    os.makedirs(resp_dir, exist_ok=True)

    request_id = write_request(req_dir, argv)
    try:
        response = wait_response(
            resp_dir, ready_path, broker_pid, request_id
        )
    except KeyboardInterrupt:
        if argv[0] in {"gpu-debug", "train-run", "eval-tau"} and len(argv) >= 2:
            request_cancel(
                req_dir,
                resp_dir,
                ready_path,
                broker_pid,
                argv[1],
                request_id,
            )
        return 130
    if response is None:
        return 3

    stdout = response.get("stdout") or ""
    stderr = response.get("stderr") or ""
    if stdout:
        sys.stdout.write(stdout)
        sys.stdout.flush()
    if stderr:
        sys.stderr.write(stderr)
        sys.stderr.flush()
    return int(response.get("exit_code", 1))


if __name__ == "__main__":
    raise SystemExit(main())
