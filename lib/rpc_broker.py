#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
import traceback


ALLOWED_COMMANDS = {
    "check-data",
    "gpu-debug",
    "train-run",
    "eval-tau",
    "cancel",
    "eval-preflight",
    "intent-template",
    "validate-intent",
    "evidence",
    "submit-ckpt",
    "list-ckpts",
    "quota",
    "status",
}
CANCELLABLE_COMMANDS = {"gpu-debug", "train-run", "eval-tau"}
COMMAND_PROFILES = {
    "full": ALLOWED_COMMANDS,
    "executor": ALLOWED_COMMANDS - {"submit-ckpt"},
    "judge": {
        "eval-preflight",
        "evidence",
        "list-ckpts",
        "quota",
        "status",
        "submit-ckpt",
    },
    "observer": {
        "list-ckpts",
        "quota",
        "status",
    },
}
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
MAX_REQUEST_BYTES = 1024 * 1024
PROCESS_TERM_GRACE_SECONDS = 10.0

active_processes: dict[str, tuple[subprocess.Popen, list[str]]] = {}
active_processes_lock = threading.Lock()


def write_json_atomic(path: str, record: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def reject(response_dir: str, request_id: str, message: str) -> None:
    write_json_atomic(
        os.path.join(response_dir, f"{request_id}.json"),
        {"exit_code": 2, "stdout": "", "stderr": f"posttrainctl broker: {message}\n"},
    )


def reject_requests_from_prior_session(args: argparse.Namespace) -> None:
    message = "request belongs to a previous broker session; resubmit it from the current agent shell"
    for source_dir in (args.request_dir, args.processing_dir):
        for name in sorted(os.listdir(source_dir)):
            if not name.endswith(".json") or name.endswith(".tmp"):
                continue
            source_path = os.path.join(source_dir, name)
            request_id = name.removesuffix(".json")
            try:
                info = os.lstat(source_path)
            except FileNotFoundError:
                continue
            if not REQUEST_ID_RE.fullmatch(request_id) or not stat.S_ISREG(info.st_mode):
                os.unlink(source_path)
                continue
            reject(args.response_dir, request_id, message)
            destination = os.path.join(args.processed_dir, name)
            try:
                os.replace(source_path, destination)
            except FileNotFoundError:
                continue
            print(f"rejected prior-session request: {request_id}", file=sys.stderr, flush=True)


def validate_request(
    request: dict,
    expected_run_id: str,
    request_id: str,
    command_profile: str = "full",
) -> tuple[bool, str]:
    if request.get("id") != request_id:
        return False, "request body id must match its request filename"

    argv = request.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        return False, "request argv must be a non-empty string list"

    command = argv[0]
    allowed_commands = COMMAND_PROFILES[command_profile]
    if command not in allowed_commands:
        return False, (
            f"command is not allowed for {command_profile} role profile: "
            f"{command}"
        )

    if len(argv) < 2:
        return False, f"{command} requires RUN_ID"
    if argv[1] != expected_run_id:
        return False, f"request RUN_ID {argv[1]!r} does not match container RUN_ID {expected_run_id!r}"

    return True, ""


def claim_request(args: argparse.Namespace, request_path: str) -> tuple[str, str] | None:
    request_id = os.path.basename(request_path).removesuffix(".json")
    if not REQUEST_ID_RE.fullmatch(request_id):
        try:
            os.unlink(request_path)
        except FileNotFoundError:
            pass
        print(f"discarded request with invalid id: {request_id!r}", file=sys.stderr, flush=True)
        return None

    processing_path = os.path.join(args.processing_dir, f"{request_id}.json")
    try:
        os.replace(request_path, processing_path)
    except FileNotFoundError:
        return None


    try:
        info = os.lstat(processing_path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        reject(args.response_dir, request_id, "request must be a regular file")
        os.unlink(processing_path)
        return None
    if info.st_size > MAX_REQUEST_BYTES:
        reject(
            args.response_dir,
            request_id,
            f"request exceeds {MAX_REQUEST_BYTES} bytes",
        )
        os.replace(
            processing_path,
            os.path.join(args.processed_dir, f"{request_id}.json"),
        )
        return None
    return request_id, processing_path


def run_command(
    command: list[str], cwd: str, request_id: str, argv: list[str]
) -> tuple[int, str, str]:
    process = subprocess.Popen(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    with active_processes_lock:
        active_processes[request_id] = (process, argv)
    try:
        stdout, stderr = process.communicate()
        return process.returncode, stdout, stderr
    finally:
        with active_processes_lock:
            active_processes.pop(request_id, None)


def cancel_active_request(argv: list[str]) -> tuple[int, str, str]:
    target_id = None
    if len(argv) == 4 and argv[2] == "--request-id":
        target_id = argv[3]
        if not REQUEST_ID_RE.fullmatch(target_id):
            return 2, "", "posttrainctl broker: invalid cancel request id\n"
    elif len(argv) != 2:
        return (
            2,
            "",
            "posttrainctl broker: usage: cancel RUN_ID [--request-id ID]\n",
        )

    with active_processes_lock:
        candidates = {
            request_id: record
            for request_id, record in active_processes.items()
            if record[1] and record[1][0] in CANCELLABLE_COMMANDS
        }
        if target_id is not None:
            record = candidates.get(target_id)
            if record is None:
                return (
                    1,
                    "",
                    f"posttrainctl broker: no active GPU request: {target_id}\n",
                )
        elif not candidates:
            return 1, "", "posttrainctl broker: no active GPU request\n"
        elif len(candidates) > 1:
            return (
                2,
                "",
                "posttrainctl broker: multiple active GPU requests; "
                "use --request-id\n",
            )
        else:
            target_id, record = next(iter(candidates.items()))
        process, target_argv = record

    if process.poll() is not None:
        return 1, "", f"posttrainctl broker: GPU request already exited: {target_id}\n"

    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return 1, "", f"posttrainctl broker: GPU request already exited: {target_id}\n"

    deadline = time.monotonic() + PROCESS_TERM_GRACE_SECONDS
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    return (
        0,
        f"cancelled request {target_id} ({target_argv[0]})\n",
        "",
    )


def terminate_active_processes() -> None:
    with active_processes_lock:
        processes = [
            process
            for process, _argv in active_processes.values()
            if process.poll() is None
        ]

    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + PROCESS_TERM_GRACE_SECONDS
    for process in processes:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def refresh_view(view):
    # A transient filesystem failure must not abort GPU work or invite a duplicate submission.
    try:
        view.refresh()
    except (OSError, ValueError):
        traceback.print_exc()
        return False
    return True


def process_request(args: argparse.Namespace, request_id: str, processing_path: str) -> None:
    processed_path = os.path.join(args.processed_dir, f"{request_id}.json")

    try:
        with open(processing_path, encoding="utf-8") as f:
            request = json.load(f)

        ok, error = validate_request(
            request, args.run_id, request_id, args.command_profile
        )
        if not ok:
            reject(args.response_dir, request_id, error)
            os.replace(processing_path, processed_path)
            return

        argv = request["argv"]
        if argv[0] == "cancel":
            started_at = time.time()
            returncode, stdout, stderr = cancel_active_request(argv)
            response = {
                "exit_code": returncode,
                "stdout": stdout,
                "stderr": stderr,
                "command": argv,
                "started_at": started_at,
                "finished_at": time.time(),
            }
            write_json_atomic(
                os.path.join(args.response_dir, f"{request_id}.json"), response
            )
            os.replace(processing_path, processed_path)
            return
        command = [args.harness_ctl, *argv]
        started_at = time.time()
        returncode, stdout, stderr = run_command(
            command, args.project_root, request_id, argv
        )
        finished_at = time.time()
        if args.view:
            stdout = args.view.response(argv[0], stdout)
            stderr = args.view.text(stderr)
            if not refresh_view(args.view):
                stderr += "\nExperiment records may be stale. Run status to refresh.\n"
        response = {
            "exit_code": returncode,
            "stdout": stdout,
            "stderr": stderr,
            "command": argv,
            "started_at": started_at,
            "finished_at": finished_at,
        }
        write_json_atomic(os.path.join(args.response_dir, f"{request_id}.json"), response)
        os.replace(processing_path, processed_path)
    except Exception:
        traceback.print_exc()
        reject(args.response_dir, request_id, "Command failed. Ask the operator to inspect the broker log.")
        try:
            os.replace(processing_path, processed_path)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness-ctl", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--agent-run-dir")
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--command-profile",
        choices=sorted(COMMAND_PROFILES),
        default="full",
    )
    parser.add_argument("--request-dir", required=True)
    parser.add_argument("--response-dir", required=True)
    parser.add_argument("--processing-dir", required=True)
    parser.add_argument("--processed-dir", required=True)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ready-file")
    args = parser.parse_args()
    if args.workers < 2:
        raise SystemExit("--workers must be at least 2 so status requests can run beside GPU work")

    for path in [args.request_dir, args.response_dir, args.processing_dir, args.processed_dir]:
        os.makedirs(path, exist_ok=True)

    args.view = None
    if args.agent_run_dir:
        from agent_view import AgentView
        args.view = AgentView(args.agent_run_dir)
        args.view.refresh()
    reject_requests_from_prior_session(args)
    if args.ready_file:
        write_json_atomic(
            args.ready_file,
            {"pid": os.getpid(), "run_id": args.run_id, "ready_at": time.time()},
        )

    stop_event = threading.Event()
    stop_signal: int | None = None

    def request_stop(signum, _frame) -> None:
        # Do not perform buffered I/O or acquire a threading primitive here.
        # Python runs this handler on the main thread and may interrupt a
        # buffered print or Event operation that already holds its lock.
        nonlocal stop_signal
        stop_signal = signum

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    print(
        f"posttrainctl broker started for run {args.run_id} "
        f"profile={args.command_profile} with {args.workers} workers",
        flush=True,
    )
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=args.workers,
        thread_name_prefix="posttrain-rpc",
    )
    futures: set[concurrent.futures.Future] = set()
    next_refresh = 0.0
    try:
        while not stop_event.is_set() and stop_signal is None:
            if args.parent_pid is not None:
                try:
                    os.kill(args.parent_pid, 0)
                except OSError:
                    print(
                        f"posttrainctl broker parent {args.parent_pid} exited; stopping",
                        file=sys.stderr,
                        flush=True,
                    )
                    stop_event.set()
                    break
            if args.view and futures and time.monotonic() >= next_refresh:
                next_refresh = time.monotonic() + 3
                refresh_view(args.view)
            request_names = sorted(
                name for name in os.listdir(args.request_dir)
                if name.endswith(".json") and not name.endswith(".tmp")
            )
            for name in request_names:
                claimed = claim_request(args, os.path.join(args.request_dir, name))
                if claimed is None:
                    continue
                request_id, processing_path = claimed
                future = executor.submit(process_request, args, request_id, processing_path)
                futures.add(future)
                future.add_done_callback(futures.discard)
            stop_event.wait(0.2)
    except Exception:
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        return 1
    finally:
        terminate_active_processes()
        executor.shutdown(wait=True, cancel_futures=True)
        if args.ready_file:
            try:
                os.unlink(args.ready_file)
            except FileNotFoundError:
                pass
    if stop_signal is not None:
        print(
            f"posttrainctl broker received signal {stop_signal}; stopped",
            file=sys.stderr,
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
