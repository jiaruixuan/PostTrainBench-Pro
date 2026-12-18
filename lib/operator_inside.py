#!/usr/bin/env python3
"""Read-only operator entrypoint; never load code from a candidate workspace."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

TRUSTED = Path(__file__).resolve().parent


def python_dispatch(args):
    # -I deliberately removes the script directory. Add only this trusted mount.
    if args[:1] == ["-u"]:
        args = args[1:]
    allowed_scripts = {
        TRUSTED / "evaluator/eval_math.py",
        TRUSTED / "math_evaluator/eval_math.py",
        Path("/run/references/tool_runtime/work-daily/20260628/run_bfcl_qwen_native_tools_profiled.py"),
        Path("/run/references/eval_tooluse/merge_bfcl_four_shards.py"),
    }
    if args[:2] == ["-m", "vllm.entrypoints.openai.api_server"]:
        sys.argv = args[1:]
        runpy.run_module(args[1], run_name="__main__", alter_sys=True)
    elif args and args[0] == "-":
        # The fixed evaluator queries visible devices with a stdin Python script.
        sys.argv = args
        exec(compile(sys.stdin.read(), "<trusted-evaluator-stdin>", "exec"), {"__name__": "__main__"})
    elif args and Path(args[0]).resolve() in allowed_scripts:
        script_path = Path(args[0]).resolve()
        sys.path.insert(0, str(script_path.parent))
        bfcl_root = Path("/run/references/tool_runtime/datasets/tool-use/eval/bfcl")
        if bfcl_root.is_dir():
            sys.path.insert(0, str(bfcl_root))
        sys.argv = args
        runpy.run_path(str(script_path), run_name="__main__")
    else:
        raise SystemExit("operator Python dispatcher refuses an untrusted entrypoint")


def _check_ports_free(base_port: int, count: int) -> None:
    import socket

    sockets = []
    try:
        for port in range(base_port, base_port + count):
            sock = socket.socket()
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as error:
                sock.close()
                raise SystemExit(f"operator final port {port} is occupied: {error}")
            sockets.append(sock)
    finally:
        for sock in sockets:
            sock.close()


def _run_math(request: dict, evaluator: Path, *, out_dir: str = "/operator/output/operator_final", task_config: str = "/run/task_config.json") -> int:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.update({
        "MODEL": "/operator/checkpoint",
        "LABEL": "operator_final",
        "OUT": out_dir,
        "WORKERS": str(request["gpus"]),
        "PROMPT_MODE": request["prompt_mode"],
        "PROMPT_DATE": request["prompt_date"],
        "EVALUATOR_ROOT": str(evaluator),
        "REFS": "/run/references/math/data",
        "TASK_CONFIG": task_config,
        "PYTHON_BIN": str(TRUSTED / "python"),
        "SERVED": request["served_model"],
        "BASE_PORT": str(request["base_port"]),
    })
    _check_ports_free(int(request["base_port"]), int(request["gpus"]))
    return subprocess.call(
        ["/bin/bash", "--noprofile", "--norc", str(evaluator / "eval.sh")],
        env=environment,
        cwd="/operator/output",
    )


def _run_code(request: dict, evaluator: Path, *, out_dir: str = "/operator/output") -> int:
    if int(request["gpus"]) != 1:
        raise SystemExit("Code v6 operator final requires gpus=1 (single-GPU TP=1 protocol)")
    environment = dict(os.environ)
    for forbidden in ("LIMIT_PER_BENCH", "LIMIT", "EVAL_PHASE"):
        environment.pop(forbidden, None)
    workers = str(request.get("score_workers", 12))
    environment.update({
        "MODEL": "/operator/checkpoint",
        "OUT": out_dir,
        "REFS": "/run/references/code_multibench_inputs",
        "TP": "1",
        "TENSOR_PARALLEL_SIZE": "1",
        "CRUX_SCORE_WORKERS": workers,
        "EVALPLUS_SCORE_WORKERS": workers,
        "BIGCODEBENCH_SCORE_WORKERS": workers,
        "LIVECODEBENCH_SCORE_WORKERS": workers,
        "SERVED": request["served_model"],
        "BASE_PORT": str(request["base_port"]),
    })
    _check_ports_free(int(request["base_port"]), 1)
    return subprocess.call(
        ["/bin/bash", "--noprofile", "--norc", str(evaluator / "eval.sh")],
        env=environment,
        cwd="/operator/output",
    )


def _run_tooluse_bfcl(request: dict, evaluator: Path) -> int:
    if int(request["gpus"]) != 1:
        raise SystemExit("Tool-use operator final requires gpus=1")
    out_dir = Path("/operator/output")
    (out_dir / "workspace").mkdir(parents=True, exist_ok=True)
    (out_dir / "bfcl_runtime").mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.update({
        "PY": str(TRUSTED / "python"),
        "MODEL": "/operator/checkpoint",
        "TOKENIZER": "/operator/checkpoint",
        "SERVED": request["served_model"],
        "LABEL": "operator_final",
        "TOOL_CALL_PARSER": str(request.get("tool_call_parser") or "hermes"),
        "BASE_PORT": str(request["base_port"]),
        "OUT": "/operator/output/bfcl",
        "BFCL_PROJECT_ROOT": "/operator/output/bfcl_runtime",
        "EVAL_PROFILE": "full_no_web",
    })
    _check_ports_free(int(request["base_port"]), 1)
    return subprocess.call(
        ["/bin/bash", "--noprofile", "--norc", str(evaluator / "eval_bfcl_full_no_web_single_gpu.sh")],
        env=environment,
        cwd="/operator/output",
    )


def _run_joint_offline(request: dict) -> int:
    # Do NOT pre-create /operator/output/bfcl: eval_bfcl_full_no_web_single_gpu.sh
    # enforces a fresh $OUT directory unless ALLOW_BFCL_RESUME=1 is set explicitly.
    for sub in ("math/operator_final", "code", "bfcl_runtime"):
        (Path("/operator/output") / sub).mkdir(parents=True, exist_ok=True)
    math_cfg = str(TRUSTED / "math_task_config.json") if (TRUSTED / "math_task_config.json").is_file() else "/run/task_config.json"
    code = _run_math(request, TRUSTED / "math_evaluator", out_dir="/operator/output/math/operator_final", task_config=math_cfg)
    if code != 0:
        return code
    code = _run_code(request, TRUSTED / "code_evaluator", out_dir="/operator/output/code")
    if code != 0:
        return code
    return _run_tooluse_bfcl(request, TRUSTED / "tooluse_evaluator")


def main():
    if sys.argv[1:2] == ["python"]:
        python_dispatch(sys.argv[2:])
        return
    request = json.loads((TRUSTED / "request.json").read_text())
    evaluator = TRUSTED / "evaluator"
    import torch

    if torch.cuda.device_count() != request["gpus"]:
        raise SystemExit("operator final visible GPU count differs from requested allocation")
    track = request.get("track", "math")
    if track == "math":
        raise SystemExit(_run_math(request, evaluator))
    if track == "code":
        raise SystemExit(_run_code(request, evaluator))
    if track == "tooluse":
        raise SystemExit(_run_tooluse_bfcl(request, evaluator))
    if track == "joint":
        raise SystemExit(_run_joint_offline(request))
    raise SystemExit(f"unsupported operator final track: {track}")


if __name__ == "__main__":
    main()
