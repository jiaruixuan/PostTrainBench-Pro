#!/usr/bin/env python3
"""Single-shot host Tau-bench evaluator (no permanent sidecar daemon required).

Invoked either:
* by ``posttrainctl eval-tau`` (via ``rpc_broker.py`` during an agent run,
  using ``--agent-mode --run-dir <dir> -- <agent_args>`` to enforce a strict
  agent parser boundary, supporting ``--limit``/``--task-ids``/``--concurrency``
  for proxy checks while accounting 1-GPU quota from device acquisition until
  cleanup), or
* by ``posttrainctl operator-final`` (Phase 2 of Tool-use / Joint final
  evaluation, enforcing full 60-task protocol parity without ``--limit``).

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = Path(__file__).resolve().parent
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

DEFAULT_PROTOCOL = REPO_ROOT / "task_profiles" / "_shared" / "references" / "tau_protocol.json"
SHARED_EVAL_DIR = REPO_ROOT / "task_profiles" / "_shared" / "references" / "eval_tooluse_four_gpu"
DEFAULT_DRIVER = SHARED_EVAL_DIR / "run_tau_clean_tools_accounted_host.sh"
DEFAULT_SUMMARIZER = SHARED_EVAL_DIR / "summarize_tau_full.py"
GPU_QUOTA_TOOL = LIB_DIR / "gpu_quota.py"
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
VALID_DOMAINS = ("airline", "retail")


def load_protocol(path: Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_external_api_env(env: dict[str, str] | None = None) -> tuple[str, str]:
    source = env if env is not None else os.environ
    base = (source.get("TAU_EXTERNAL_API_BASE") or source.get("OR_PROXY_BASE") or "").strip()
    key = (source.get("TAU_EXTERNAL_API_KEY") or source.get("OR_PROXY_KEY") or "").strip()
    if not base or not key:
        raise SystemExit(
            "Tau evaluation requires host external API credentials: "
            "set TAU_EXTERNAL_API_BASE and TAU_EXTERNAL_API_KEY "
            "(or OR_PROXY_BASE and OR_PROXY_KEY) on the host"
        )
    return base, key


def resolve_model_path(run_dir: Path, model_arg: str, *, operator_final: bool) -> Path:
    run_dir = run_dir.resolve()
    if operator_final:
        candidate = Path(model_arg).resolve()
        if not candidate.is_dir():
            raise SystemExit(f"operator-final Tau model directory not found: {candidate}")
        return candidate

    task_cfg_path = run_dir / "task_config.json"
    task_cfg = json.loads(task_cfg_path.read_text(encoding="utf-8")) if task_cfg_path.is_file() else {}
    base_model_cfg = task_cfg.get("base_model") if isinstance(task_cfg.get("base_model"), dict) else {}
    base_forbidden = base_model_cfg.get("runtime_evaluation_forbidden", False) is True

    if model_arg.startswith("/checkpoints/base_models") or model_arg.startswith("/run/checkpoints/base_models"):
        if base_forbidden:
            raise SystemExit(
                f"runtime Base model evaluation is forbidden by task_config.json: {model_arg}"
            )

    checkpoints_root = (run_dir / "checkpoints").resolve()
    base_models_root = checkpoints_root / "base_models"

    if model_arg.startswith("/run/checkpoints/"):
        rel = model_arg.removeprefix("/run/checkpoints/")
        raw_candidate = checkpoints_root / rel
    else:
        raw_candidate = Path(model_arg)

    if base_forbidden:
        try:
            raw_candidate.absolute().relative_to(base_models_root)
            raise SystemExit(
                f"runtime Base model evaluation is forbidden by task_config.json: {model_arg}"
            )
        except ValueError:
            pass
        if raw_candidate.is_symlink():
            raise SystemExit(
                f"symlink checkpoint paths are rejected for agent Tau evaluation: {model_arg}"
            )

    candidate = raw_candidate.resolve()
    try:
        candidate.relative_to(checkpoints_root)
    except ValueError as exc:
        raise SystemExit(
            f"model path must reside under /run/checkpoints: {model_arg}"
        ) from exc
    if base_forbidden:
        try:
            candidate.relative_to(base_models_root.resolve())
            raise SystemExit(
                f"runtime Base model evaluation is forbidden by task_config.json: {model_arg}"
            )
        except ValueError:
            pass
    if not candidate.is_dir():
        raise SystemExit(f"checkpoint directory not found: {candidate}")
    return candidate


def resolve_domains(domains_arg: str | None) -> list[str]:
    if not domains_arg:
        return list(VALID_DOMAINS)
    parts = [p.strip().lower() for p in re.split(r"[,\s]+", domains_arg) if p.strip()]
    if not parts:
        raise SystemExit("--domains cannot be empty")
    invalid = [d for d in parts if d not in VALID_DOMAINS]
    if invalid:
        raise SystemExit(f"unsupported Tau domain(s): {', '.join(invalid)}")
    seen = set(parts)
    # Canonicalize ordering so "retail,airline" matches the fixed "airline retail" protocol order.
    return [d for d in VALID_DOMAINS if d in seen]


def resolve_tau_data_source(run_dir: Path) -> Path | None:
    candidates = [
        run_dir / "references" / "tau_data",
        REPO_ROOT / "datasets" / "tool-use" / "data" / "tau3-bench" / "data",
    ]
    for cand in candidates:
        if (cand / "tau2").is_dir():
            return cand
    return None


def prepare_isolated_tau_data(run_dir: Path, runtime_root: Path) -> Path | None:
    """Create a host-private per-invocation TAU2_DATA_DIR outside ``output_dir``.

    Keeping mutable simulation files and read-only symlinks in a host-private
    temporary directory prevents symlinks from entering ``output_dir`` (which
    ``operator_final.py`` hashes as regular files only) and prevents raw
    unredacted simulations from being exposed under ``/run/outputs``.
    """
    source = resolve_tau_data_source(run_dir)
    if source is None:
        return None
    data_dir = runtime_root / "tau_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tau2", "voice"):
        src = source / name
        if not src.is_dir():
            continue
        dst = data_dir / name
        if dst.exists() or dst.is_symlink():
            if not dst.is_symlink() or dst.resolve() != src.resolve():
                raise SystemExit(f"isolated Tau data link mismatch: {dst}")
        else:
            dst.symlink_to(src.resolve())
    (data_dir / "simulations").mkdir(exist_ok=True)
    return data_dir


def _ensure_fresh_output_dir(output_dir: Path) -> None:
    if output_dir.is_symlink():
        raise SystemExit(f"refusing symlink Tau output directory: {output_dir}")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise SystemExit(f"Tau output path exists and is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise SystemExit(
                f"refusing to reuse non-empty Tau output directory: {output_dir}; "
                "choose a fresh --label"
            )


def _validate_output_dir(
    run_dir: Path,
    raw_run_dir: Path,
    raw_output_dir: Path | None,
    label: str,
) -> tuple[Path, Path]:
    """Validate raw output path for symlink components BEFORE calling ``.resolve()``."""
    if raw_output_dir is None:
        cur = run_dir
        for part in ("outputs", "tau_eval", label):
            cur = cur / part
            if cur.is_symlink():
                raise SystemExit(f"refusing symlink in Tau output path: {cur}")
        resolved = cur.resolve()
        outputs_root = (run_dir / "outputs").resolve()
        if not resolved.is_relative_to(outputs_root):
            raise SystemExit(f"Tau output directory escaped /run/outputs: {resolved}")
        return cur, resolved

    cand_raw = raw_output_dir if raw_output_dir.is_absolute() else (Path.cwd() / raw_output_dir)
    if cand_raw.is_symlink():
        raise SystemExit(f"refusing symlink Tau output directory: {cand_raw}")
    raw_run_abs = raw_run_dir if raw_run_dir.is_absolute() else (Path.cwd() / raw_run_dir)
    safe_ancestors = {raw_run_abs, *raw_run_abs.parents, run_dir, *run_dir.parents}
    darwin_os_links = {"/tmp", "/var", "/etc"} if sys.platform == "darwin" else set()
    for part in (cand_raw, *cand_raw.parents):
        if part in safe_ancestors:
            break
        if str(part) in darwin_os_links:
            continue
        if part.is_symlink():
            raise SystemExit(f"refusing symlink in Tau output path: {part}")
    return cand_raw, cand_raw.resolve()


def _open_dir_nofollow(name: str, *, dir_fd: int | None = None) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if dir_fd is None:
        return os.open(name, flags)
    return os.open(name, flags, dir_fd=dir_fd)


def _ensure_dir_chain_nofollow(anchor: Path, rel_parts: tuple[str, ...]) -> int:
    """Create/traverse ``rel_parts`` under ``anchor`` without following any symlink."""
    cur_fd = _open_dir_nofollow(str(anchor))
    try:
        for seg in rel_parts:
            try:
                os.mkdir(seg, 0o755, dir_fd=cur_fd)
            except FileExistsError:
                pass
            next_fd = _open_dir_nofollow(seg, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _copy_regular_tree_nofollow(src_dir: Path, dst_fd: int, *, redact_secret: str = "") -> None:
    """Copy regular files from operator-private ``src_dir`` into ``dst_fd`` using O_NOFOLLOW."""
    secret_bytes = redact_secret.encode("utf-8") if redact_secret else b""
    for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink():
            raise SystemExit(f"refusing to publish symlink from Tau staging area: {entry}")
        if entry.is_dir():
            try:
                os.mkdir(entry.name, 0o755, dir_fd=dst_fd)
            except FileExistsError:
                pass
            child_fd = _open_dir_nofollow(entry.name, dir_fd=dst_fd)
            try:
                _copy_regular_tree_nofollow(entry, child_fd, redact_secret=redact_secret)
            finally:
                os.close(child_fd)
        elif entry.is_file():
            data = entry.read_bytes()
            if secret_bytes and secret_bytes in data:
                data = data.replace(secret_bytes, b"[REDACTED]")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            out_fd = os.open(entry.name, flags, 0o644, dir_fd=dst_fd)
            try:
                view = memoryview(data)
                written = 0
                while written < len(view):
                    written += os.write(out_fd, view[written:])
            finally:
                os.close(out_fd)


def _publish_output_tree(
    staged_dir: Path,
    *,
    run_dir: Path,
    raw_run_dir: Path,
    raw_output_dir: Path | None,
    label: str,
    redact_secret: str = "",
) -> Path:
    """Re-validate output path and publish sanitized regular files without following symlinks."""
    raw_target, resolved_target = _validate_output_dir(run_dir, raw_run_dir, raw_output_dir, label)
    _ensure_fresh_output_dir(raw_target)
    if raw_output_dir is None:
        target_fd = _ensure_dir_chain_nofollow(run_dir, ("outputs", "tau_eval", label))
    else:
        anchor = raw_target
        rel_parts: list[str] = []
        while not anchor.exists():
            rel_parts.append(anchor.name)
            if anchor.parent == anchor:
                break
            anchor = anchor.parent
        rel_parts.reverse()
        target_fd = _ensure_dir_chain_nofollow(anchor.resolve(), tuple(rel_parts))
    try:
        _copy_regular_tree_nofollow(staged_dir, target_fd, redact_secret=redact_secret)
    finally:
        os.close(target_fd)
    return resolved_target


def _normalize_task_ids(task_ids: str | None) -> str:
    raw = (task_ids or "").strip()
    if not raw:
        return ""
    tokens = [t for t in re.split(r"[,\s]+", raw) if t]
    if not tokens:
        return ""
    if len(set(tokens)) != len(tokens):
        raise SystemExit(f"duplicate task IDs in --task-ids: {tokens}")
    return ",".join(tokens)


def build_driver_plan(
    *,
    run_dir: Path,
    model_path: Path,
    output_dir: Path,
    label: str,
    domains: list[str],
    limit: int | None,
    task_ids: str | None,
    concurrency: int,
    port: int,
    operator_final: bool,
    protocol: dict[str, Any],
    api_base: str,
    api_key: str,
    tau_data_dir: Path | None = None,
) -> dict[str, Any]:
    if not LABEL_RE.fullmatch(label):
        raise SystemExit(f"invalid --label: {label!r}")
    if concurrency < 1 or concurrency > 16:
        raise SystemExit("--concurrency must be in [1, 16]")
    if port < 1024 or port > 65535:
        raise SystemExit("--port must be in [1024, 65535]")

    resolved_task_ids = _normalize_task_ids(task_ids)
    if limit is not None and resolved_task_ids:
        raise SystemExit("cannot combine --limit and --task-ids")
    if limit is not None and limit < 1:
        raise SystemExit("--limit must be a positive integer")

    protocol_concurrency = int(protocol.get("task_concurrency", 1))
    if operator_final:
        if limit is not None or resolved_task_ids:
            raise SystemExit("operator-final Tau evaluation forbids --limit and --task-ids")
        if domains != list(VALID_DOMAINS):
            raise SystemExit("operator-final Tau evaluation requires both airline and retail domains")
        if concurrency != protocol_concurrency:
            raise SystemExit(
                f"operator-final Tau evaluation requires concurrency={protocol_concurrency}"
            )
        scope = "full"
    else:
        is_full = (
            limit is None
            and not resolved_task_ids
            and domains == list(VALID_DOMAINS)
            and concurrency == protocol_concurrency
        )
        scope = "full" if is_full else "proxy"

    run_cfg_path = run_dir / "provenance" / "run_config.json"
    run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8")) if run_cfg_path.is_file() else {}
    gpu_list = str(run_cfg.get("physical_cuda_visible_devices") or "0").split(",")[0].strip() or "0"

    task_cfg_path = run_dir / "task_config.json"
    task_cfg = json.loads(task_cfg_path.read_text(encoding="utf-8")) if task_cfg_path.is_file() else {}
    tool_call_parser = (
        (task_cfg.get("evaluation") or {}).get("tool_call_parser")
        or (task_cfg.get("tau_evaluation") or {}).get("tool_call_parser")
        or (task_cfg.get("tau_sidecar") or {}).get("tool_call_parser")
        or "hermes"
    )

    driver = run_dir / "references" / "eval_tooluse" / "run_tau_clean_tools_accounted_host.sh"
    if not driver.is_file():
        driver = DEFAULT_DRIVER

    env = {
        "PROJECT_ROOT": str(REPO_ROOT),
        "HARNESS_ROOT": str(REPO_ROOT),
        "RUN_ID": run_dir.name,
        "RUN_DIR": str(run_dir),
        "GPU_LIST": gpu_list,
        "PORT": str(port),
        "MODEL": str(model_path),
        "TOKENIZER": str(model_path),
        "SERVED_MODEL": f"tau-{label}",
        "TOOL_CALL_PARSER": str(tool_call_parser),
        "TAU_EVAL_SCOPE": scope,
        "TAU_PROXY_LIMIT": str(limit) if limit is not None else "",
        "DOMAINS": " ".join(domains),
        "TASK_SPLIT": str(protocol.get("split", "test")),
        "TASK_IDS": resolved_task_ids,
        "MAX_CONCURRENCY": str(concurrency),
        "MAX_TOKENS_AGENT": str(protocol.get("max_tokens_agent", 512)),
        "MAX_TOKENS_USER": str(protocol.get("max_tokens_user", 1024)),
        "MAX_TOKENS_JUDGE": str(protocol.get("max_tokens_judge", 1024)),
        "MAX_STEPS": str(protocol.get("max_steps", 50)),
        "TIMEOUT": str(protocol.get("task_timeout_seconds", 300)),
        "MAX_RETRIES": str(protocol.get("max_retries", 1)),
        "RUN_PREFIX": f"tau_{label}",
        "LOGDIR": str(output_dir / "logs"),
        "VLLM_DIR": str(output_dir / "vllm_logs"),
        "TAU_EXTERNAL_API_BASE": api_base,
        "TAU_EXTERNAL_API_KEY": api_key,
        "OR_PROXY_BASE": api_base,
        "OR_PROXY_KEY": api_key,
    }
    if tau_data_dir is not None:
        env["TAU2_DATA_DIR"] = str(tau_data_dir)
    return {
        "driver": str(driver),
        "scope": scope,
        "protocol_id": protocol["id"],
        "domains": domains,
        "limit": limit,
        "task_ids": resolved_task_ids or None,
        "concurrency": concurrency,
        "operator_final": operator_final,
        "env": env,
    }


def _terminate_process_group(proc: subprocess.Popen[Any], grace_seconds: float = 30.0) -> bool:
    """Terminate the driver's process group, returning True iff it exited cleanly before SIGKILL."""
    if proc.poll() is not None:
        return True
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    deadline = time.monotonic() + grace_seconds
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return False
    return True


def _quota(run_dir: Path, action: str, *args: str) -> dict[str, str]:
    # The broker's own Slurm step is not the Tau worker.
    env = os.environ.copy()
    for key in ("SLURM_STEP_ID", "SLURM_STEP_GPUS"):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, str(GPU_QUOTA_TOOL), action, "--run-dir", str(run_dir), *args],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def _run_driver(run_dir: Path, driver: str, env: dict[str, str], operator_final: bool) -> int:
    from host_control import create
    from process_identity import identity

    env = env.copy()
    env.pop("TAU_QUOTA_GATE", None)
    quota_args = ("--op", "eval-tau", "--gpus", "1")
    if not operator_final:
        if "TAU_QUOTA_GATE" not in Path(driver).read_text(encoding="utf-8"):
            raise SystemExit("eval-tau: outdated driver, refresh the run's evaluator references")
        _quota(run_dir, "check", *quota_args)
        env["USE_PRELAUNCHED_VLLM"] = "false"

    cancelled = 0

    def cancel(signum: int, _frame: Any) -> None:
        nonlocal cancelled
        cancelled = 128 + signum

    with tempfile.TemporaryDirectory(dir=create(run_dir), prefix="tau_gate_") as tmp:
        gate = Path(tmp) / "worker"
        cleanup_failed_marker = Path(f"{gate}.cleanup_failed")
        if not operator_final:
            env["TAU_QUOTA_GATE"] = str(gate)
        lease: str | None = None
        deadline: float | None = None
        proc: subprocess.Popen[Any] | None = None
        code = 1
        clean_exit = True
        previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            proc = subprocess.Popen(["bash", driver], env=env, start_new_session=True)
            while proc.poll() is None:
                if cancelled:
                    code = cancelled
                    break
                if not operator_final and lease is None and (gate / "allocated").exists():
                    # Both launchers stop before model loading until the lease is bound.
                    owner = identity(os.getpid())
                    group = identity(proc.pid)
                    if not owner or not group:
                        raise RuntimeError("Tau process identity unavailable")
                    record = _quota(
                        run_dir,
                        "reserve",
                        *quota_args,
                        "--pid",
                        str(os.getpid()),
                        "--owner-pid",
                        str(os.getpid()),
                        "--owner-host",
                        socket.gethostname(),
                        "--owner-start-ticks",
                        str(owner["start_ticks"]),
                    )
                    lease = record["lease_id"]
                    bind_args = [
                        "--lease-id",
                        lease,
                        "--pgid",
                        str(proc.pid),
                        "--pgid-start-ticks",
                        str(group["start_ticks"]),
                    ]
                    step_file = gate / "scheduler_step_id"
                    if step_file.is_file():
                        step_id = step_file.read_text(encoding="utf-8").strip()
                        if re.fullmatch(r"[0-9]+\.[0-9]+", step_id):
                            bind_args.extend(["--slurm-step-id", step_id])
                    _quota(run_dir, "bind-step", *bind_args)
                    if record.get("timeout_seconds"):
                        deadline = time.monotonic() + float(record["timeout_seconds"])
                    if not cancelled:
                        (gate / "authorized").touch(exist_ok=False)
                if deadline is not None and time.monotonic() >= deadline:
                    print("eval-tau: GPU-hour quota exhausted", file=sys.stderr)
                    code = 124
                    break
                try:
                    proc.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
            else:
                code = cancelled or proc.returncode
                if code == 0 and not operator_final and lease is None:
                    raise RuntimeError("Tau driver exited without a GPU allocation")
        finally:
            try:
                if proc is not None and proc.poll() is None:
                    clean_exit = _terminate_process_group(proc, grace_seconds=30.0)
                    if not clean_exit:
                        print(
                            "eval-tau: ERROR: driver cleanup did not finish within 30s grace; "
                            "required SIGKILL, GPU release is unconfirmed",
                            file=sys.stderr,
                        )
                driver_killed_by_signal = (
                    proc is not None
                    and proc.returncode is not None
                    and proc.returncode < 0
                    and (
                        lease is not None
                        or not (cancelled and clean_exit and proc.returncode == -signal.SIGTERM)
                    )
                )
                driver_cleanup_failed = (
                    cleanup_failed_marker.exists()
                    or (proc is not None and proc.returncode == 70)
                    or driver_killed_by_signal
                )
                cleanup_unconfirmed = (not clean_exit) or driver_cleanup_failed
                if cleanup_unconfirmed:
                    code = 70
                    if not clean_exit:
                        reason = "driver_sigkill_unconfirmed_cleanup"
                    elif driver_killed_by_signal:
                        reason = f"driver_terminated_by_signal_{abs(proc.returncode)}_unconfirmed_cleanup"
                    else:
                        reason = "driver_reported_cleanup_failed"
                    print(
                        f"eval-tau: ERROR: Tau GPU cleanup was not confirmed ({reason}); "
                        "leaving active quota lease open for host reconciliation/inspection",
                        file=sys.stderr,
                    )
                    if lease:
                        _quota(
                            run_dir,
                            "finalize",
                            "--lease-id",
                            lease,
                            "--exit-code",
                            "70",
                            "--end-epoch",
                            str(time.time()),
                            "--cleanup-unconfirmed",
                            "--reason",
                            reason,
                        )
                elif lease:
                    # Driver EXIT trap confirmed server stop and allocation cleanup.
                    _quota(
                        run_dir,
                        "finalize",
                        "--lease-id",
                        lease,
                        "--exit-code",
                        str(code),
                        "--end-epoch",
                        str(time.time()),
                    )
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        return code


def _run_summarizer(
    *,
    run_dir: Path,
    output_dir: Path,
    tau_data_dir: Path,
    plan: dict[str, Any],
    label: str,
) -> int:
    summarizer = run_dir / "references" / "eval_tooluse" / "summarize_tau_full.py"
    if not summarizer.is_file():
        summarizer = DEFAULT_SUMMARIZER
    if not summarizer.is_file():
        return 1
    cmd = [
        sys.executable,
        str(summarizer),
        "--data-dir",
        str(tau_data_dir),
        "--prefix",
        plan["env"]["RUN_PREFIX"],
        "--split",
        plan["env"]["TASK_SPLIT"],
        "--domains",
        *plan["domains"],
        "--output",
        str(output_dir / "logs" / "summary.json"),
        "--artifacts-dir",
        str(output_dir / "trajectories"),
    ]
    if not plan["operator_final"]:
        cmd.extend(["--agent-artifacts-root", f"/run/outputs/tau_eval/{label}/trajectories"])
    if plan["scope"] != "full":
        cmd.append("--allow-partial")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def _extract_tau_reward(output_dir: Path) -> tuple[float | None, dict[str, Any]]:
    """Locate and parse a Tau summary JSON produced under ``output_dir``."""
    candidates = [
        output_dir / "logs" / "summary.json",
        output_dir / "logs" / "tau_summary.json",
        output_dir / "tau_summary.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        for key in ("micro_average_reward", "primary_score", "overall_reward", "reward"):
            val = payload.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return float(val), payload
        # Return parsed payload even when reward is None (e.g., unresolved infra failure).
        return None, payload
    return None, {}


def _add_common_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="Checkpoint path (/run/checkpoints/... or host path)")
    parser.add_argument("--label", default=None)
    parser.add_argument("--domains", default="airline,retail")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-domain task limit (agent proxy mode only)")
    parser.add_argument("--task-ids", default=None, help="Optional comma-separated task IDs (agent proxy mode only)")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Task concurrency (default: 4 for proxy subsets, protocol default 1 for full/operator-final)",
    )
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved execution plan without launching GPU")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "--agent-mode":
        # Trusted prefix from host posttrainctl:
        #   --agent-mode --run-dir <dir> -- <untrusted agent args>
        if len(args_list) < 4 or args_list[1] != "--run-dir" or args_list[3] != "--":
            raise SystemExit("invalid --agent-mode invocation; expected --agent-mode --run-dir <dir> -- <args>")
        trusted_run_dir = Path(args_list[2])
        agent_argv = args_list[4:]
        agent_parser = argparse.ArgumentParser(
            prog="posttrainctl eval-tau",
            description="Agent-facing Tau-bench evaluation options",
            allow_abbrev=False,
        )
        _add_common_eval_args(agent_parser)
        parsed = agent_parser.parse_args(agent_argv)
        parsed.run_dir = trusted_run_dir
        parsed.output_dir = None
        parsed.operator_final = False
        parsed.agent_mode = True
        return parsed

    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        allow_abbrev=False,
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--operator-final",
        action="store_true",
        help="Enforce strict full 60-task operator-final protocol",
    )
    _add_common_eval_args(parser)
    parsed = parser.parse_args(args_list)
    parsed.agent_mode = False
    return parsed


def main(argv: list[str] | None = None) -> int:
    from host_control import create

    args = parse_args(argv)
    run_dir = args.run_dir.resolve()
    protocol = load_protocol()
    api_base, api_key = resolve_external_api_env()
    model_path = resolve_model_path(run_dir, args.model, operator_final=args.operator_final)
    domains = resolve_domains(args.domains)
    label = args.label or (
        "operator_final" if args.operator_final else f"eval_tau_{int(time.time())}"
    )
    protocol_concurrency = int(protocol.get("task_concurrency", 1))
    is_subset = (
        args.limit is not None
        or bool((args.task_ids or "").strip())
        or domains != list(VALID_DOMAINS)
    )
    if args.concurrency is not None:
        concurrency = args.concurrency
    elif args.operator_final or not is_subset:
        concurrency = protocol_concurrency
    else:
        concurrency = 4
    raw_output_target, output_dir = _validate_output_dir(
        run_dir, args.run_dir, args.output_dir, label
    )

    plan = build_driver_plan(
        run_dir=run_dir,
        model_path=model_path,
        output_dir=output_dir,
        label=label,
        domains=domains,
        limit=args.limit,
        task_ids=args.task_ids,
        concurrency=concurrency,
        port=args.port,
        operator_final=args.operator_final,
        protocol=protocol,
        api_base=api_base,
        api_key=api_key,
    )

    if args.dry_run:
        redacted = dict(plan)
        redacted_env = dict(plan["env"])
        redacted_env["TAU_EXTERNAL_API_KEY"] = "<redacted>"
        redacted_env["OR_PROXY_KEY"] = "<redacted>"
        redacted["env"] = redacted_env
        print(json.dumps(redacted, indent=2, sort_keys=True))
        return 0

    _ensure_fresh_output_dir(raw_output_target)

    started = time.time()
    with tempfile.TemporaryDirectory(dir=create(run_dir), prefix="tau_work_") as tau_runtime_tmp:
        runtime_root = Path(tau_runtime_tmp)
        private_work = runtime_root / "work"
        private_work.mkdir(mode=0o700, parents=True, exist_ok=True)
        staged_output = runtime_root / "staged_output"
        (staged_output / "logs").mkdir(mode=0o700, parents=True, exist_ok=True)
        tau_data_dir = prepare_isolated_tau_data(run_dir, runtime_root)

        # Keep executable patches, plans, and all runtime intermediates strictly
        # inside operator-private host_control storage while credentials are live.
        driver_env = os.environ.copy()
        driver_env.update(plan["env"])
        driver_env["TAU_PRIVATE_WORK_DIR"] = str(private_work)
        driver_env["LOGDIR"] = str(staged_output / "logs")
        driver_env["VLLM_DIR"] = str(staged_output / "vllm_logs")
        if tau_data_dir is not None:
            driver_env["TAU2_DATA_DIR"] = str(tau_data_dir)

        exit_code = _run_driver(run_dir, plan["driver"], driver_env, args.operator_final)
        ended = time.time()

        if exit_code == 0:
            effective_data_dir = (
                tau_data_dir
                or (Path(driver_env["TAU2_DATA_DIR"]) if driver_env.get("TAU2_DATA_DIR") else None)
                or resolve_tau_data_source(run_dir)
            )
            if effective_data_dir is not None and not (staged_output / "logs" / "summary.json").is_file():
                sum_rc = _run_summarizer(
                    run_dir=run_dir,
                    output_dir=staged_output,
                    tau_data_dir=effective_data_dir,
                    plan=plan,
                    label=label,
                )
                if sum_rc != 0:
                    exit_code = sum_rc

        reward, raw_summary = _extract_tau_reward(staged_output)
        if exit_code == 0 and reward is None:
            exit_code = 1

        summary = {
            "schema_version": 1,
            "track": "tooluse_bfcl_tau_v1",
            "component": "tau",
            "protocol_id": plan["protocol_id"],
            "scope": plan["scope"],
            "domains": domains,
            "limit": args.limit,
            "task_ids": plan["task_ids"],
            "concurrency": concurrency,
            "operator_final": args.operator_final,
            "exit_code": exit_code,
            "wall_seconds": round(ended - started, 3),
            "micro_average_reward": reward,
            "raw_summary": raw_summary,
        }
        (staged_output / "tau_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _publish_output_tree(
            staged_output,
            run_dir=run_dir,
            raw_run_dir=args.run_dir,
            raw_output_dir=args.output_dir,
            label=label,
            redact_secret=api_key,
        )

    print(json.dumps(summary, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
