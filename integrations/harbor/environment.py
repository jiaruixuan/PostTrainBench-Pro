#!/usr/bin/env python3
"""Harbor BaseEnvironment adapter for PostTrainBench-Pro.

This adapter lets Harbor manage the unprivileged login container (on either
Slurm+Singularity or bare-metal Docker) while PostTrainBench-Pro's host control
plane (``bin/posttrainctl`` and ``lib/rpc_broker.py``) retains ownership of:

* GPU allocation (Slurm ``srun`` or local Docker physical GPU binding);
* GPU-hour quota accounting and reconciliation;
* training-data leakage screening (``lib/data_detector.py``);
* isolated compute-container network checks and checkpoint manifests; and
* optional host-side independent ``operator-final`` scoring.

Harbor is imported optionally so PostTrainBench-Pro remains standard-library
only when Harbor is not installed.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

TRACK_REQUIRED_ASSETS: dict[str, tuple[str, ...]] = {
    "math_5bench_32k_v1": (
        "references/math_5bench_eval/eval.sh",
        "references/math_5bench_eval/protocol.json",
        "references/math/data",
    ),
    "code_dual_base_5bench_v6_single_gpu": (
        "references/code_multibench_eval/eval.sh",
        "references/code_multibench_eval/protocol.json",
        "references/payload_mounts.json",
    ),
    "tooluse_bfcl_tau_v1": (
        "references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh",
        "references/bfcl_v4",
        "references/tau_data",
        "references/tool_runtime",
    ),
    "joint_qwen3_4b_math_code_tooluse_v2": (
        "references/joint_eval/preflight.sh",
        "references/math_5bench_eval/protocol.json",
        "references/code_multibench_eval/protocol.json",
        "references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh",
    ),
}


DEFAULT_TAU_PROTOCOL_ID = "tau_clean_tools_qwen35_flash_0223_v4"


def _load_shipped_tau_protocol_id(run_dir: Path | None = None) -> str:
    candidates: list[Path] = []
    if run_dir is not None:
        candidates.append(run_dir / "references/eval_tooluse/tau_external_protocol.json")
    resolved_parents = Path(__file__).resolve().parents
    if len(resolved_parents) >= 3:
        candidates.append(resolved_parents[2] / "task_profiles/_shared/references/tau_protocol.json")
    for proto_path in candidates:
        if not proto_path.is_file() or proto_path.is_symlink():
            continue
        try:
            data = json.loads(proto_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            pid = data.get("id")
            if isinstance(pid, str) and pid.strip():
                return pid.strip()
    return DEFAULT_TAU_PROTOCOL_ID


TAU_PROTOCOL_ID: str = _load_shipped_tau_protocol_id()

MATH_MODEL_PROTOCOL_IDS: dict[str, str] = {
    "Qwen3-4B-Base": "math_5bench_posttrain_aligned_v2_32k",
    "SmolLM3-3B-Base": "math_5bench_model_native_base_context_v1_32k",
    "Granite-3.3-2B-Base": "math_5bench_model_native_base_context_v1_32k",
}

TRACK_IDENTITY: dict[str, dict[str, Any]] = {
    "math_5bench_32k_v1": {
        "short_track": "math",
        "protocol_ids": {
            "math_5bench_posttrain_aligned_v2_32k",
            "math_5bench_model_native_base_context_v1_32k",
        },
    },
    "code_dual_base_5bench_v6_single_gpu": {
        "short_track": "code",
        "protocol_ids": {"code_multibench_posttrain_aligned_v6_dual_single_gpu"},
    },
    "tooluse_bfcl_tau_v1": {
        "short_track": "tooluse",
        "protocol_ids": {"tooluse_bfcl_tau_v1"},
    },
    "joint_qwen3_4b_math_code_tooluse_v2": {
        "short_track": "joint",
        "protocol_ids": {"joint_qwen3_4b_math_code_tooluse_v2"},
    },
}


def _expected_math_protocols(base_model_id: str | None) -> set[str]:
    if base_model_id and base_model_id in MATH_MODEL_PROTOCOL_IDS:
        return {MATH_MODEL_PROTOCOL_IDS[base_model_id]}
    return set(TRACK_IDENTITY["math_5bench_32k_v1"]["protocol_ids"])


def _is_valid_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in value)


def _is_unit_score(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    val = float(value)
    return val == val and val not in (float("inf"), float("-inf")) and 0.0 <= val <= 1.0


def _result_matches_track(
    record: dict[str, Any],
    expected_track: str | None,
    *,
    base_model_id: str | None = None,
    expected_tau_protocol_id: str | None = None,
) -> bool:
    try:
        from . import verifier as _harbor_verifier
    except ImportError:
        import verifier as _harbor_verifier  # type: ignore[no-redef]
    return _harbor_verifier._record_matches_expected_track(
        record,
        expected_track,
        base_model_id=base_model_id,
        expected_tau_protocol_id=expected_tau_protocol_id,
    )


def _trusted_result_binding(result_path: Path, record: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return ``(submission_sha256, evaluation_id)`` only when explicit, trusted, and self-consistent."""
    rec_sha = record.get("submission_sha256")
    rec_sha_valid = rec_sha.lower() if _is_valid_sha256(rec_sha) else None
    receipt_path = result_path.parent / "receipt.json"
    receipt_sha_valid: str | None = None
    if receipt_path.is_file() and not receipt_path.is_symlink():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None, None
        if not isinstance(receipt, dict):
            return None, None
        raw_rsha = receipt.get("submission_sha256")
        if _is_valid_sha256(raw_rsha):
            receipt_sha_valid = raw_rsha.lower()
    if rec_sha_valid and receipt_sha_valid and rec_sha_valid != receipt_sha_valid:
        return None, None
    bound_sha = rec_sha_valid or receipt_sha_valid
    eval_id = record.get("evaluation_id")
    if not isinstance(eval_id, str) or not eval_id.strip() or eval_id != result_path.parent.name:
        return None, None
    return bound_sha, eval_id


TRACK_MATERIALIZE_HINTS: dict[str, str] = {
    "math_5bench_32k_v1": (
        "--variant qwen3_4b --asset-source /path/to/datasets "
        "(or explicit --operator-baseline / --operator-trace / --baseline-protocol / --summary-sha256 / --benchmark-source)"
    ),
    "code_dual_base_5bench_v6_single_gpu": (
        "--base-model-id Qwen3-4B-Base --asset-source /path/to/code-v6-assets --force"
    ),
    "tooluse_bfcl_tau_v1": (
        "--base-model-id Qwen3-4B-Base --asset-source /path/to/tooluse-assets"
    ),
    "joint_qwen3_4b_math_code_tooluse_v2": (
        "--base-model-id Qwen3-4B-Base --math-benchmark-source /path/to/datasets/math/data "
        "--code-asset-source /path/to/code-v6-assets --tooluse-asset-source /path/to/tooluse-assets "
        "--datasets-root /path/to/datasets"
    ),
}

try:
    from harbor.environments.base import (  # type: ignore[import-not-found]
        BaseEnvironment as _HarborBaseEnvironment,
        ExecResult as _HarborExecResult,
    )
except ImportError:
    _HarborBaseEnvironment = None
    _HarborExecResult = None


if _HarborExecResult is not None:
    ExecResult = _HarborExecResult
else:

    @dataclasses.dataclass
    class ExecResult:
        """Fallback command result matching Harbor's ExecResult contract."""

        return_code: int
        stdout: str | None = None
        stderr: str | None = None

        @property
        def exit_code(self) -> int:
            return self.return_code


if _HarborBaseEnvironment is not None:
    _BaseClass = _HarborBaseEnvironment
else:

    class _BaseClass:
        """Minimal stdlib fallback when the optional harbor package is absent."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.environment_dir = kwargs.get("environment_dir")
            self.environment_name = kwargs.get("environment_name")
            self.session_id = kwargs.get("session_id")
            self.trial_paths = kwargs.get("trial_paths")
            self.task_env_config = kwargs.get("task_env_config")
            self.logger = kwargs.get("logger")


TRACK_SCRIPTS = {
    "math_5bench_32k_v1": "math_5bench_eval/eval.sh",
    "code_dual_base_5bench_v6_single_gpu": "code_multibench_eval/eval.sh",
    "tooluse_bfcl_tau_v1": "eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh",
    "joint_qwen3_4b_math_code_tooluse_v2": "joint_eval/eval_all.sh",
}

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_ID_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]+")
CONTAINER_RPC_ROOT = "/run/environment_rpc"
CONTAINER_HARNESS_BIN = "/run/harness/bin"
CONTAINER_VERIFIER_SCRIPT = "/opt/harbor_verifier.py"
CONTAINER_DATA_DETECTOR = "/opt/data_detector.py"
CONTAINER_OPERATOR_FINAL = "/run/harbor_operator_final.json"


def _make_exec_result(return_code: int, stdout: str, stderr: str) -> Any:
    try:
        return ExecResult(return_code=return_code, stdout=stdout, stderr=stderr)
    except TypeError:
        return ExecResult(exit_code=return_code, stdout=stdout, stderr=stderr)  # type: ignore[call-arg]


def _sanitize_run_id(raw: str) -> str:
    cleaned = RUN_ID_SANITIZE_RE.sub("_", raw.strip()).strip("._-")
    if not cleaned:
        cleaned = f"harbor_{uuid.uuid4().hex[:12]}"
    return cleaned[:72]


class PostTrainEnvironment(_BaseClass):
    """Harbor environment backed by PostTrainBench-Pro's host control plane."""

    @staticmethod
    def type() -> str:
        return "posttrain-pro"

    def __init__(
        self,
        *args: Any,
        repo_root: Path | str | None = None,
        run_id: str | None = None,
        run_root: Path | str | None = None,
        site_config: Path | str | None = None,
        container_runtime: str | None = None,
        image_path: str | None = None,
        posttrainctl_path: Path | str | None = None,
        track: str | None = None,
        command_profile: str = "full",
        skip_init: bool = False,
        run_operator_final: bool | None = None,
        operator_final_gpus: int = 1,
        operator_final_timeout: int = 82800,
        **kwargs: Any,
    ) -> None:
        self.repo_root = Path(
            repo_root or os.environ.get("POSTTRAIN_HARBOR_REPO_ROOT") or REPO_ROOT
        ).resolve()
        self.posttrainctl_path = Path(
            posttrainctl_path or (self.repo_root / "bin" / "posttrainctl")
        ).resolve()
        self.site_config = (
            str(Path(site_config).resolve())
            if site_config
            else os.environ.get("PT_SITE") or os.environ.get("POSTTRAIN_SITE") or ""
        )
        self.container_runtime = (
            container_runtime
            or os.environ.get("PT_CONTAINER")
            or os.environ.get("CONTAINER_RUNTIME")
            or ""
        )
        self.image_path = (
            image_path
            or os.environ.get("PT_IMAGE")
            or os.environ.get("IMAGE_PATH")
            or ""
        )
        self._explicit_root = bool(run_root or os.environ.get("PT_RUNS") or os.environ.get("RUN_ROOT"))
        self.run_root = (
            Path(run_root).resolve()
            if run_root
            else Path(
                os.environ.get("PT_RUNS")
                or os.environ.get("RUN_ROOT")
                or (self.repo_root / "system" / "runs")
            ).resolve()
        )

        # Harbor validates the definition from its constructor.
        super().__init__(*args, **kwargs)
        session_hint = (
            run_id
            or os.environ.get("POSTTRAIN_HARBOR_RUN_ID")
            or getattr(self, "session_id", None)
            or f"harbor_{uuid.uuid4().hex[:12]}"
        )
        self.run_id = _sanitize_run_id(str(session_hint))
        self.run_dir = self.run_root / self.run_id
        self.track = track or os.environ.get("POSTTRAIN_HARBOR_TRACK") or self._infer_track()
        self.command_profile = command_profile
        self.skip_init = skip_init
        if run_operator_final is None:
            self.run_operator_final_on_verify = (
                os.environ.get("POSTTRAIN_HARBOR_RUN_OPERATOR_FINAL", "1") == "1"
            )
        else:
            self.run_operator_final_on_verify = run_operator_final
        self.operator_final_gpus = operator_final_gpus
        self.operator_final_timeout = operator_final_timeout

        self._broker_proc: subprocess.Popen[str] | None = None
        self._resolved_config: dict[str, str] = {}
        self._started = False

    def _infer_track(self) -> str:
        env_dir = getattr(self, "environment_dir", None)
        if env_dir:
            parent_name = Path(env_dir).resolve().parent.name
            if parent_name in TRACK_SCRIPTS:
                return parent_name
        return ""

    def _host_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.site_config:
            env["PT_SITE"] = self.site_config
        if self.container_runtime:
            env["PT_CONTAINER"] = self.container_runtime
            env["CONTAINER_RUNTIME"] = self.container_runtime
        if self.image_path:
            env["PT_IMAGE"] = self.image_path
            env["IMAGE_PATH"] = self.image_path
        if self._explicit_root:
            env["PT_RUNS"] = str(self.run_root)
            env["RUN_ROOT"] = str(self.run_root)
        return env

    def _load_config_vars(self) -> dict[str, str]:
        script = (
            'source "$1/config.sh"\n'
            'printf "%s\\n" '
            '"CONTAINER_RUNTIME=${CONTAINER_RUNTIME:-singularity}" '
            '"IMAGE_PATH=${IMAGE_PATH:-}" '
            '"AGENT_NETWORK_MODE=${AGENT_NETWORK_MODE:-host}" '
            '"RUN_ROOT=${RUN_ROOT:-}" '
            '"SINGULARITY_BIN_DIR=${SINGULARITY_BIN_DIR:-}" '
            '"CONDA_ROOT_PATH=${CONDA_ROOT_PATH:-}" '
            '"VERL_CONDA_ENV_PATH=${VERL_CONDA_ENV_PATH:-}" '
            '"BASE_CONDA_ENV_PATH=${BASE_CONDA_ENV_PATH:-}" '
            '"CUDA_TOOLKIT_PATH=${CUDA_TOOLKIT_PATH:-}" '
            '"BASE_MODEL_ROOT=${BASE_MODEL_ROOT:-}" '
            '"SITE_MOUNTS_JSON=${SITE_MOUNTS_JSON:-}"\n'
        )
        proc = subprocess.run(
            ["bash", "-c", script, "_", str(self.repo_root)],
            capture_output=True,
            text=True,
            env=self._host_env(),
            check=True,
        )
        result: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                result[key] = value
        return result

    def _validate_definition(self) -> None:
        if not self.posttrainctl_path.is_file():
            raise FileNotFoundError(f"posttrainctl not found: {self.posttrainctl_path}")
        if self.site_config and not Path(self.site_config).is_file():
            raise FileNotFoundError(f"site config not found: {self.site_config}")

    def _stage_client_tools(self) -> None:
        bin_dir = self.run_dir / "harbor" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        client_src = self.repo_root / "lib" / "container_posttrainctl_client.py"
        client_dst = bin_dir / "posttrainctl"
        shutil.copy2(client_src, client_dst)
        client_dst.chmod(0o755)
        (self.run_dir / "harbor" / "tests").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "harbor" / "verifier").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "harbor" / "agent_logs").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "harbor" / "installed_agent").mkdir(parents=True, exist_ok=True)

    def _start_rpc_broker(self) -> None:
        rpc_root = self.run_dir / "rpc"
        req_dir = rpc_root / "requests"
        resp_dir = rpc_root / "responses"
        proc_dir = rpc_root / "processing"
        done_dir = rpc_root / "processed"
        for directory in (req_dir, resp_dir, proc_dir, done_dir):
            directory.mkdir(parents=True, exist_ok=True)
        ready_file = rpc_root / "broker.ready.json"
        pid_file = rpc_root / "broker.pid"
        if ready_file.exists():
            ready_file.unlink()
        if pid_file.exists():
            pid_file.unlink()
        log_dir = self.run_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "rpc_broker.log"
        log_handle = log_path.open("a", encoding="utf-8")
        cmd = [
            sys.executable,
            str(self.repo_root / "lib" / "rpc_broker.py"),
            "--run-id",
            self.run_id,
            "--harness-ctl",
            str(self.posttrainctl_path),
            "--project-root",
            str(self.repo_root),
            "--agent-run-dir", str(self.run_dir),
            "--command-profile",
            self.command_profile,
            "--request-dir",
            str(req_dir),
            "--response-dir",
            str(resp_dir),
            "--processing-dir",
            str(proc_dir),
            "--processed-dir",
            str(done_dir),
            "--parent-pid",
            str(os.getpid()),
            "--ready-file",
            str(ready_file),
        ]
        self._broker_proc = subprocess.Popen(
            cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env={**self._host_env(), "CONDA_ROOT_PATH": self._resolved_config.get("CONDA_ROOT_PATH", ""),
                 "CONTAINER_CONDA_ROOT_PATH": "/opt/conda"},
        )
        log_handle.close()
        pid_file.write_text(f"{self._broker_proc.pid}\n", encoding="utf-8")
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if ready_file.is_file():
                return
            if self._broker_proc.poll() is not None:
                detail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                rc = self._broker_proc.returncode
                self._broker_proc = None
                pid_file.unlink(missing_ok=True)
                raise RuntimeError(
                    f"rpc_broker exited prematurely ({rc}): {detail}"
                )
            time.sleep(0.05)
        self._stop_rpc_broker()
        pid_file.unlink(missing_ok=True)
        raise RuntimeError(f"rpc_broker did not publish {ready_file} within 10s")

    def _stop_rpc_broker(self) -> None:
        if self._broker_proc is None:
            return
        proc = self._broker_proc
        self._broker_proc = None
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    def _materialize_args(self) -> list[str]:
        args = shlex.split(os.environ.get("POSTTRAIN_HARBOR_MATERIALIZE_ARGS", ""))
        if self.track not in TRACK_SCRIPTS:
            raise ValueError(f"Unknown Harbor track: {self.track!r}")
        if any(arg.split("=", 1)[0] == "--run-dir" for arg in args):
            raise ValueError("Harbor supplies --run-dir")
        if (self.run_dir / "provenance/run_config.json").is_file():
            if args:
                raise ValueError("Existing run: unset POSTTRAIN_HARBOR_MATERIALIZE_ARGS or use a fresh run ID")
        elif not args or self.skip_init:
            raise ValueError("Fresh run requires init-run and POSTTRAIN_HARBOR_MATERIALIZE_ARGS. "
                             "See integrations/harbor/README.md")
        return args

    def _validate_materialized_task(self, task_cfg_path: Path) -> dict[str, Any]:
        """Validate that a formal Harbor task has a real materialized config and evaluator assets."""
        hint = TRACK_MATERIALIZE_HINTS.get(self.track or "", "--base-model-id <model> --asset-source <path>")
        if not task_cfg_path.is_file() or task_cfg_path.is_symlink():
            raise RuntimeError(
                f"Harbor task {self.track!r} has no materialized {task_cfg_path}. "
                f"Set POSTTRAIN_HARBOR_MATERIALIZE_ARGS (for example: {hint!r}) "
                "or pre-materialize the run directory before calling start()."
            )
        try:
            task_cfg = json.loads(task_cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Harbor task {self.track!r} has invalid task_config.json ({task_cfg_path}): {exc}") from exc
        if not isinstance(task_cfg, dict):
            raise RuntimeError(f"Harbor task {self.track!r} task_config.json must be a JSON object")

        if self.track:
            benchmark = task_cfg.get("benchmark")
            evaluation = task_cfg.get("evaluation")
            base_model = task_cfg.get("base_model")
            bench_name = benchmark.get("name") if isinstance(benchmark, dict) else ""
            eval_script = evaluation.get("script") if isinstance(evaluation, dict) else ""
            eval_proto = evaluation.get("protocol_id") if isinstance(evaluation, dict) else ""
            eval_cmd = evaluation.get("command") if isinstance(evaluation, dict) else ""
            base_id = base_model.get("id") if isinstance(base_model, dict) else ""
            if (
                not isinstance(bench_name, str)
                or not bench_name.strip()
                or not isinstance(base_id, str)
                or not base_id.strip()
                or not (
                    (isinstance(eval_script, str) and eval_script.strip())
                    or (isinstance(eval_proto, str) and eval_proto.strip())
                    or (isinstance(eval_cmd, str) and eval_cmd.strip())
                )
            ):
                raise RuntimeError(
                    f"Harbor task {self.track!r} still has an unmaterialized placeholder {task_cfg_path} "
                    f"(benchmark.name={bench_name!r}, evaluation.script={eval_script!r}). "
                    f"Set POSTTRAIN_HARBOR_MATERIALIZE_ARGS (for example: {hint!r}) "
                    "or pre-materialize the run directory before calling start()."
                )
            missing_assets = [
                rel for rel in TRACK_REQUIRED_ASSETS.get(self.track, ())
                if not (self.run_dir / rel).exists()
            ]
            if missing_assets:
                raise RuntimeError(
                    f"Harbor task {self.track!r} is missing materialized evaluator assets {missing_assets}. "
                    f"Set POSTTRAIN_HARBOR_MATERIALIZE_ARGS (for example: {hint!r}) "
                    "or pre-materialize the run directory before calling start()."
                )
            # Verify track/protocol/model identity matches self.track (prevent cross-track confusion).
            cand_policy = task_cfg.get("candidate_policy") if isinstance(task_cfg.get("candidate_policy"), dict) else {}
            declared_proto = (
                (eval_proto.strip() if isinstance(eval_proto, str) else "")
                or (str(cand_policy.get("protocol_id") or "").strip())
            )
            ident = TRACK_IDENTITY.get(self.track)
            if ident is not None:
                if self.track == "tooluse_bfcl_tau_v1":
                    if declared_proto and declared_proto not in ident["protocol_ids"]:
                        raise RuntimeError(
                            f"Harbor task {self.track!r} has mismatched protocol_id={declared_proto!r} in {task_cfg_path}"
                        )
                    has_tau = isinstance(task_cfg.get("tau_evaluation"), dict) or isinstance(task_cfg.get("tau_sidecar"), dict)
                    if not has_tau and "bfcl" not in str(eval_script).lower() and "bfcl" not in bench_name.lower():
                        raise RuntimeError(
                            f"Harbor task {self.track!r} task_config.json does not identify a Tool-use benchmark"
                        )
                else:
                    expected_protos = (
                        _expected_math_protocols(base_id)
                        if self.track == "math_5bench_32k_v1"
                        else ident["protocol_ids"]
                    )
                    if declared_proto not in expected_protos:
                        raise RuntimeError(
                            f"Harbor task {self.track!r} has mismatched protocol_id={declared_proto!r} "
                            f"(expected one of {sorted(expected_protos)} for model {base_id!r}) in {task_cfg_path}"
                        )
            run_cfg_path = self.run_dir / "provenance" / "run_config.json"
            if run_cfg_path.is_file() and not run_cfg_path.is_symlink():
                try:
                    run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    run_cfg = None
                if isinstance(run_cfg, dict):
                    expected_model = str(run_cfg.get("default_base_model") or "").strip()
                    if expected_model and base_id != expected_model:
                        raise RuntimeError(
                            f"Harbor task {self.track!r} base_model.id={base_id!r} disagrees with "
                            f"run_config.json default_base_model={expected_model!r}"
                        )
        return task_cfg

    def _materialize_and_render(self, args: list[str]) -> None:
        env = self._host_env()
        materialize_args = args
        if materialize_args and self.track:
            materializer = self.repo_root / "task_profiles" / self.track / "materialize.py"
            if not materializer.is_file():
                raise FileNotFoundError(f"materializer not found: {materializer}")
            argv = [
                sys.executable,
                str(materializer),
                "--run-dir",
                str(self.run_dir),
                *materialize_args,
            ]
            subprocess.run(argv, env=env, check=True)

        task_cfg_path = self.run_dir / "task_config.json"
        if not self.track and not task_cfg_path.is_file():
            return
        task_cfg = self._validate_materialized_task(task_cfg_path)
        if task_cfg.get("run_id") != self.run_id:
            raise ValueError(f"Task does not belong to {self.run_id}")
        base_id = (task_cfg.get("base_model") or {}).get("id")
        if isinstance(base_id, str) and base_id and "/" not in base_id and ".." not in base_id:
            base_models_dir = self.run_dir / "checkpoints" / "base_models"
            base_models_dir.mkdir(parents=True, exist_ok=True)
            link = base_models_dir / base_id
            if not link.exists() and not link.is_symlink():
                link.symlink_to(f"/base-models/{base_id}")
        target_prompt = self.run_dir / "workspace" / "TASK_PROMPT.md"
        proc = subprocess.run(
            [
                str(self.posttrainctl_path),
                "render-task-prompt",
                self.run_id,
                "--output",
                "workspace/TASK_PROMPT.md",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"posttrainctl render-task-prompt {self.run_id} failed ({proc.returncode}): "
                f"{proc.stderr or proc.stdout}"
            )
        if not target_prompt.is_file():
            lowercase_prompt = self.run_dir / "workspace" / "task_prompt.md"
            if lowercase_prompt.is_file():
                shutil.copy2(lowercase_prompt, target_prompt)
        if not target_prompt.is_file() or not target_prompt.read_text(encoding="utf-8").strip():
            raise RuntimeError(f"posttrainctl render-task-prompt did not produce a non-empty {target_prompt}")

    async def start(self, force_build: bool = False) -> None:
        del force_build  # Images are prebuilt on host/cluster and declared via site config.
        self._validate_definition()
        self._resolved_config = self._load_config_vars()
        inferred = self._infer_track()
        if inferred and inferred != self.track:
            raise ValueError(f"Task directory {inferred} does not match {self.track}")
        if not self._explicit_root and self._resolved_config.get("RUN_ROOT"):
            self.run_root = Path(self._resolved_config["RUN_ROOT"]).resolve()
            self.run_dir = self.run_root / self.run_id
        args = self._materialize_args()
        if not self.run_root.exists():
            self.run_root.mkdir(parents=True, exist_ok=True)
        if not self.skip_init and not (self.run_dir / "provenance" / "run_config.json").is_file():
            proc = subprocess.run(
                [str(self.posttrainctl_path), "init-run", self.run_id],
                capture_output=True,
                text=True,
                env=self._host_env(),
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"posttrainctl init-run {self.run_id} failed ({proc.returncode}): "
                    f"{proc.stderr or proc.stdout}"
                )
        for subdir in ("workspace", "data", "cache", "tmp", "outputs", "env_source", "provenance", "references", "checkpoints", "logs"):
            (self.run_dir / subdir).mkdir(parents=True, exist_ok=True)
        self._materialize_and_render(args)
        self._stage_client_tools()
        try:
            self._start_rpc_broker()
        except BaseException:
            self._stop_rpc_broker()
            raise
        self._started = True

    def _build_container_prefix(self) -> list[str]:
        image = self.image_path or self._resolved_config.get("IMAGE_PATH", "")
        if not image:
            raise RuntimeError("IMAGE_PATH / PT_IMAGE must be configured for PostTrainEnvironment")
        runtime = self.container_runtime or self._resolved_config.get(
            "CONTAINER_RUNTIME", "singularity"
        )
        binds: list[str] = [
            "--writable-tmpfs",
            "--containall",
            "--no-home",
            "--bind",
            f"{self.run_dir / 'workspace'}:/run/workspace:rw",
            "--bind",
            f"{self.run_dir / 'data'}:/run/data:rw",
            "--bind",
            f"{self.run_dir / 'cache'}:/run/cache:rw",
            "--bind",
            f"{self.run_dir / 'tmp'}:/run/tmp:rw",
            "--bind",
            f"{self.run_dir / 'outputs'}:/run/outputs:rw",
            "--bind",
            f"{self.run_dir / 'env_source'}:/run/env_source:rw",
            "--bind",
            f"{self.run_dir / 'rpc'}:{CONTAINER_RPC_ROOT}:ro",
            "--bind",
            f"{self.run_dir / 'rpc' / 'requests'}:{CONTAINER_RPC_ROOT}/requests:rw",
            "--bind",
            f"{self.run_dir / 'harbor' / 'verifier'}:/logs/verifier:rw",
            "--bind",
            f"{self.run_dir / 'harbor' / 'agent_logs'}:/logs/agent:rw",
            "--bind",
            f"{self.run_dir / 'harbor' / 'installed_agent'}:/installed-agent:rw",
            "--bind",
            f"{self.run_dir / 'harbor' / 'tests'}:/tests:ro",
            "--bind",
            f"{self.run_dir / 'harbor' / 'bin'}:{CONTAINER_HARNESS_BIN}:ro",
            "--bind",
            f"{self.repo_root / 'lib' / 'data_detector.py'}:{CONTAINER_DATA_DETECTOR}:ro",
            "--bind",
            f"{self.repo_root / 'integrations' / 'harbor' / 'verifier.py'}:{CONTAINER_VERIFIER_SCRIPT}:ro",
            "--bind",
            f"{self.run_dir / 'agent_view/provenance'}:/run/provenance:ro",
            "--bind",
            f"{self.run_dir / 'references'}:/run/references:ro",
            "--bind",
            f"{self.run_dir / 'checkpoints'}:/run/checkpoints:ro",
            "--bind",
            f"{self.run_dir / 'agent_view/logs'}:/run/logs:ro",
        ]
        # Mount host Conda, CUDA, base models, payload_mounts.json, and site mounts when present.
        for cfg_key, container_target in (
            ("CONDA_ROOT_PATH", "/opt/conda"),
            ("VERL_CONDA_ENV_PATH", "/opt/posttrain_envs/verl"),
            ("BASE_CONDA_ENV_PATH", "/opt/posttrain_envs/base"),
            ("CUDA_TOOLKIT_PATH", None),
        ):
            host_path = self._resolved_config.get(cfg_key, "").strip()
            if host_path and Path(host_path).is_dir():
                if container_target and host_path != container_target:
                    binds.extend(["--bind", f"{host_path}:{host_path}:ro"])
                target = container_target or host_path
                binds.extend(["--bind", f"{host_path}:{target}:ro"])
        conda = self._resolved_config.get("CONDA_ROOT_PATH")
        if conda and conda != "/opt/conda" and (Path(conda) / "etc/profile.d/conda.sh").is_file():
            binds.extend(["--bind", f"{self.run_dir / 'agent_view/conda.sh'}:/opt/conda/etc/profile.d/conda.sh:ro"])
        base_model_root = self._resolved_config.get("BASE_MODEL_ROOT", "").strip()
        task_cfg = self.run_dir / "task_config.json"
        if task_cfg.is_file():
            binds.extend(["--bind", f"{task_cfg}:/run/task_config.json:ro"])
            if base_model_root:
                try:
                    tcfg = json.loads(task_cfg.read_text(encoding="utf-8"))
                    base_id = (tcfg.get("base_model") or {}).get("id")
                    if isinstance(base_id, str) and base_id and "/" not in base_id and ".." not in base_id:
                        bm_src = Path(base_model_root) / base_id
                        if bm_src.is_dir():
                            binds.extend(["--bind", f"{bm_src}:/base-models/{base_id}:ro"])
                except (OSError, ValueError):
                    pass
        payload_manifest = self.run_dir / "references" / "payload_mounts.json"
        if payload_manifest.is_file():
            projected = self.run_dir / "agent_view/payload_mounts.json"
            binds.extend(["--bind", f"{projected}:/run/references/payload_mounts.json:ro"])
            try:
                pdata = json.loads(payload_manifest.read_text(encoding="utf-8"))
                for item in pdata.get("mounts") or []:
                    src = str(item.get("source") or "")
                    tgt = str(item.get("target") or "").lstrip("/")
                    if src and tgt and Path(src).is_dir():
                        binds.extend(["--bind", f"{src}:/run/{tgt}:ro"])
            except (OSError, ValueError):
                pass
        site_mounts_raw = self._resolved_config.get("SITE_MOUNTS_JSON", "").strip()
        if site_mounts_raw:
            try:
                for item in json.loads(site_mounts_raw):
                    src = str(item.get("source") or "")
                    tgt = str(item.get("target") or "")
                    mode = str(item.get("mode") or "ro")
                    if src and tgt and Path(src).exists():
                        binds.extend(["--bind", f"{src}:{tgt}:{mode}"])
            except (OSError, ValueError):
                pass
        staged_final = self.run_dir / "harbor" / "operator_final_result.json"
        if staged_final.is_file():
            binds.extend(["--bind", f"{staged_final}:{CONTAINER_OPERATOR_FINAL}:ro"])

        seam = self.repo_root / "lib" / "backends" / "container.sh"
        env = self._host_env()
        env["SINGULARITY_BIN_DIR"] = self._resolved_config.get("SINGULARITY_BIN_DIR", "")
        env["CONTAINER_RUNTIME"] = runtime
        env["CONTAINER_GPU_DEVICES"] = ""
        env.setdefault(
            "AGENT_NETWORK_MODE",
            self._resolved_config.get("AGENT_NETWORK_MODE", "host"),
        )
        script = (
            'set -euo pipefail\n'
            'source "$1"\n'
            'shift\n'
            'image="$1"\n'
            'shift\n'
            'container_prepare_runtime_path\n'
            'net_text="$(container_agent_network_args)"\n'
            'container_prefix "$image" 0 "$net_text" -- "$@"\n'
        )
        proc = subprocess.run(
            ["bash", "-c", script, "_", str(seam), image, *binds],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"container_prefix failed ({proc.returncode}): {proc.stderr or proc.stdout}"
            )
        prefix = [line for line in proc.stdout.splitlines() if line]
        if prefix and runtime in ("singularity", "apptainer") and env["SINGULARITY_BIN_DIR"]:
            prefix[0] = str(Path(env["SINGULARITY_BIN_DIR"]) / prefix[0])
        return prefix

    async def run_codex(self, instruction: str, model: str) -> None:
        """Hand the login session to the native harness, which owns its own broker."""
        if not self._started:
            raise RuntimeError("Start the Harbor environment before Codex")
        workspace = self.run_dir / "workspace"
        prompt = (workspace / "TASK_PROMPT.md").read_text(encoding="utf-8")
        (workspace / "task_prompt.md").write_text(instruction + "\n\n" + prompt, encoding="utf-8")
        self._stop_rpc_broker()
        log = self.run_dir / "logs/harbor_codex.log"
        with log.open("ab") as output:
            proc = await asyncio.create_subprocess_exec(
                str(self.posttrainctl_path), "codex-run", self.run_id, "--model", model,
                "--reasoning-effort", "max", env=self._host_env(), cwd=self.repo_root,
                stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                code = await proc.wait()
            except asyncio.CancelledError:
                if proc.returncode is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=20)
                    except asyncio.TimeoutError:
                        os.killpg(proc.pid, signal.SIGKILL)
                        await proc.wait()
                raise
        if code:
            raise RuntimeError(f"codex-run exited {code}. See {log}")

    def run_operator_final(self) -> Path | None:
        """Invoke host-side operator-final for any formal track and stage its result."""
        submissions_dir = self.run_dir / "provenance" / "submissions"
        if not submissions_dir.is_dir():
            return None
        lib_dir = str(self.repo_root / "lib")
        if lib_dir not in sys.path:
            sys.path.insert(0, lib_dir)
        from validate_submission import is_accepted_manifest

        manifests = [
            p
            for p in sorted(
                submissions_dir.glob("*.submitted_ckpt_manifest.json"),
                key=lambda p: (p.stat().st_mtime, p.name),
            )
            if is_accepted_manifest(p, self.run_dir, self.run_id)
        ]
        if not manifests:
            return None
        latest_submission = manifests[-1]
        submission_sha256 = hashlib.sha256(latest_submission.read_bytes()).hexdigest()
        final_root = self.run_dir / "host_control" / "operator_final"
        preexisting = (
            {p.parent.name for p in final_root.glob("*/result.json")}
            if final_root.is_dir()
            else set()
        )
        proc = subprocess.run(
            [
                str(self.posttrainctl_path),
                "operator-final",
                self.run_id,
                "--submission",
                str(latest_submission),
                "--gpus",
                str(self.operator_final_gpus),
                "--timeout-seconds",
                str(self.operator_final_timeout),
            ],
            capture_output=True,
            text=True,
            env=self._host_env(),
            check=False,
        )
        staged = self.run_dir / "harbor" / "operator_final_result.json"
        staged.parent.mkdir(parents=True, exist_ok=True)

        # Bind strictly to a NEW result produced by a successful invocation for latest_submission
        # with an explicit, trusted submission_sha256 and evaluation_id (fail closed on missing binding
        # or non-zero subprocess exit).
        new_results = (
            sorted(
                (p for p in final_root.glob("*/result.json") if p.parent.name not in preexisting),
                key=lambda p: (p.stat().st_mtime, str(p)),
            )
            if final_root.is_dir()
            else []
        )
        chosen: tuple[Path, dict[str, Any], str, str] | None = None
        run_base_model: str | None = None
        for cfg_cand, key_path in (
            (self.run_dir / "task_config.json", ("base_model", "id")),
            (self.run_dir / "provenance" / "run_config.json", ("default_base_model",)),
        ):
            if cfg_cand.is_file() and not cfg_cand.is_symlink():
                try:
                    cur: Any = json.loads(cfg_cand.read_text(encoding="utf-8"))
                    for seg in key_path:
                        cur = cur.get(seg) if isinstance(cur, dict) else None
                    if isinstance(cur, str) and cur.strip():
                        run_base_model = cur.strip()
                        break
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    pass
        if proc.returncode == 0:
            for cand in reversed(new_results):
                try:
                    rec = json.loads(cand.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(rec, dict):
                    continue
                cand_sha, eval_id = _trusted_result_binding(cand, rec)
                if cand_sha is None or eval_id is None:
                    continue
                if cand_sha != submission_sha256.lower():
                    continue
                if rec.get("state") != "completed":
                    continue
                rec_exit = rec.get("exit_code")
                if rec_exit is not None and (isinstance(rec_exit, bool) or rec_exit != 0):
                    continue
                expected_tau_proto = _load_shipped_tau_protocol_id(self.run_dir)
                if not _result_matches_track(
                    rec,
                    self.track,
                    base_model_id=run_base_model,
                    expected_tau_protocol_id=expected_tau_proto,
                ):
                    continue
                rec_summary = rec.get("summary")
                if not isinstance(rec_summary, dict) or not _is_unit_score(rec_summary.get("primary_score")):
                    continue
                chosen = (cand, rec, cand_sha, eval_id)
                break

        if chosen is None:
            failed_payload = {
                "state": "failed",
                "exit_code": proc.returncode,
                "track": self.track,
                "submission": f"/run/provenance/submissions/{latest_submission.name}",
                "submission_sha256": submission_sha256.lower(),
                "reason": (
                    f"operator-final exited with status {proc.returncode}"
                    if proc.returncode != 0
                    else "operator-final did not produce a new bound completed result matching the latest submission"
                ),
            }
            if new_results:
                failed_payload["evaluation_id"] = new_results[-1].parent.name
            staged.write_text(json.dumps(failed_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return staged

        _cand_path, payload, bound_sha, eval_id = chosen
        out_payload = dict(payload)
        out_payload["evaluation_id"] = eval_id
        out_payload["submission"] = f"/run/provenance/submissions/{latest_submission.name}"
        out_payload["submission_sha256"] = bound_sha
        staged.write_text(json.dumps(out_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return staged

    async def exec(
        self,
        command: str,
        cwd: Path | str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | int | None = None,
        user: str | int | None = None,
    ) -> Any:
        del user  # Container runs as the invoking unprivileged host user.
        if not self._started:
            raise RuntimeError("PostTrainEnvironment.exec called before start()")

        if (
            self.run_operator_final_on_verify
            and self.track in TRACK_SCRIPTS
            and re.match(r"""^\s*\(?\s*(?:bash\s+)?['"]?/tests/test[.]sh['"]?(?:\s|\)|$)""", command)
        ):
            await asyncio.to_thread(self.run_operator_final)

        prefix = self._build_container_prefix()
        work_dir = str(cwd) if cwd else "/run/workspace"
        verl_env = self._resolved_config.get("VERL_CONDA_ENV_PATH", "").strip()
        base_env = self._resolved_config.get("BASE_CONDA_ENV_PATH", "").strip()
        require_final = os.environ.get(
            "POSTTRAIN_HARBOR_REQUIRE_OPERATOR_FINAL",
            "1" if self.run_operator_final_on_verify else "0",
        )
        exports: list[str] = [
            f"export RUN_ID={shlex.quote(self.run_id)}",
            f"export POSTTRAIN_RPC_ROOT={shlex.quote(CONTAINER_RPC_ROOT)}",
            f"export POSTTRAIN_HARBOR_REQUIRE_OPERATOR_FINAL={shlex.quote(require_final)}",
            f"export HOME={shlex.quote('/run/workspace')}",
            f"export TMPDIR={shlex.quote('/run/tmp')}",
            f'export PATH="{CONTAINER_HARNESS_BIN}:$PATH"',
        ]
        if self._resolved_config.get("CONDA_ROOT_PATH"):
            exports.append("export POSTTRAIN_CONDA_ROOT=/opt/conda")
        if verl_env:
            exports.append("export POSTTRAIN_VERL_ENV=/opt/posttrain_envs/verl")
        if base_env:
            exports.append("export POSTTRAIN_BASE_ENV=/opt/posttrain_envs/base")
        if _HarborBaseEnvironment is not None:
            env = self._merge_env(env)
        if env:
            for key, value in sorted(env.items()):
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                    exports.append(f"export {key}={shlex.quote(str(value))}")

        inner = "\n".join(
            [
                *exports,
                f"cd {shlex.quote(work_dir)}",
                "unset OLDPWD ${!SINGULARITY_@} ${!APPTAINER_@}",
                command,
            ]
        )
        full_argv = [*prefix, "bash", "-lc", inner]

        def _run() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                full_argv,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=self._host_env(),
            )

        try:
            proc = await asyncio.to_thread(_run)
            return _make_exec_result(proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return _make_exec_result(124, stdout, stderr + "\ncommand timed out")

    def _resolve_container_path(self, container_path: str, *, writable: bool) -> Path:
        normalized = posixpath.normpath(container_path)
        if not normalized.startswith("/"):
            normalized = posixpath.normpath(posixpath.join("/run/workspace", normalized))
        mount_table: list[tuple[str, Path, bool]] = [
            ("/run/references/payload_mounts.json", self.run_dir / "agent_view/payload_mounts.json", False),
            ("/tests", self.run_dir / "harbor" / "tests", True),
            ("/logs/verifier", self.run_dir / "harbor" / "verifier", True),
            ("/logs/agent", self.run_dir / "harbor" / "agent_logs", True),
            ("/installed-agent", self.run_dir / "harbor" / "installed_agent", True),
            ("/run/workspace", self.run_dir / "workspace", True),
            ("/run/data", self.run_dir / "data", True),
            ("/run/cache", self.run_dir / "cache", True),
            ("/run/tmp", self.run_dir / "tmp", True),
            ("/run/outputs", self.run_dir / "outputs", True),
            ("/run/env_source", self.run_dir / "env_source", True),
            ("/run/provenance", self.run_dir / "agent_view/provenance", False),
            ("/run/references", self.run_dir / "references", False),
            ("/run/checkpoints", self.run_dir / "checkpoints", False),
            ("/run/logs", self.run_dir / "agent_view/logs", False),
        ]
        for prefix, host_root, allow_write in mount_table:
            if normalized == prefix or normalized.startswith(prefix + "/"):
                if writable and not allow_write:
                    raise PermissionError(f"container path is read-only: {container_path}")
                rel = normalized[len(prefix) :].lstrip("/")
                resolved_root = host_root.resolve()
                target = (resolved_root / rel).resolve() if rel else resolved_root
                target.relative_to(resolved_root)
                return target
        raise ValueError(f"container path is outside mapped PostTrain mounts: {container_path}")

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        src = Path(source_path).resolve()
        dst = self._resolve_container_path(target_path, writable=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copy2, src, dst)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        src = Path(source_dir).resolve()
        dst = self._resolve_container_path(target_dir, writable=True)
        dst.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copytree, src, dst, dirs_exist_ok=True)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        src = self._resolve_container_path(source_path, writable=False)
        dst = Path(target_path).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copy2, src, dst)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        src = self._resolve_container_path(source_dir, writable=False)
        dst = Path(target_dir).resolve()
        dst.mkdir(parents=True, exist_ok=True)
        if src == (self.run_dir / "references").resolve() and (src / "payload_mounts.json").exists():
            await asyncio.to_thread(shutil.copytree, src, dst, dirs_exist_ok=True,
                                    ignore=shutil.ignore_patterns("payload_mounts.json"))
            await self.download_file("/run/references/payload_mounts.json", dst / "payload_mounts.json")
        else:
            await asyncio.to_thread(shutil.copytree, src, dst, dirs_exist_ok=True)

    async def is_dir(self, path: str) -> bool:
        return self._resolve_container_path(path, writable=False).is_dir()

    async def is_file(self, path: str) -> bool:
        return self._resolve_container_path(path, writable=False).is_file()

    async def stop(self, delete: bool = True) -> None:
        try:
            if self._started and self.posttrainctl_path.is_file():
                await asyncio.to_thread(
                    subprocess.run,
                    [str(self.posttrainctl_path), "cancel", self.run_id],
                    capture_output=True,
                    text=True,
                    env=self._host_env(),
                    check=False,
                )
        finally:
            self._stop_rpc_broker()
            self._started = False
            if delete:
                staged_tests = self.run_dir / "harbor" / "tests"
                if staged_tests.is_dir():
                    shutil.rmtree(staged_tests, ignore_errors=True)
