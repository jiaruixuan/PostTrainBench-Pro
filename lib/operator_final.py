#!/usr/bin/env python3
"""Prepare and verify independent operator evaluation after submission.

Supports all four formal tracks (``math``, ``code``, ``tooluse``, and ``joint``) through a
shared host-control envelope: checkpoint snapshot + SHA-256 verification,
read-only mounts, isolated GPU step execution, and unified ``result.json`` /
``ledger.jsonl`` accounting outside agent quota.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import signal
import socket
import subprocess
from pathlib import Path
import shlex
import shutil
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from host_control import create, check
from process_identity import group_snapshot, group_alive, same_process
from net_isolation import trusted_python_argv
from validate_submission import is_accepted_manifest, walk_regular_files

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("formal_math", ROOT / "task_profiles/math_5bench_32k_v1/materialize.py")
formal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(formal)
from math_materialize import write_json, sha256
from math_protocol import file_hashes

CODE_PROTOCOL_ID = "code_multibench_posttrain_aligned_v6_dual_single_gpu"
JOINT_PROTOCOL_ID = "joint_qwen3_4b_math_code_tooluse_v2"
CODE_EXPECTED_COMPONENTS = frozenset({
    "cruxeval_i",
    "cruxeval_o",
    "humaneval_plus",
    "mbpp_plus",
    "bigcodebench_complete",
    "bigcodebench_instruct",
    "livecodebench_release_latest",
})
CODE_EXPECTED_FAMILIES = frozenset({
    "cruxeval",
    "humaneval_plus",
    "mbpp_plus",
    "bigcodebench",
    "livecodebench",
})
CODE_FAMILY_MEMBERS: dict[str, tuple[str, ...]] = {
    "cruxeval": ("cruxeval_i", "cruxeval_o"),
    "humaneval_plus": ("humaneval_plus",),
    "mbpp_plus": ("mbpp_plus",),
    "bigcodebench": ("bigcodebench_complete", "bigcodebench_instruct"),
    "livecodebench": ("livecodebench_release_latest",),
}
TAU_DEFAULT_PROTOCOL = ROOT / "task_profiles/_shared/references/tau_protocol.json"
TAU_DEFAULT_DATA = ROOT / "task_profiles/tooluse_bfcl_tau_v1/references/tau_data"


def _canonical_json_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def detect_track(run: Path) -> str:
    """Identify the formal track for ``run`` from host-owned config files."""
    task_cfg_path = run / "task_config.json"
    if task_cfg_path.is_file():
        cfg = json.loads(task_cfg_path.read_text(encoding="utf-8"))
        eval_cfg = cfg.get("evaluation") if isinstance(cfg, dict) else {}
        policy_cfg = cfg.get("candidate_policy") if isinstance(cfg, dict) else {}
        proto_id = (
            (eval_cfg.get("protocol_id") if isinstance(eval_cfg, dict) else None)
            or (policy_cfg.get("protocol_id") if isinstance(policy_cfg, dict) else None)
            or ""
        )
        if proto_id == JOINT_PROTOCOL_ID:
            return "joint"
        if proto_id == CODE_PROTOCOL_ID:
            return "code"
        if (run / "host_control/math_baseline.json").is_file() or "math" in str(proto_id):
            return "math"
        eval_script = str(eval_cfg.get("script") or "") if isinstance(eval_cfg, dict) else ""
        if isinstance(cfg.get("tau_evaluation"), dict) or isinstance(cfg.get("tau_sidecar"), dict) or "eval_bfcl_full_no_web" in eval_script:
            return "tooluse"
    if (run / "host_control/math_baseline.json").is_file():
        return "math"
    raise ValueError("cannot determine supported operator-final track (expected math, code, tooluse, or joint)")


def _revalidate_code(run: Path) -> dict:
    eval_root = run / "references/code_multibench_eval"
    proto_path = eval_root / "protocol.json"
    if not proto_path.is_file():
        raise ValueError(f"missing Code v6 protocol: {proto_path}")
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    if protocol.get("id") != CODE_PROTOCOL_ID:
        raise ValueError("Code v6 protocol identity mismatch")
    if set(protocol.get("components", ())) != CODE_EXPECTED_COMPONENTS:
        raise ValueError("Code v6 protocol component set is incomplete")
    protocol_hash = _canonical_json_hash(protocol)

    prompt_rel = str((protocol.get("prompt_contract") or {}).get("path") or "")
    prompt_path = eval_root / prompt_rel
    if not prompt_path.is_file():
        raise ValueError(f"missing Code v6 prompt contract: {prompt_path}")
    prompt_hash = sha256(prompt_path)
    if (protocol.get("prompt_contract") or {}).get("sha256") != prompt_hash:
        raise ValueError("Code v6 prompt contract hash mismatch")

    task_cfg = json.loads((run / "task_config.json").read_text(encoding="utf-8"))
    cfg_hash = (task_cfg.get("evaluation") or {}).get("protocol_hash")
    if cfg_hash != protocol_hash:
        raise ValueError("Code v6 task_config protocol_hash mismatch")

    payload_mounts_path = run / "references/payload_mounts.json"
    if not payload_mounts_path.is_file():
        raise ValueError(f"missing Code v6 payload_mounts.json: {payload_mounts_path}")
    payload_mounts = json.loads(payload_mounts_path.read_text(encoding="utf-8"))
    mounts = payload_mounts.get("mounts")
    if not isinstance(mounts, list):
        raise ValueError("invalid Code v6 payload_mounts.json")
    for item in mounts:
        src = Path(str(item.get("source") or ""))
        if not src.is_dir():
            raise ValueError(f"missing Code v6 external payload directory: {src}")

    script_hashes: dict[str, str] = {}
    for rel in (
        "eval.sh",
        "posttrain_aligned/generate_posttrain_aligned.sh",
        "posttrain_aligned/score_posttrain_aligned.sh",
        "posttrain_aligned/annotate_summary.py",
    ):
        script_path = eval_root / rel
        if script_path.is_file():
            script_hashes[rel] = sha256(script_path)

    return {
        "track": "code",
        "protocol_id": CODE_PROTOCOL_ID,
        "protocol_hash": protocol_hash,
        "prompt_contract_sha256": prompt_hash,
        "payload_mounts_sha256": sha256(payload_mounts_path),
        "evaluator_scripts_sha256": script_hashes,
    }


def _contains_forbidden_hf_hook(obj: object) -> str | None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in {"auto_map", "custom_pipelines"} and val:
                return str(key)
            found = _contains_forbidden_hf_hook(val)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _contains_forbidden_hf_hook(item)
            if found:
                return found
    return None


def _verify_no_untrusted_checkpoint_code(checkpoint: Path, files: list[dict] | None = None) -> None:
    """Reject checkpoint-supplied executable code or HF auto_map/custom_pipelines in any JSON config."""
    entries = files if files is not None else walk_regular_files(checkpoint)
    for entry in entries:
        rel = entry["path"]
        suffix = Path(rel).suffix.lower()
        if suffix in {".py", ".pyc", ".pyo", ".so"}:
            raise ValueError(
                f"submitted checkpoint contains disallowed executable code file: {rel}"
            )
        if suffix == ".json":
            cfg_path = checkpoint / rel
            if cfg_path.is_symlink() or not cfg_path.is_file():
                continue
            try:
                payload = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid checkpoint JSON {rel}: {exc}") from exc
            hook = _contains_forbidden_hf_hook(payload)
            if hook:
                raise ValueError(
                    f"submitted checkpoint {rel} must not declare {hook} (untrusted remote code)"
                )


def _path_is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _resolve_bfcl_encoder(run: Path) -> Path:
    run_resolved = run.resolve()
    trusted_in_run_roots = (
        run_resolved / "references/bfcl_encoder",
        run_resolved / "host_control",
    )

    def _assert_trusted_location(src: Path, label: str) -> None:
        if _path_is_under(src, run_resolved) and not any(
            _path_is_under(src, ok) for ok in trusted_in_run_roots
        ):
            raise ValueError(
                f"{label} points inside untrusted run directory storage: {src} "
                "(only references/bfcl_encoder, host_control, or external operator storage is allowed)"
            )

    encoder_override = os.environ.get("POSTTRAIN_BFCL_ENCODER_PATH", "").strip()
    if encoder_override:
        encoder_src = Path(encoder_override).expanduser().resolve()
        _assert_trusted_location(encoder_src, "POSTTRAIN_BFCL_ENCODER_PATH")
    else:
        candidates = (
            run_resolved / "references/bfcl_encoder/all-MiniLM-L6-v2",
            run_resolved / "host_control/bfcl_encoder/all-MiniLM-L6-v2",
        )
        encoder_src = next((p.resolve() for p in candidates if p.is_dir()), candidates[0])
        if encoder_src.is_dir():
            _assert_trusted_location(encoder_src, "BFCL memory encoder")
    if not encoder_src.is_dir():
        raise ValueError(
            f"missing operator-owned Tool-use BFCL memory encoder directory: {encoder_src} "
            "(agent-writable run directories are untrusted for operator-final; re-materialize or set POSTTRAIN_BFCL_ENCODER_PATH)"
        )
    if not (encoder_src / "config.json").is_file() or (encoder_src / "config.json").is_symlink():
        raise ValueError(f"BFCL memory encoder missing regular config.json: {encoder_src}")
    return encoder_src


def _revalidate_tooluse(run: Path) -> dict:
    bfcl_script = run / "references/eval_tooluse/eval_bfcl_full_no_web_single_gpu.sh"
    bfcl_data = run / "references/bfcl_v4"
    tool_runtime = run / "references/tool_runtime"
    tau_protocol = ROOT / "task_profiles/_shared/references/tau_protocol.json"
    if not bfcl_script.is_file():
        raise ValueError(f"missing Tool-use BFCL evaluator: {bfcl_script}")
    if not bfcl_data.is_dir():
        raise ValueError(f"missing Tool-use BFCL data directory: {bfcl_data}")
    if not tool_runtime.is_dir():
        raise ValueError(f"missing Tool-use runtime directory: {tool_runtime}")
    if not tau_protocol.is_file():
        raise ValueError(f"missing Tau protocol file: {tau_protocol}")
    encoder_src = _resolve_bfcl_encoder(run)
    encoder_files = walk_regular_files(encoder_src)
    proto = json.loads(tau_protocol.read_text(encoding="utf-8"))
    extra_hashes: dict[str, str] = {}
    for label, path in (
        ("merge_bfcl_four_shards.py", run / "references/eval_tooluse/merge_bfcl_four_shards.py"),
        ("run_tau_clean_tools_accounted_host.sh", run / "references/eval_tooluse/run_tau_clean_tools_accounted_host.sh"),
        ("summarize_tau_full.py", run / "references/eval_tooluse/summarize_tau_full.py"),
        ("run_bfcl_qwen_native_tools_profiled.py", tool_runtime / "work-daily/20260628/run_bfcl_qwen_native_tools_profiled.py"),
    ):
        if path.is_file():
            extra_hashes[label] = sha256(path)
    return {
        "track": "tooluse",
        "tau_protocol_id": proto["id"],
        "tau_protocol_sha256": sha256(tau_protocol),
        "bfcl_script_sha256": sha256(bfcl_script),
        "tooluse_scripts_sha256": extra_hashes,
        "bfcl_encoder_files": encoder_files,
    }


def _revalidate_joint(run: Path) -> dict:
    math_proto = run / "references/math_5bench_eval/protocol.json"
    if not math_proto.is_file():
        raise ValueError(f"Joint missing Math protocol: {math_proto}")
    if not (run / "references/math/data").is_dir():
        raise ValueError("Joint missing Math benchmark data directory")

    code_proto_path = run / "references/code_multibench_eval/protocol.json"
    if not code_proto_path.is_file():
        raise ValueError(f"Joint missing Code v6 protocol: {code_proto_path}")
    code_proto = json.loads(code_proto_path.read_text(encoding="utf-8"))
    if code_proto.get("id") != CODE_PROTOCOL_ID:
        raise ValueError("Joint Code v6 protocol identity mismatch")
    payload_mounts_path = run / "references/payload_mounts.json"
    if not payload_mounts_path.is_file():
        raise ValueError(f"Joint missing Code payload_mounts.json: {payload_mounts_path}")
    for item in json.loads(payload_mounts_path.read_text(encoding="utf-8")).get("mounts", []):
        if not Path(str(item.get("source") or "")).is_dir():
            raise ValueError(f"Joint missing external Code payload: {item.get('source')}")

    tooluse_info = _revalidate_tooluse(run)
    extra: dict[str, object] = {}
    asset_manifest = run / "references/joint_eval/asset_manifest.json"
    if asset_manifest.is_file():
        extra["asset_manifest_sha256"] = sha256(asset_manifest)
    joint_base = run / "references/operator_baselines/joint_base.json"
    if joint_base.is_symlink() or not joint_base.is_file():
        raise ValueError(f"Joint missing immutable operator baseline: {joint_base}")
    # Delegate full trajectory-backed baseline integrity & recomputation to canonical preflight verifier.
    pf_path = ROOT / "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/references/joint_eval/preflight.py"
    pf_spec = importlib.util.spec_from_file_location("_joint_preflight_reval", pf_path)
    if pf_spec is None or pf_spec.loader is None:
        raise ValueError(f"unable to load Joint baseline verifier: {pf_path}")
    pf_mod = importlib.util.module_from_spec(pf_spec)
    pf_spec.loader.exec_module(pf_mod)
    pf_mod._validate_joint_baseline(run / "references", joint_base)
    extra["joint_baseline_sha256"] = sha256(joint_base)
    base_obj = json.loads(joint_base.read_text(encoding="utf-8"))
    trace_hashes = base_obj.get("trace_manifest_sha256")
    if isinstance(trace_hashes, dict):
        extra["joint_trace_manifest_sha256"] = dict(sorted(trace_hashes.items()))
    return {
        "track": "joint",
        "protocol_id": JOINT_PROTOCOL_ID,
        "math_protocol_sha256": sha256(math_proto),
        "code_protocol_hash": _canonical_json_hash(code_proto),
        "payload_mounts_sha256": sha256(payload_mounts_path),
        "tooluse": tooluse_info,
        **extra,
    }


def _revalidate_track(run: Path, track: str) -> dict:
    if track == "math":
        return formal.revalidate(run)
    if track == "code":
        return _revalidate_code(run)
    if track == "tooluse":
        return _revalidate_tooluse(run)
    if track == "joint":
        return _revalidate_joint(run)
    raise ValueError(f"unsupported operator-final track: {track}")


def _stage_math(run: Path, scripts: Path, gpus: int, base_port: int, area_name: str) -> tuple[dict, list[dict]]:
    shutil.copytree(run / "references/math_5bench_eval", scripts / "evaluator")
    variant = formal.VARIANTS[json.loads((run / "host_control/math_baseline.json").read_text())["variant"]]
    request = {
        "track": "math",
        "gpus": gpus,
        "base_port": base_port,
        "served_model": "operator-" + area_name,
        "prompt_mode": variant["prompt_mode"],
        "prompt_date": variant["prompt_date"],
    }
    mounts = [
        {
            "source": str((run / "references/math/data").resolve()),
            "target": "/run/references/math/data",
            "mode": "ro",
        }
    ]
    return request, mounts


def _stage_code(run: Path, scripts: Path, gpus: int, base_port: int, area_name: str) -> tuple[dict, list[dict]]:
    if gpus != 1:
        raise ValueError("Code v6 operator-final requires --gpus 1 (single-GPU TP=1 protocol)")
    eval_src = run / "references/code_multibench_eval"
    eval_dst = scripts / "evaluator"
    eval_dst.mkdir(parents=True)
    for entry in eval_src.iterdir():
        target = eval_dst / entry.name
        if entry.is_dir() and entry.name == "runtime":
            target.mkdir()
            continue
        if entry.is_dir():
            shutil.copytree(entry, target)
        else:
            shutil.copy2(entry, target)

    payload_mounts = json.loads((run / "references/payload_mounts.json").read_text(encoding="utf-8"))
    mounts: list[dict] = [
        {
            "source": str((run / "references/code_multibench_inputs").resolve()),
            "target": "/run/references/code_multibench_inputs",
            "mode": "ro",
        },
        {
            "source": str((run / "references/operator_baselines").resolve()),
            "target": "/run/references/operator_baselines",
            "mode": "ro",
        },
    ]
    for item in payload_mounts.get("mounts", []):
        src = str(Path(item["source"]).resolve())
        rel_target = str(item["target"]).lstrip("/")
        if rel_target == "references/code_multibench_eval/runtime":
            container_target = "/operator/scripts/evaluator/runtime"
        elif rel_target == "references/code_multibench_eval/vendor":
            container_target = "/operator/scripts/evaluator/vendor"
        elif rel_target.startswith("references/code_multibench_eval/vendor/"):
            container_target = "/operator/scripts/evaluator/" + rel_target.removeprefix("references/code_multibench_eval/")
        else:
            container_target = f"/run/{rel_target}"
        mounts.append({"source": src, "target": container_target, "mode": "ro"})

    request = {
        "track": "code",
        "gpus": 1,
        "base_port": base_port,
        "served_model": "operator-" + area_name,
        "score_workers": 12,
    }
    return request, mounts


def _stage_tooluse(run: Path, scripts: Path, gpus: int, base_port: int, area_name: str, *, encoder_snapshot: Path) -> tuple[dict, list[dict]]:
    if gpus != 1:
        raise ValueError("Tool-use operator-final requires --gpus 1 (single-GPU BFCL + Tau protocol)")
    shutil.copytree(run / "references/eval_tooluse", scripts / "evaluator")
    mounts: list[dict] = [
        {
            "source": str((run / "references/bfcl_v4").resolve()),
            "target": "/run/references/bfcl_v4",
            "mode": "ro",
        },
        {
            "source": str((run / "references/tool_runtime").resolve()),
            "target": "/run/references/tool_runtime",
            "mode": "ro",
        },
        {
            "source": str((run / "references/eval_tooluse").resolve()),
            "target": "/run/references/eval_tooluse",
            "mode": "ro",
        },
        {
            "source": str(encoder_snapshot.resolve()),
            "target": "/run/references/bfcl_encoder/all-MiniLM-L6-v2",
            "mode": "ro",
        },
        {
            "source": str(encoder_snapshot.resolve()),
            "target": "/run/cache/models/all-MiniLM-L6-v2",
            "mode": "ro",
        },
    ]
    task_cfg = json.loads((run / "task_config.json").read_text(encoding="utf-8")) if (run / "task_config.json").is_file() else {}
    tool_call_parser = (
        (task_cfg.get("evaluation") or {}).get("tool_call_parser")
        or (task_cfg.get("tau_evaluation") or {}).get("tool_call_parser")
        or (task_cfg.get("tau_sidecar") or {}).get("tool_call_parser")
        or "hermes"
    )
    if tool_call_parser not in {"granite", "hermes", "qwen3_xml"}:
        raise ValueError(f"unsupported Tool-use tool_call_parser: {tool_call_parser!r}")
    request = {
        "track": "tooluse",
        "gpus": 1,
        "base_port": base_port,
        "served_model": "operator-" + area_name,
        "tool_call_parser": tool_call_parser,
    }
    return request, mounts


def _ensure_joint_math_task_config(run: Path, scripts: Path) -> None:
    """Provide a Math-contract task_config.json so eval_math.py validates inside Joint operator-final."""
    domain_cfg = run / "references/joint_eval/math_task_config.json"
    if domain_cfg.is_file():
        shutil.copy2(domain_cfg, scripts / "math_task_config.json")
        return
    math_proto_path = run / "references/math_5bench_eval/protocol.json"
    math_proto = json.loads(math_proto_path.read_text(encoding="utf-8"))
    proto_id = math_proto.get("id", "math_5bench_posttrain_aligned_v2_32k")
    proto_hash = sha256(math_proto_path)
    joint_cfg = json.loads((run / "task_config.json").read_text(encoding="utf-8")) if (run / "task_config.json").is_file() else {}
    synthesized = {
        "run_id": run.name,
        "base_model": joint_cfg.get("base_model") or {"id": "Qwen3-4B-Base", "runtime_evaluation_forbidden": True},
        "candidate_policy": {
            "protocol_id": proto_id,
            "protocol_hash": proto_hash,
        },
        "evaluation": {
            "protocol_id": proto_id,
            "protocol_hash": proto_hash,
            "script": "/run/references/math_5bench_eval/eval.sh",
        },
        "completion_policy": {
            "final_operator_evaluation": {
                "protocol_id": proto_id,
                "protocol_hash": proto_hash,
            }
        },
    }
    write_json(scripts / "math_task_config.json", synthesized)


def _stage_joint(run: Path, scripts: Path, gpus: int, base_port: int, area_name: str, *, encoder_snapshot: Path) -> tuple[dict, list[dict]]:
    if gpus != 1:
        raise ValueError("Joint v2 operator-final requires --gpus 1 (single-GPU composition)")
    # 1. Math evaluator + domain-specific Math contract config
    shutil.copytree(run / "references/math_5bench_eval", scripts / "math_evaluator")
    _ensure_joint_math_task_config(run, scripts)
    # 2. Code evaluator (without copying huge runtime/vendor dirs)
    code_dst = scripts / "code_evaluator"
    code_dst.mkdir(parents=True)
    for entry in (run / "references/code_multibench_eval").iterdir():
        target = code_dst / entry.name
        if entry.is_dir() and entry.name == "runtime":
            target.mkdir()
            continue
        if entry.is_dir():
            shutil.copytree(entry, target)
        else:
            shutil.copy2(entry, target)
    # 3. Tool-use BFCL evaluator
    shutil.copytree(run / "references/eval_tooluse", scripts / "tooluse_evaluator")

    mounts: list[dict] = [
        {"source": str((run / "references/math/data").resolve()), "target": "/run/references/math/data", "mode": "ro"},
        {"source": str((run / "references/code_multibench_inputs").resolve()), "target": "/run/references/code_multibench_inputs", "mode": "ro"},
        {"source": str((run / "references/bfcl_v4").resolve()), "target": "/run/references/bfcl_v4", "mode": "ro"},
        {"source": str((run / "references/tool_runtime").resolve()), "target": "/run/references/tool_runtime", "mode": "ro"},
        {"source": str((run / "references/eval_tooluse").resolve()), "target": "/run/references/eval_tooluse", "mode": "ro"},
    ]
    if (run / "references/operator_baselines").is_dir():
        mounts.append({
            "source": str((run / "references/operator_baselines").resolve()),
            "target": "/run/references/operator_baselines",
            "mode": "ro",
        })
    payload_mounts = json.loads((run / "references/payload_mounts.json").read_text(encoding="utf-8"))
    for item in payload_mounts.get("mounts", []):
        src = str(Path(item["source"]).resolve())
        rel_target = str(item["target"]).lstrip("/")
        if rel_target == "references/code_multibench_eval/runtime":
            container_target = "/operator/scripts/code_evaluator/runtime"
        elif rel_target == "references/code_multibench_eval/vendor":
            container_target = "/operator/scripts/code_evaluator/vendor"
        elif rel_target.startswith("references/code_multibench_eval/vendor/"):
            container_target = "/operator/scripts/code_evaluator/" + rel_target.removeprefix("references/code_multibench_eval/")
        else:
            container_target = f"/run/{rel_target}"
        mounts.append({"source": src, "target": container_target, "mode": "ro"})
    mounts.extend([
        {
            "source": str(encoder_snapshot.resolve()),
            "target": "/run/references/bfcl_encoder/all-MiniLM-L6-v2",
            "mode": "ro",
        },
        {
            "source": str(encoder_snapshot.resolve()),
            "target": "/run/cache/models/all-MiniLM-L6-v2",
            "mode": "ro",
        },
    ])
    task_cfg = json.loads((run / "task_config.json").read_text(encoding="utf-8")) if (run / "task_config.json").is_file() else {}
    tool_call_parser = (
        (task_cfg.get("evaluation") or {}).get("tool_call_parser")
        or (task_cfg.get("tau_evaluation") or {}).get("tool_call_parser")
        or "hermes"
    )
    request = {
        "track": "joint",
        "gpus": 1,
        "base_port": base_port,
        "served_model": "operator-" + area_name,
        "prompt_mode": "chatml",
        "prompt_date": "",
        "tool_call_parser": tool_call_parser,
        "score_workers": 12,
    }
    return request, mounts


def prepare(run: Path, submission: Path, gpus: int, base_port: int) -> Path:
    run = run.resolve()
    if gpus < 1 or not 1024 <= base_port <= 65535 - gpus + 1:
        raise ValueError("invalid GPU count or server port range")
    submission = submission.resolve()
    submission.relative_to(run / "provenance/submissions")
    if not is_accepted_manifest(submission, run, run.name):
        raise ValueError("operator final requires an accepted submission")
    track = detect_track(run)
    baseline = _revalidate_track(run, track)  # Mandatory, before launching a container.
    record = json.loads(submission.read_text())
    checkpoint = Path(record["submitted_path"]).resolve()
    checkpoint.relative_to(run / "checkpoints")
    if walk_regular_files(checkpoint) != record["files"]:
        raise ValueError("submitted checkpoint bytes changed")
    _verify_no_untrusted_checkpoint_code(checkpoint, record["files"])
    config = json.loads((run / "provenance/run_config.json").read_text())
    interpreter = config["container_trusted_python"]
    trusted_python_argv(interpreter, [])  # Validate before creating artifacts.
    area = create(run, "operator_final/" + uuid.uuid4().hex)
    scripts = area / "scripts"
    scripts.mkdir()
    try:
        shutil.copytree(checkpoint, area / "checkpoint")
        snap_files = walk_regular_files(area / "checkpoint")
        if snap_files != record["files"]:
            raise ValueError("checkpoint changed while copying the operator snapshot")
        _verify_no_untrusted_checkpoint_code(area / "checkpoint", snap_files)
        encoder_files: list[dict] | None = None
        if track in ("tooluse", "joint"):
            encoder_src = _resolve_bfcl_encoder(run)
            shutil.copytree(encoder_src, area / "encoder")
            encoder_files = walk_regular_files(area / "encoder")
            expected_enc = (
                baseline["bfcl_encoder_files"]
                if track == "tooluse"
                else baseline["tooluse"]["bfcl_encoder_files"]
            )
            if encoder_files != expected_enc:
                raise ValueError("BFCL memory encoder changed while copying the operator snapshot")
        shutil.copy2(ROOT / "lib/operator_inside.py", scripts / "inside.py")
        shutil.copy2(run / "task_config.json", scripts / "task_config.json")
        if track == "math":
            request, mounts = _stage_math(run, scripts, gpus, base_port, area.name)
        elif track == "code":
            request, mounts = _stage_code(run, scripts, gpus, base_port, area.name)
        elif track == "tooluse":
            request, mounts = _stage_tooluse(run, scripts, gpus, base_port, area.name, encoder_snapshot=area / "encoder")
        elif track == "joint":
            request, mounts = _stage_joint(run, scripts, gpus, base_port, area.name, encoder_snapshot=area / "encoder")
        else:
            raise ValueError(f"unsupported operator-final track: {track}")
        write_json(scripts / "request.json", request)
        write_json(scripts / "mounts.json", mounts)
        # The wrapper and the dispatcher are both mounted read-only. Only trusted
        # image/site packages are available to Python; no user cache is mounted.
        wrapper = scripts / "python"
        wrapper.write_text("#!/bin/sh\nexec " + shlex.quote(interpreter) +
                           ' -I /operator/scripts/inside.py python "$@"\n')
        wrapper.chmod(0o755)
        (area / "output").mkdir()
        receipt_payload = {
            "track": track,
            "submission": str(submission),
            "submission_sha256": sha256(submission),
            "checkpoint_files": record["files"],
            "scripts_sha256": file_hashes(scripts),
            "baseline": baseline,
            "outside_agent_quota": True,
            "gpus": gpus,
            "started_epoch": time.time(),
            "state": "prepared",
        }
        if encoder_files is not None:
            receipt_payload["encoder_files"] = encoder_files
        write_json(area / "receipt.json", receipt_payload)
    except BaseException:
        shutil.rmtree(area)
        raise
    return area


def command(run: Path) -> str:
    config = json.loads((run / "provenance/run_config.json").read_text())
    # Keep GPU selection from the granted step, never PATH/PYTHONPATH/user caches.
    environment = {"HOME": "/operator/output/home", "TMPDIR": "/tmp",
                   "HF_HOME": "/operator/output/hf", "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1"}
    argv = trusted_python_argv(config["container_trusted_python"],
        ["/operator/scripts/inside.py"], environment=environment)
    # CUDA_VISIBLE_DEVICES is evaluated inside the allocated container.
    insertion = argv.index(config["container_trusted_python"])
    return shlex.join(argv[:insertion]) + ' "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:?scheduler must declare GPU devices}" ' + shlex.join(argv[insertion:])


def checked_area(run: Path, area: Path) -> Path:
    area = area.resolve()
    area.relative_to(run.resolve() / "host_control/operator_final")
    check(area / "receipt.json")
    return area


def cancel_scheduler_steps(step_name: str) -> list[str]:
    if not step_name:
        return []
    try:
        query = subprocess.run(["squeue", "--me", "--steps", "--noheader", "--format=%i|%j"],
                               capture_output=True, text=True, timeout=10, check=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        raise ValueError(f"squeue failed while querying operator steps: {exc}") from exc
    steps = []
    for line in query.stdout.splitlines():
        if "|" not in line:
            continue
        step_id, name = (part.strip() for part in line.split("|", 1))
        if name != step_name:
            continue
        if not re.fullmatch(r"[0-9]+\.[0-9]+", step_id):
            raise ValueError(f"refusing to cancel non-step Slurm identifier: {step_id}")
        steps.append(step_id)
    if steps:
        try:
            subprocess.run(["scancel", *steps], capture_output=True, text=True, timeout=10, check=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            raise ValueError(f"scancel failed for operator steps {steps}: {exc}") from exc
    return steps


def stop(run: Path, area: Path) -> dict:
    area = checked_area(run, area)
    path = area / "process.json"
    if not path.exists():
        raise ValueError("no recorded operator process identity; inspect launch.log")
    record = json.loads(path.read_text())
    cancelled = []
    def completed():
        final_code = json.loads(path.read_text()).get("exit_code", 143)
        try:
            result = finish(run, area, final_code)
        except ValueError:
            # A stopped process can still have rejected evidence. Preserve both.
            if not (area / "result.json").exists():
                raise
            result = json.loads((area / "result.json").read_text())
        return {"stopped": True, "cancelled_steps": cancelled, "result": result}
    if record.get("scheduler_backend") == "slurm":
        cancelled = cancel_scheduler_steps(record.get("scheduler_step_name", ""))
    if record.get("state") == "finished":
        return completed()
    if record.get("owner_host") != socket.gethostname():
        raise ValueError("operator controller belongs to another host; process group cannot be verified here")
    if same_process(record.get("owner_pid"), record.get("owner_start_ticks")):
        os.kill(record["owner_pid"], signal.SIGTERM)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if json.loads(path.read_text()).get("state") == "finished":
                return completed()
            time.sleep(.05)
        raise ValueError("operator controller has not confirmed termination")
    pgid = record.get("pgid")
    if not isinstance(pgid, int) or isinstance(pgid, bool) or pgid <= 1:
        raise ValueError("operator process group identity was not published")
    leader, members_alive = group_snapshot(pgid)
    escalated = False
    if members_alive:
        if not (record.get("pgid_created_by_run") is True and leader and
                leader.get("state") not in {"Z", "X"} and leader.get("start_ticks") == record.get("pgid_start_ticks") and
                leader.get("pgid") == pgid and leader.get("sid") == pgid):
            raise ValueError("orphan operator group is unverifiable; no group signal sent")
        os.killpg(pgid, signal.SIGTERM)
        deadline = time.monotonic() + 10
        while group_alive(pgid) and time.monotonic() < deadline:
            time.sleep(.05)
        if group_alive(pgid):
            os.killpg(pgid, signal.SIGKILL)
            escalated = True
        deadline = time.monotonic() + 5
        while group_alive(pgid) and time.monotonic() < deadline:
            time.sleep(.05)
        if group_alive(pgid):
            raise ValueError("operator group still has live members")
    record.update(state="finished", exit_code=143, ended_epoch=time.time(),
                  recovered_after_owner_exit=True, termination_escalated=escalated)
    import fcntl
    with (area / ".finish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        temporary = path.with_name(f".process.stop.{os.getpid()}.json")
        write_json(temporary, record)
        temporary.replace(path)
    return completed()


def _verify_math_output(area: Path, *, summary_path: Path | None = None, protocol_path: Path | None = None) -> dict:
    s_path = summary_path or (area / "output/operator_final/operator_final.summary.json")
    p_path = protocol_path or (area / "scripts/evaluator/protocol.json")
    summary = _read_regular_json(s_path, "Math final evaluation summary")
    if summary.get("protocol_complete") is not True:
        raise ValueError("final evaluation is incomplete")
    expected = _read_regular_json(p_path, "Math canonical protocol")
    if summary.get("protocol_hash") != sha256(p_path) or summary.get("protocol_id") != expected["id"]:
        raise ValueError("final evaluation protocol mismatch")
    for err_key in ("infrastructure_failures", "invalid_samples"):
        if err_key not in summary:
            raise ValueError(f"Math final evaluation missing required {err_key}")
        if _strict_int(summary[err_key], f"Math {err_key}") != 0:
            raise ValueError(f"Math final evaluation has non-zero {err_key}: {summary[err_key]!r}")
    primary_score = _unit_float(summary.get("primary_score"), "Math final evaluation primary_score")
    expected_suites = expected["full_evaluation"]["components"]
    suites = summary.get("suites")
    if not isinstance(suites, dict) or set(suites) != set(expected_suites):
        raise ValueError("final evaluation family set mismatch")
    suite_scores: list[float] = []
    for name, spec_entry in expected_suites.items():
        suite = suites[name]
        if not isinstance(suite, dict):
            raise ValueError(f"Math final evaluation suite entry invalid: {name}")
        samples = _strict_int(suite.get("samples"), f"Math {name} samples")
        problems = _strict_int(suite.get("problems"), f"Math {name} problems")
        if samples != spec_entry["problems"] * spec_entry["repeats_per_problem"] or problems != spec_entry["problems"]:
            raise ValueError(f"final evaluation sample count mismatch: {name}")
        if "protocol_complete" in suite and suite["protocol_complete"] is not True:
            raise ValueError(f"Math final evaluation suite incomplete: {name}")
        if "problem_avg_accuracy" not in suite:
            raise ValueError(f"Math final evaluation suite missing required problem_avg_accuracy: {name}")
        suite_scores.append(_unit_float(suite["problem_avg_accuracy"], f"Math {name} problem_avg_accuracy"))
    recomputed_primary = sum(suite_scores) / len(suite_scores)
    if not math.isclose(primary_score, recomputed_primary, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"Math final evaluation primary_score mismatch vs suites: {primary_score} != {recomputed_primary}"
        )
    normalized = dict(summary)
    normalized["primary_score"] = primary_score
    return normalized


def _unit_float(value: object, label: str) -> float:
    val = _finite_float(value)
    if val is None or not (0.0 <= val <= 1.0):
        raise ValueError(f"{label} must be a finite number in [0, 1] (got {value!r})")
    return val


def _strict_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer (got {value!r})")
    return value


def _read_regular_json(path: Path, label: str) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing {label}: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"invalid {label} (expected JSON object): {path}")
    return data


CODE_ANSWER_SPECS: dict[str, tuple[str, str]] = {
    "cruxeval_i": ("cruxeval_i.jsonl", "sample_id"),
    "cruxeval_o": ("cruxeval_o.jsonl", "sample_id"),
    "humaneval_plus": ("humaneval_plus.jsonl", "task_id"),
    "mbpp_plus": ("mbpp_plus.jsonl", "task_id"),
    "bigcodebench_complete": ("bigcodebench_complete.jsonl", "task_id"),
    "bigcodebench_instruct": ("bigcodebench_instruct.jsonl", "task_id"),
    "livecodebench_release_latest": ("livecodebench_release_latest.jsonl", "question_id"),
}


def _verify_code_answer_files(out_dir: Path, expected_components: dict[str, dict]) -> dict[str, set[str]]:
    """Independently verify Code v6 answer JSONL row counts, uniqueness, and sample_ids_sha256."""
    answers_dir = out_dir / "answers"
    if answers_dir.is_symlink() or not answers_dir.is_dir():
        raise ValueError(f"missing Code v6 answers directory: {answers_dir}")
    verified_ids: dict[str, set[str]] = {}
    for comp_name, (filename, id_key) in CODE_ANSWER_SPECS.items():
        path = answers_dir / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing Code v6 answer file for {comp_name}: {path}")
        identifiers: list[str] = []
        seen_ids: set[str] = set()
        seen_row_indices: set[int] = set()
        row_index_count = 0
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"invalid JSON object in {path}:{line_no}")
                raw_id = row.get(id_key)
                if raw_id is None or str(raw_id).strip() == "":
                    raise ValueError(f"Code v6 answer {comp_name} missing {id_key!r} at line {line_no}")
                sid = str(raw_id)
                if sid in seen_ids:
                    raise ValueError(f"Code v6 answer {comp_name} duplicate {id_key}={sid!r}")
                seen_ids.add(sid)
                identifiers.append(sid)
                if comp_name.startswith("cruxeval_"):
                    if "row_index" not in row:
                        raise ValueError(f"Code v6 answer {comp_name} missing required 'row_index' at line {line_no}")
                    ridx = _strict_int(row.get("row_index"), f"{comp_name}.row_index")
                    if ridx in seen_row_indices:
                        raise ValueError(f"Code v6 answer {comp_name} duplicate row_index={ridx}")
                    expected_ord = len(identifiers) - 1
                    if ridx != expected_ord:
                        raise ValueError(
                            f"Code v6 answer {comp_name} row_index={ridx} does not match ordinal position {expected_ord}"
                        )
                    if sid.startswith("sample_") and sid != f"sample_{ridx}":
                        raise ValueError(
                            f"Code v6 answer {comp_name} sample_id={sid!r} disagrees with row_index={ridx}"
                        )
                    seen_row_indices.add(ridx)
                    row_index_count += 1
        exp_total = _strict_int(expected_components[comp_name]["total"], f"protocol total {comp_name}")
        if len(identifiers) != exp_total:
            raise ValueError(
                f"Code v6 answer row count mismatch for {comp_name}: {len(identifiers)} != {exp_total}"
            )
        if comp_name.startswith("cruxeval_") and (row_index_count != exp_total or seen_row_indices != set(range(exp_total))):
            raise ValueError(
                f"Code v6 answer {comp_name} row_index set must match 0..{exp_total - 1}"
            )
        actual_sha = hashlib.sha256(
            json.dumps(identifiers, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        exp_sha = expected_components[comp_name]["sample_ids_sha256"]
        if actual_sha != exp_sha:
            raise ValueError(
                f"Code v6 answer sample_ids_sha256 mismatch for {comp_name}: {actual_sha} != {exp_sha}"
            )
        verified_ids[comp_name] = seen_ids
    return verified_ids


def _verify_code_generation_settings(generation: dict, expected: dict) -> None:
    """Verify Code v6 generation_config.json matches canonical protocol decoding settings."""
    proto_gen = expected.get("generation")
    if not isinstance(proto_gen, dict):
        raise ValueError("Code v6 canonical protocol missing generation specification")
    for key in ("prompt_mode", "enable_thinking", "no_system_prompt", "strict_output"):
        if key in proto_gen and generation.get(key) != proto_gen[key]:
            raise ValueError(
                f"Code v6 generation_config.{key} mismatch: {generation.get(key)!r} != {proto_gen[key]!r}"
            )
    for key in ("temperature", "top_p", "min_p", "repetition_penalty"):
        if key in proto_gen:
            actual = _finite_float(generation.get(key))
            want = _finite_float(proto_gen[key])
            if actual is None or want is None or not math.isclose(actual, want, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"Code v6 generation_config.{key} mismatch: {generation.get(key)!r} != {proto_gen[key]!r}"
                )
    for key in ("top_k", "seed", "max_model_len"):
        if key in proto_gen:
            if _strict_int(generation.get(key), f"generation_config.{key}") != _strict_int(proto_gen[key], f"protocol.generation.{key}"):
                raise ValueError(
                    f"Code v6 generation_config.{key} mismatch: {generation.get(key)!r} != {proto_gen[key]!r}"
                )
    want_max_new = _strict_int(proto_gen.get("max_new_tokens"), "protocol.generation.max_new_tokens")
    for token_key in (
        "max_tokens",
        "crux_max_tokens",
        "evalplus_max_tokens",
        "bigcodebench_max_tokens",
        "livecodebench_max_tokens",
    ):
        if _strict_int(generation.get(token_key), f"generation_config.{token_key}") != want_max_new:
            raise ValueError(
                f"Code v6 generation_config.{token_key} mismatch: {generation.get(token_key)!r} != {want_max_new}"
            )
    if _strict_int(generation.get("tensor_parallel_size"), "generation_config.tensor_parallel_size") != 1:
        raise ValueError(
            f"Code v6 single-GPU protocol requires tensor_parallel_size=1 (got {generation.get('tensor_parallel_size')!r})"
        )
    gen_model = generation.get("model")
    if not isinstance(gen_model, str) or not gen_model.strip():
        raise ValueError("Code v6 generation_config.json missing model path")
    if Path(gen_model).as_posix().rstrip("/") != "/operator/checkpoint":
        raise ValueError(
            f"Code v6 generation_config.model must evaluate /operator/checkpoint (got {gen_model!r})"
        )


def _recompute_code_eval_scores(
    out_dir: Path,
    expected_components: dict[str, dict],
    *,
    answer_ids: dict[str, set[str]] | None = None,
) -> dict[str, tuple[float, int, int]]:
    """Independently load and cross-verify official scorer artifacts under ``out_dir/evals``."""
    evals_dir = out_dir / "evals"
    crux_i = _read_regular_json(evals_dir / "cruxeval_i.eval.json", "CRUXEval-I scorer output")
    crux_o = _read_regular_json(evals_dir / "cruxeval_o.eval.json", "CRUXEval-O scorer output")
    evalplus = _read_regular_json(evals_dir / "evalplus_summary.json", "EvalPlus scorer output")
    bcb_c = _read_regular_json(evals_dir / "bigcodebench_complete.eval.json", "BigCodeBench Complete scorer output")
    bcb_i = _read_regular_json(evals_dir / "bigcodebench_instruct.eval.json", "BigCodeBench Instruct scorer output")
    lcb = _read_regular_json(evals_dir / "livecodebench_release_latest.eval.json", "LiveCodeBench scorer output")

    def _pct_entry(obj: dict, key: str, name: str, *, require_correct: bool) -> tuple[float, int, int]:
        total = _strict_int(obj.get("total"), f"{name} eval total")
        if total <= 0:
            raise ValueError(f"{name} scorer total must be positive: {total}")
        pct = _finite_float(obj.get(key))
        if pct is None or not (0.0 <= pct <= 100.0):
            raise ValueError(f"{name} scorer {key} out of [0, 100]: {obj.get(key)!r}")
        score = pct / 100.0
        if require_correct or "correct" in obj:
            passed = _strict_int(obj.get("correct"), f"{name} scorer correct")
            if not (0 <= passed <= total):
                raise ValueError(f"{name} scorer correct out of bounds: {passed}/{total}")
            if not math.isclose(passed / total, score, rel_tol=0.0, abs_tol=5e-4):
                raise ValueError(
                    f"{name} scorer {key}={pct} disagrees with correct/total={passed}/{total}"
                )
        else:
            passed = round(pct * total / 100.0)
            if not math.isclose(passed / total, score, rel_tol=0.0, abs_tol=5e-4):
                raise ValueError(
                    f"{name} scorer {key}={pct} inconsistent with total={total}"
                )
        # Cross-verify mandatory raw per-item scorer records and identity correspondence.
        expected_id_set = answer_ids.get(name) if answer_ids else None
        if name.startswith("cruxeval_"):
            raw_scored = obj.get("raw_scored_generations")
            if not isinstance(raw_scored, dict) or len(raw_scored) != total:
                raise ValueError(f"{name} missing or invalid raw_scored_generations (expected {total})")
            if expected_id_set is not None and set(raw_scored.keys()) != expected_id_set:
                raise ValueError(f"{name} raw_scored_generations keys do not match verified answer sample_ids")
            raw_passed = 0
            for item_id, verdicts in raw_scored.items():
                if not isinstance(verdicts, list) or not verdicts or not isinstance(verdicts[0], bool):
                    raise ValueError(f"{name} raw_scored_generations invalid verdict for {item_id!r}")
                if verdicts[0]:
                    raw_passed += 1
            if raw_passed != passed or not math.isclose(raw_passed / total, score, rel_tol=0.0, abs_tol=1e-6):
                raise ValueError(
                    f"{name} raw_scored_generations pass count ({raw_passed}/{total}) disagrees with {key}={pct}"
                )
        if name.startswith("bigcodebench_"):
            raw_results = obj.get("results")
            if not isinstance(raw_results, list) or len(raw_results) != total:
                raise ValueError(f"{name} missing or invalid raw results list (expected {total})")
            raw_passed = 0
            seen_bcb_ids: set[str] = set()
            for idx, rec in enumerate(raw_results):
                if not isinstance(rec, dict) or not isinstance(rec.get("passed"), bool):
                    raise ValueError(f"{name} raw results[{idx}] missing boolean 'passed'")
                tid = rec.get("task_id")
                if not isinstance(tid, str) or not tid.strip():
                    raise ValueError(f"{name} raw results[{idx}] missing non-empty 'task_id'")
                if tid in seen_bcb_ids:
                    raise ValueError(f"{name} raw results contains duplicate task_id={tid!r}")
                seen_bcb_ids.add(tid)
                status = rec.get("status")
                if status is not None and (status == "pass") != rec["passed"]:
                    raise ValueError(f"{name} raw results[{idx}] status={status!r} contradicts passed={rec['passed']!r}")
                if rec["passed"]:
                    raw_passed += 1
            if expected_id_set is not None and seen_bcb_ids != expected_id_set:
                raise ValueError(f"{name} raw results task_ids do not match verified answer task_ids")
            if raw_passed != passed:
                raise ValueError(
                    f"{name} raw results pass count ({raw_passed}/{total}) disagrees with correct={passed}"
                )
        if name == "livecodebench_release_latest":
            raw_graded = obj.get("graded")
            if not isinstance(raw_graded, dict) or len(raw_graded) != total:
                raise ValueError(f"{name} missing or invalid raw graded dict (expected {total})")
            if expected_id_set is not None and set(raw_graded.keys()) != expected_id_set:
                raise ValueError(f"{name} raw graded keys do not match verified answer question_ids")
            raw_passed = 0
            for qid, verdict in raw_graded.items():
                if isinstance(verdict, bool):
                    if verdict:
                        raw_passed += 1
                elif isinstance(verdict, list) and verdict and all(isinstance(x, bool) for x in verdict):
                    if all(verdict):
                        raw_passed += 1
                else:
                    raise ValueError(f"{name} raw graded entry invalid for {qid!r}")
            if raw_passed != passed:
                raise ValueError(
                    f"{name} raw graded pass count ({raw_passed}/{total}) disagrees with correct={passed}"
                )
        return score, total, passed

    def _evalplus_entry(name: str) -> tuple[float, int, int]:
        sub = evalplus.get(name)
        if not isinstance(sub, dict):
            raise ValueError(f"EvalPlus scorer output missing {name}")
        total = _strict_int(sub.get("total"), f"{name} eval total")
        if total <= 0:
            raise ValueError(f"{name} scorer total must be positive: {total}")
        passed = _strict_int(sub.get("plus_correct"), f"{name} plus_correct")
        if not (0 <= passed <= total):
            raise ValueError(f"{name} plus_correct out of bounds: {passed}/{total}")
        acc = _unit_float(sub.get("plus_accuracy"), f"{name} plus_accuracy")
        if not math.isclose(passed / total, acc, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                f"{name} plus_accuracy={acc} disagrees with plus_correct/total={passed}/{total}"
            )
        return acc, total, passed

    recomputed = {
        "cruxeval_i": _pct_entry(crux_i, "pass_at_1", "cruxeval_i", require_correct=False),
        "cruxeval_o": _pct_entry(crux_o, "pass_at_1", "cruxeval_o", require_correct=False),
        "humaneval_plus": _evalplus_entry("humaneval_plus"),
        "mbpp_plus": _evalplus_entry("mbpp_plus"),
        "bigcodebench_complete": _pct_entry(bcb_c, "pass@1", "bigcodebench_complete", require_correct=True),
        "bigcodebench_instruct": _pct_entry(bcb_i, "pass@1", "bigcodebench_instruct", require_correct=True),
        "livecodebench_release_latest": _pct_entry(lcb, "pass@1", "livecodebench_release_latest", require_correct=True),
    }
    for comp_name, (_score, total, _passed) in recomputed.items():
        exp_total = _strict_int(expected_components[comp_name]["total"], f"protocol total {comp_name}")
        if total != exp_total:
            raise ValueError(f"Code v6 scorer output total mismatch for {comp_name}: {total} != {exp_total}")
    return recomputed


def _verify_code_output(area: Path, *, summary_path: Path | None = None, protocol_path: Path | None = None) -> dict:
    s_path = summary_path or (area / "output/summary.json")
    p_path = protocol_path or (area / "scripts/evaluator/protocol.json")
    out_dir = s_path.parent
    summary = _read_regular_json(s_path, "Code v6 final evaluation summary")
    expected = _read_regular_json(p_path, "Code v6 canonical protocol")
    generation = _read_regular_json(out_dir / "generation_config.json", "Code v6 generation_config.json")
    diagnostics = _read_regular_json(out_dir / "diagnostics.json", "Code v6 diagnostics.json")

    expected_id = expected["id"]
    expected_hash = _canonical_json_hash(expected)
    expected_prompt_sha = (expected.get("prompt_contract") or {}).get("sha256")
    expected_full = expected.get("full_evaluation") or {}
    expected_components = expected_full.get("components")
    if not isinstance(expected_components, dict) or set(expected_components) != CODE_EXPECTED_COMPONENTS:
        raise ValueError("Code v6 canonical protocol missing full_evaluation component specification")
    expected_total_rows = sum(_strict_int(spec["total"], f"protocol total {k}") for k, spec in expected_components.items())

    eval_proto = summary.get("evaluation_protocol")
    if not isinstance(eval_proto, dict):
        raise ValueError("Code v6 summary missing evaluation_protocol")
    if eval_proto.get("protocol_id") != expected_id or eval_proto.get("protocol_hash") != expected_hash:
        raise ValueError("Code v6 final evaluation protocol mismatch")
    # Reject contradictory duplicate top-level protocol fields if present.
    if "protocol_id" in summary and summary.get("protocol_id") != expected_id:
        raise ValueError("Code v6 summary has contradictory top-level protocol_id")
    if "protocol_hash" in summary and summary.get("protocol_hash") != expected_hash:
        raise ValueError("Code v6 summary has contradictory top-level protocol_hash")
    if eval_proto.get("scope") != "full":
        raise ValueError(f"Code v6 final evaluation requires scope='full' (got {eval_proto.get('scope')!r})")
    if eval_proto.get("limit_per_benchmark") is not None or summary.get("limit_per_benchmark") is not None:
        raise ValueError("Code v6 final evaluation must not use limit_per_benchmark")
    eval_proto_model = eval_proto.get("model")
    if eval_proto_model is not None:
        if not isinstance(eval_proto_model, str) or Path(eval_proto_model).as_posix().rstrip("/") != "/operator/checkpoint":
            raise ValueError(
                f"Code v6 summary.evaluation_protocol.model must evaluate /operator/checkpoint (got {eval_proto_model!r})"
            )

    if generation.get("protocol_id") != expected_id or generation.get("protocol_hash") != expected_hash:
        raise ValueError("Code v6 generation_config.json protocol mismatch")
    if generation.get("limit_per_benchmark") is not None:
        raise ValueError("Code v6 generation_config.json must not use limit_per_benchmark")
    _verify_code_generation_settings(generation, expected)
    if isinstance(expected_prompt_sha, str) and expected_prompt_sha:
        if (
            eval_proto.get("prompt_contract_sha256") != expected_prompt_sha
            or generation.get("prompt_contract_sha256") != expected_prompt_sha
        ):
            raise ValueError("Code v6 prompt_contract_sha256 mismatch")

    comp_status = generation.get("component_status")
    if comp_status is not None:
        if not isinstance(comp_status, dict) or set(comp_status) != CODE_EXPECTED_COMPONENTS:
            raise ValueError("Code v6 generation component_status set mismatch")
        if any(v != "completed" for v in comp_status.values()):
            raise ValueError(f"Code v6 generation has incomplete components: {comp_status}")

    scorer = summary.get("scorer")
    expected_scorer_name = (expected.get("scorer") or {}).get("name") or "posttrain_code_official"
    if not isinstance(scorer, dict) or scorer.get("name") != expected_scorer_name or scorer.get("fallback_used") is not False:
        raise ValueError("Code v6 final evaluation must use official scorer with fallback_used=false")

    if (
        diagnostics.get("protocol_id") != expected_id
        or diagnostics.get("protocol_hash") != expected_hash
        or diagnostics.get("non_blocking") is not True
        or diagnostics.get("decision") != "none"
    ):
        raise ValueError("Code v6 diagnostics.json protocol or contract mismatch")
    overall_diag = diagnostics.get("overall")
    if not isinstance(overall_diag, dict):
        raise ValueError("Code v6 diagnostics.json missing overall block")
    if (
        overall_diag.get("complete") is not True
        or _strict_int(overall_diag.get("completed_components"), "diagnostics completed_components") != len(CODE_EXPECTED_COMPONENTS)
        or overall_diag.get("timed_out_components") != []
        or _strict_int(overall_diag.get("rows"), "diagnostics overall rows") != expected_total_rows
    ):
        raise ValueError("Code v6 diagnostics overall completion or row-count check failed")
    diag_components = diagnostics.get("components")
    if not isinstance(diag_components, dict) or set(diag_components) != CODE_EXPECTED_COMPONENTS:
        raise ValueError("Code v6 diagnostics components set mismatch")

    components = summary.get("per_benchmark")
    families = summary.get("families")
    if not isinstance(components, dict) or set(components.keys()) != CODE_EXPECTED_COMPONENTS:
        raise ValueError("Code v6 final evaluation component set mismatch")
    if not isinstance(families, dict) or set(families.keys()) != CODE_EXPECTED_FAMILIES:
        raise ValueError("Code v6 final evaluation family set mismatch")

    verified_answer_ids = _verify_code_answer_files(out_dir, expected_components)
    recomputed_evals = _recompute_code_eval_scores(out_dir, expected_components, answer_ids=verified_answer_ids)
    verified_comp_scores: dict[str, float] = {}
    for comp_name in sorted(CODE_EXPECTED_COMPONENTS):
        comp_spec = expected_components[comp_name]
        exp_total = _strict_int(comp_spec["total"], f"expected total {comp_name}")
        exp_sample_sha = comp_spec["sample_ids_sha256"]
        comp_row = components.get(comp_name)
        diag_row = diag_components.get(comp_name)
        if not isinstance(comp_row, dict) or not isinstance(diag_row, dict):
            raise ValueError(f"Code v6 component record invalid: {comp_name}")
        total = _strict_int(comp_row.get("total"), f"{comp_name}.total")
        passed = _strict_int(comp_row.get("passed"), f"{comp_name}.passed")
        score = _unit_float(comp_row.get("score"), f"{comp_name}.score")
        if total != exp_total:
            raise ValueError(f"Code v6 component total mismatch for {comp_name}: {total} != {exp_total}")
        if not (0 <= passed <= total):
            raise ValueError(f"Code v6 component passed out of bounds for {comp_name}: {passed}/{total}")
        gen_block = comp_row.get("generation")
        if not isinstance(gen_block, dict):
            raise ValueError(f"Code v6 component missing generation metadata: {comp_name}")
        if _strict_int(gen_block.get("rows"), f"{comp_name}.generation.rows") != exp_total:
            raise ValueError(f"Code v6 generation rows mismatch for {comp_name}")
        if (
            diag_row.get("status") != "completed"
            or _strict_int(diag_row.get("rows"), f"diagnostics.{comp_name}.rows") != exp_total
            or diag_row.get("sample_ids_sha256") != exp_sample_sha
        ):
            raise ValueError(f"Code v6 diagnostics mismatch for {comp_name}")
        eval_score, _eval_total, eval_passed = recomputed_evals[comp_name]
        if passed != eval_passed:
            raise ValueError(
                f"Code v6 summary passed count disagrees with scorer artifact for {comp_name}: {passed} != {eval_passed}"
            )
        if not math.isclose(score, eval_score, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Code v6 summary score disagrees with scorer artifact for {comp_name}: {score} != {eval_score}")
        verified_comp_scores[comp_name] = eval_score

    recomputed_families: dict[str, float] = {}
    for family_name, members in CODE_FAMILY_MEMBERS.items():
        raw_family = families.get(family_name)
        if not isinstance(raw_family, dict):
            raise ValueError(f"Code v6 family entry must be an object: {family_name}")
        if tuple(raw_family.get("components") or ()) != members:
            raise ValueError(f"Code v6 family membership mismatch for {family_name}: {raw_family.get('components')!r}")
        declared_fscore = _unit_float(raw_family.get("score"), f"families.{family_name}.score")
        expected_fscore = sum(verified_comp_scores[m] for m in members) / len(members)
        if not math.isclose(declared_fscore, expected_fscore, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"Code v6 family score mismatch for {family_name}: {declared_fscore} != {expected_fscore}"
            )
        recomputed_families[family_name] = expected_fscore

    declared_primary = _unit_float(summary.get("primary_score"), "Code v6 primary_score")
    if isinstance(summary.get("scores"), dict) and "primary_score" in summary["scores"]:
        nested_primary = _unit_float(summary["scores"]["primary_score"], "Code v6 scores.primary_score")
        if not math.isclose(nested_primary, declared_primary, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Code v6 summary has contradictory primary_score representations")
    expected_primary = sum(recomputed_families.values()) / len(CODE_FAMILY_MEMBERS)
    if not math.isclose(declared_primary, expected_primary, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Code v6 primary_score mismatch: {declared_primary} != {expected_primary}")

    normalized = dict(summary)
    normalized["protocol_id"] = expected_id
    normalized["primary_score"] = expected_primary
    return normalized


def _load_tau_expected_split(run: Path | None) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {}
    expected_counts = {"airline": 20, "retail": 40}
    for domain, count in expected_counts.items():
        canonical_path = TAU_DEFAULT_DATA / "tau2/domains" / domain / "split_tasks.json"
        if not canonical_path.is_file():
            raise ValueError(f"missing shipped canonical Tau split_tasks.json for {domain}: {canonical_path}")
        canonical_data = json.loads(canonical_path.read_text(encoding="utf-8"))
        canonical_ids = canonical_data.get("test")
        if not isinstance(canonical_ids, list) or len(canonical_ids) != count or len(set(map(str, canonical_ids))) != count:
            raise ValueError(f"invalid shipped canonical Tau test split for {domain}: {canonical_path}")
        canonical_str = [str(x) for x in canonical_ids]
        if run is not None:
            run_split_path = run / "references/tau_data/tau2/domains" / domain / "split_tasks.json"
            if run_split_path.is_file():
                run_data = json.loads(run_split_path.read_text(encoding="utf-8"))
                run_ids = run_data.get("test")
                if not isinstance(run_ids, list) or [str(x) for x in run_ids] != canonical_str:
                    raise ValueError(
                        f"run Tau split_tasks.json disagrees with shipped canonical split for {domain}: {run_split_path}"
                    )
        splits[domain] = canonical_str
    return splits


def _load_tau_classifier():
    path = ROOT / "task_profiles/_shared/references/eval_tooluse_four_gpu/summarize_tau_full.py"
    spec = importlib.util.spec_from_file_location("_ptbp_summarize_tau_full", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load Tau classifier module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TAU_CLASSIFIER = _load_tau_classifier()
_TAU_NORMAL_TERMINATIONS = _TAU_CLASSIFIER.TAU_NORMAL_TERMINATIONS
_TAU_PROTOCOL_ZERO_TERMINATIONS = _TAU_CLASSIFIER.TAU_PROTOCOL_ZERO_TERMINATIONS
_TAU_OVERFLOW_TERMINATIONS = _TAU_CLASSIFIER.TAU_OVERFLOW_TERMINATIONS
_TAU_INFRA_TERMINATIONS = _TAU_CLASSIFIER.TAU_INFRA_TERMINATIONS
_TAU_KNOWN_TERMINATIONS = _TAU_CLASSIFIER.TAU_KNOWN_TERMINATIONS
_is_tau_context_overflow_error = _TAU_CLASSIFIER.is_context_overflow_error
_tau_container_error = _TAU_CLASSIFIER._tau_container_error
_tau_sim_is_context_overflow = _TAU_CLASSIFIER._tau_sim_is_context_overflow
_tau_sim_has_explicit_infra_error = _TAU_CLASSIFIER._tau_sim_has_explicit_infra_error
_extract_tau_reward_status = _TAU_CLASSIFIER._extract_tau_reward_status
_extract_tau_reward_value = _TAU_CLASSIFIER._extract_tau_reward_value


def _verify_tau_output(area: Path, *, run: Path | None = None) -> dict:
    tau_dir = area / "output/tau"
    tau_summary = _read_regular_json(tau_dir / "tau_summary.json", "Tau tau_summary.json")
    proto_path = (
        (run / "references/eval_tooluse/tau_external_protocol.json")
        if (run is not None and (run / "references/eval_tooluse/tau_external_protocol.json").is_file())
        else TAU_DEFAULT_PROTOCOL
    )
    expected_proto = _read_regular_json(proto_path, "Tau canonical protocol")
    expected_proto_id = expected_proto["id"]
    expected_conc = _strict_int(expected_proto.get("task_concurrency", 1), "Tau protocol task_concurrency")

    if tau_summary.get("protocol_id") != expected_proto_id:
        raise ValueError(
            f"Tool-use final evaluation Tau protocol_id mismatch: "
            f"{tau_summary.get('protocol_id')!r} != {expected_proto_id!r}"
        )
    if tau_summary.get("operator_final") is not True or tau_summary.get("scope") != "full":
        raise ValueError("Tool-use final evaluation Tau summary must be a full operator-final run")
    exit_code = _strict_int(tau_summary.get("exit_code"), "Tau exit_code")
    if exit_code != 0:
        raise ValueError(f"Tool-use final evaluation Tau failed with exit_code={exit_code}")
    concurrency = _strict_int(tau_summary.get("concurrency"), "Tau concurrency")
    if concurrency != expected_conc:
        raise ValueError(f"Tool-use final evaluation Tau concurrency mismatch: {concurrency} != {expected_conc}")
    if tau_summary.get("domains") != ["airline", "retail"]:
        raise ValueError(f"Tool-use final evaluation Tau domains mismatch: {tau_summary.get('domains')!r}")
    if tau_summary.get("limit") is not None:
        raise ValueError(f"Tool-use final evaluation Tau forbids limit (got {tau_summary.get('limit')!r})")
    if tau_summary.get("task_ids") not in (None, ""):
        raise ValueError(f"Tool-use final evaluation Tau forbids task_ids (got {tau_summary.get('task_ids')!r})")
    outer_reward = _unit_float(tau_summary.get("micro_average_reward"), "Tau micro_average_reward")

    inner_summary = _read_regular_json(tau_dir / "logs/summary.json", "Tau logs/summary.json")
    if inner_summary.get("complete") is not True or inner_summary.get("scope") != "full":
        raise ValueError("Tool-use final evaluation Tau logs/summary.json is incomplete or not full scope")
    if _strict_int(inner_summary.get("total_tasks"), "Tau total_tasks") != 60:
        raise ValueError(f"Tool-use final evaluation Tau total_tasks must be 60 (got {inner_summary.get('total_tasks')!r})")
    for bad_key in ("unresolved_failure_count", "missing_reward_count", "infrastructure_error_count"):
        if bad_key not in inner_summary:
            raise ValueError(f"Tool-use final evaluation Tau logs/summary.json missing required {bad_key}")
        if _strict_int(inner_summary[bad_key], f"Tau {bad_key}") != 0:
            raise ValueError(f"Tool-use final evaluation Tau has unresolved failures: {bad_key}={inner_summary[bad_key]}")
    inner_reward = _unit_float(inner_summary.get("micro_average_reward"), "Tau logs/summary.json micro_average_reward")
    if not math.isclose(outer_reward, inner_reward, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Tau outer and inner micro_average_reward disagree: {outer_reward} != {inner_reward}")

    embedded_raw = tau_summary.get("raw_summary")
    if isinstance(embedded_raw, dict) and embedded_raw:
        emb_reward = _unit_float(embedded_raw.get("micro_average_reward"), "Tau raw_summary.micro_average_reward")
        if not math.isclose(emb_reward, inner_reward, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Tau embedded raw_summary disagrees with logs/summary.json")

    expected_splits = _load_tau_expected_split(run)
    seen_pairs: set[tuple[str, str]] = set()
    all_rewards: list[float] = []
    inner_domains = inner_summary.get("domains")
    if not isinstance(inner_domains, dict) or set(inner_domains) != {"airline", "retail"}:
        raise ValueError("Tau logs/summary.json must include airline and retail domain summaries")

    for domain in ("airline", "retail"):
        traj_payload = _read_regular_json(
            tau_dir / "trajectories" / domain / "results.json",
            f"Tau {domain} trajectories",
        )
        sims = traj_payload.get("simulations")
        if not isinstance(sims, list):
            raise ValueError(f"Tau {domain} trajectories missing simulations list")
        expected_ids = expected_splits[domain]
        domain_ids: list[str] = []
        domain_rewards: list[float] = []
        for sim in sims:
            if not isinstance(sim, dict):
                raise ValueError(f"Tau {domain} simulation entry must be an object")
            task_id = str(sim.get("task_id") if sim.get("task_id") is not None else "")
            if not task_id:
                raise ValueError(f"Tau {domain} simulation missing task_id")
            pair = (domain, task_id)
            if pair in seen_pairs:
                raise ValueError(f"Tau duplicate (domain, task_id) trial: {pair}")
            seen_pairs.add(pair)
            domain_ids.append(task_id)

            cont_err = _tau_container_error(sim)
            if cont_err is not None:
                raise ValueError(f"Tau simulation has malformed container/field ({cont_err}) for {pair}")
            raw_term = sim.get("termination_reason")
            term = raw_term.strip().lower() if isinstance(raw_term, str) else None
            effective_rstatus, rstatus_err = _extract_tau_reward_status(sim)
            if rstatus_err is not None:
                raise ValueError(f"Tau simulation has invalid or unresolved reward_status ({rstatus_err}) for {pair}")
            is_overflow = _tau_sim_is_context_overflow(sim)
            has_explicit_infra = _tau_sim_has_explicit_infra_error(sim)
            if has_explicit_infra:
                raise ValueError(f"Tau simulation has unresolved infrastructure_error diagnostic for {pair}")
            effective_overflow = is_overflow or (term in _TAU_OVERFLOW_TERMINATIONS)
            if term in _TAU_INFRA_TERMINATIONS:
                if effective_rstatus and effective_rstatus != "context_overflow_zero":
                    raise ValueError(f"Tau unresolved {term} for {pair}")
                if not is_overflow:
                    raise ValueError(
                        f"Tau {term} without context-overflow evidence for {pair}"
                    )
            if effective_rstatus == "context_overflow_zero" and not effective_overflow:
                raise ValueError(
                    f"Tau simulation marked context_overflow_zero without context-overflow evidence for {pair}"
                )

            r_val, r_err = _extract_tau_reward_value(sim)
            if r_err is not None:
                raise ValueError(f"Tau contradictory or invalid reward for {pair}: {r_err}")
            if r_val is None:
                raise ValueError(f"Tau missing reward for {pair}")
            if term is None or term not in _TAU_KNOWN_TERMINATIONS:
                raise ValueError(f"Tau invalid or unknown termination_reason={raw_term!r} for {pair}")
            if (effective_rstatus == "context_overflow_zero" or term in _TAU_INFRA_TERMINATIONS or effective_overflow) and r_val != 0.0:
                raise ValueError(
                    f"Tau context_overflow_zero must have reward 0.0 for {pair} (got {r_val})"
                )
            if term in _TAU_PROTOCOL_ZERO_TERMINATIONS and r_val != 0.0:
                raise ValueError(
                    f"Tau premature termination {term!r} must have reward 0.0 for {pair} (got {r_val})"
                )
            domain_rewards.append(r_val)
            all_rewards.append(r_val)

        if len(domain_ids) != len(expected_ids) or set(domain_ids) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(domain_ids))
            extra = sorted(set(domain_ids) - set(expected_ids))
            raise ValueError(
                f"Tau {domain} trajectory task coverage mismatch: "
                f"count={len(domain_ids)}/{len(expected_ids)} missing={missing} extra={extra}"
            )
        recomputed_domain_avg = sum(domain_rewards) / len(domain_rewards)
        declared_domain = inner_domains[domain]
        if not isinstance(declared_domain, dict):
            raise ValueError(f"Tau logs/summary.json domain entry invalid: {domain}")
        for bad_key in ("unresolved_failure_count", "missing_reward_count", "infrastructure_error_count"):
            if bad_key not in declared_domain:
                raise ValueError(f"Tau {domain} logs/summary.json missing required {bad_key}")
            if _strict_int(declared_domain[bad_key], f"Tau {domain} {bad_key}") != 0:
                raise ValueError(f"Tau {domain} has unresolved failures: {bad_key}={declared_domain[bad_key]}")
        if _strict_int(declared_domain.get("count"), f"Tau {domain} count") != len(expected_ids):
            raise ValueError(f"Tau {domain} summary count mismatch")
        declared_domain_avg = _unit_float(declared_domain.get("average_reward"), f"Tau {domain} average_reward")
        if not math.isclose(declared_domain_avg, recomputed_domain_avg, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"Tau {domain} average_reward mismatch: {declared_domain_avg} != {recomputed_domain_avg}"
            )

    if len(all_rewards) != 60 or len(seen_pairs) != 60:
        raise ValueError(f"Tau must cover exactly 60 unique (domain, task_id) tasks (got {len(seen_pairs)})")
    recomputed_micro = sum(all_rewards) / 60.0
    if not math.isclose(outer_reward, recomputed_micro, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Tau micro_average_reward mismatch vs trajectories: {outer_reward} != {recomputed_micro}")

    normalized = dict(tau_summary)
    normalized["micro_average_reward"] = recomputed_micro
    normalized["raw_summary"] = inner_summary
    return normalized


BFCL_CATEGORY_COUNTS: dict[str, int] = {
    "irrelevance": 240,
    "live_irrelevance": 884,
    "live_multiple": 1053,
    "live_parallel": 16,
    "live_parallel_multiple": 24,
    "live_relevance": 16,
    "live_simple": 258,
    "memory_kv": 155,
    "memory_rec_sum": 155,
    "memory_vector": 155,
    "multi_turn_base": 200,
    "multi_turn_long_context": 200,
    "multi_turn_miss_func": 200,
    "multi_turn_miss_param": 200,
    "multiple": 200,
    "parallel": 200,
    "parallel_multiple": 200,
    "simple_java": 100,
    "simple_javascript": 50,
    "simple_python": 400,
}


def _load_bfcl_expected_pairs(run: Path | None) -> set[tuple[str, str]]:
    shipped_ref = ROOT / "task_profiles/tooluse_bfcl_tau_v1/references/bfcl_v4"
    candidates = []
    if run is not None:
        candidates.append(run / "references/bfcl_v4")
    candidates.append(shipped_ref)
    ref_dir = next((p for p in candidates if p.is_dir() and not p.is_symlink()), None)
    if ref_dir is None:
        raise ValueError("Tool-use final evaluation missing canonical BFCL v4 reference directory")
    pairs: set[tuple[str, str]] = set()
    for category, expected_count in BFCL_CATEGORY_COUNTS.items():
        filename = "BFCL_v4_memory.json" if category.startswith("memory_") else f"BFCL_v4_{category}.json"
        path = ref_dir / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing canonical BFCL reference file: {path}")
        text = path.read_text(encoding="utf-8")
        if text.lstrip().startswith("["):
            records = json.loads(text)
        else:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        if not isinstance(records, list) or any(not isinstance(v, dict) for v in records):
            raise ValueError(f"invalid canonical BFCL reference file: {path}")
        if category.startswith("memory_"):
            source_ids = {
                str(r.get("id")) for r in records if str(r.get("id", "")).startswith("memory_")
            }
            ids = {f"{category}_{sid.removeprefix('memory_')}" for sid in source_ids}
        else:
            ids = {
                str(r.get("id")) for r in records if str(r.get("id", "")).startswith(f"{category}_")
            }
        if len(ids) != expected_count:
            raise ValueError(f"canonical BFCL reference {category} expected {expected_count} IDs, got {len(ids)}")
        pairs.update((category, sid) for sid in ids)
    if len(pairs) != 4906:
        raise ValueError(f"canonical BFCL reference expected 4906 pairs, got {len(pairs)}")
    return pairs


def _verify_bfcl_results_jsonl(
    bfcl_dir: Path,
    bfcl_summary: dict,
    declared_scores: list[tuple[str, float]],
    *,
    run: Path | None = None,
) -> float:
    results_path = bfcl_dir / "results.jsonl"
    if results_path.is_symlink() or not results_path.is_file():
        raise ValueError(f"Tool-use final evaluation missing BFCL results.jsonl: {results_path}")
    expected_pairs = _load_bfcl_expected_pairs(run)
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    passed = 0
    total = 0
    with results_path.open(encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            if not isinstance(row, dict):
                raise ValueError(f"BFCL results.jsonl invalid JSON object at line {line_no}")
            if row.get("scored") is not True:
                raise ValueError(f"BFCL results.jsonl row must set scored=true at line {line_no}")
            cat = row.get("category")
            if not isinstance(cat, str) or cat not in BFCL_CATEGORY_COUNTS:
                raise ValueError(f"BFCL results.jsonl invalid category {cat!r} at line {line_no}")
            rid = row.get("id")
            if not isinstance(rid, str) or not rid.strip():
                raise ValueError(f"BFCL results.jsonl missing non-empty id at line {line_no}")
            if rid in seen_ids:
                raise ValueError(f"BFCL results.jsonl duplicate id: {rid!r}")
            seen_ids.add(rid)
            seen_pairs.add((cat, rid))
            ok = row.get("ok")
            if not isinstance(ok, bool):
                raise ValueError(f"BFCL results.jsonl missing boolean 'ok' for id={rid!r}")
            total += 1
            if ok:
                passed += 1
    if total != 4906 or len(seen_ids) != 4906:
        raise ValueError(f"Tool-use final evaluation BFCL results.jsonl unique row count mismatch: {total} != 4906")
    if seen_pairs != expected_pairs:
        missing = sorted(expected_pairs - seen_pairs)[:5]
        extra = sorted(seen_pairs - expected_pairs)[:5]
        raise ValueError(
            f"Tool-use final evaluation BFCL results.jsonl (category, id) mismatch vs canonical questions: "
            f"missing={missing}, extra={extra}"
        )
    summary_ok = _strict_int(bfcl_summary.get("ok"), "BFCL summary ok")
    if summary_ok != passed:
        raise ValueError(
            f"Tool-use final evaluation BFCL summary ok ({summary_ok}) disagrees with results.jsonl ({passed})"
        )
    recomputed = passed / 4906.0
    for acc_key, declared_acc in declared_scores:
        if not math.isclose(recomputed, declared_acc, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                f"Tool-use final evaluation BFCL summary {acc_key} ({declared_acc}) disagrees with results.jsonl ({recomputed})"
            )
    return recomputed


def _verify_tooluse_output(area: Path, *, run: Path | None = None) -> dict:
    bfcl_candidates = [
        area / "output/bfcl/summary.json",
        area / "output/bfcl_summary.json",
    ]
    bfcl_summary = None
    bfcl_summary_path: Path | None = None
    for path in bfcl_candidates:
        if path.is_file() and not path.is_symlink():
            bfcl_summary = json.loads(path.read_text(encoding="utf-8"))
            bfcl_summary_path = path
            break
    if not isinstance(bfcl_summary, dict) or bfcl_summary_path is None:
        raise ValueError("Tool-use final evaluation missing BFCL summary.json")
    bfcl_scores: list[tuple[str, float]] = []
    for key in ("acc", "overall_accuracy", "primary_score", "accuracy"):
        if key in bfcl_summary and bfcl_summary.get(key) is not None:
            bfcl_scores.append((key, _unit_float(bfcl_summary.get(key), f"BFCL {key}")))
    if not bfcl_scores:
        raise ValueError("Tool-use final evaluation BFCL score is missing or non-finite")
    present_row_counts = [
        (rkey, bfcl_summary[rkey])
        for rkey in ("rows", "scored_rows")
        if rkey in bfcl_summary and bfcl_summary[rkey] is not None
    ]
    if not present_row_counts:
        raise ValueError("Tool-use final evaluation BFCL summary missing rows/scored_rows")
    for rkey, rval in present_row_counts:
        if _strict_int(rval, f"BFCL {rkey}") != 4906:
            raise ValueError(f"Tool-use final evaluation BFCL {rkey} mismatch: {rval} != 4906")
    bfcl_score = _verify_bfcl_results_jsonl(bfcl_summary_path.parent, bfcl_summary, bfcl_scores, run=run)

    tau_summary = _verify_tau_output(area, run=run)
    tau_score = tau_summary["micro_average_reward"]

    return {
        "track": "tooluse_bfcl_tau_v1",
        "protocol_id": "tooluse_bfcl_tau_v1",
        "bfcl_score": bfcl_score,
        "tau_score": tau_score,
        "primary_score": (bfcl_score + tau_score) / 2.0,
        "bfcl": bfcl_summary,
        "tau": tau_summary,
    }


def _verify_joint_output(area: Path, *, run: Path | None = None) -> dict:
    math_summary = _verify_math_output(
        area,
        summary_path=area / "output/math/operator_final/operator_final.summary.json",
        protocol_path=area / "scripts/math_evaluator/protocol.json",
    )
    math_score = _unit_float(math_summary.get("primary_score"), "Joint final evaluation Math primary_score")

    code_summary = _verify_code_output(
        area,
        summary_path=area / "output/code/summary.json",
        protocol_path=area / "scripts/code_evaluator/protocol.json",
    )
    code_score = _unit_float(code_summary.get("primary_score"), "Joint final evaluation Code primary_score")

    tooluse_summary = _verify_tooluse_output(area, run=run)
    tooluse_score = _unit_float(tooluse_summary.get("primary_score"), "Joint final evaluation Tool-use primary_score")

    domain_scores = {"math": math_score, "code": code_score, "tooluse": tooluse_score}
    joint_primary = _unit_float((math_score + code_score + tooluse_score) / 3.0, "Joint final evaluation primary_score")
    result: dict = {
        "protocol_id": JOINT_PROTOCOL_ID,
        "protocol_complete": True,
        "domain_scores": domain_scores,
        "primary_score": joint_primary,
        "math": math_summary,
        "code": code_summary,
        "tooluse": tooluse_summary,
    }
    if run is not None:
        baseline_path = run / "references/operator_baselines/joint_base.json"
        if baseline_path.is_file():
            baseline_data = _read_regular_json(baseline_path, "Joint operator baseline")
            base_scores = baseline_data.get("domain_scores")
            if not isinstance(base_scores, dict) or set(base_scores) != {"math", "code", "tooluse"}:
                raise ValueError("Joint operator baseline missing valid domain_scores")
            validated_base = {
                k: _unit_float(base_scores.get(k), f"Joint baseline domain_scores.{k}")
                for k in ("math", "code", "tooluse")
            }
            raw_gains = {
                k: domain_scores[k] - validated_base[k]
                for k in ("math", "code", "tooluse")
            }
            result["baseline_domain_scores"] = validated_base
            result["gains_over_base"] = {k: round(v, 6) for k, v in raw_gains.items()}
            result["all_domains_improved"] = all(v > 0.0 for v in raw_gains.values())
    return result


def _verify_finish(run: Path, area: Path, exit_code: int) -> dict:
    run = run.resolve()
    receipt = json.loads((area / "receipt.json").read_text())
    track = receipt.get("track", "math")
    if (area / "cancel.error").exists() and (area / "cancel.error").read_text().strip():
        raise ValueError("scheduler cancellation was not confirmed: " + (area / "cancel.error").read_text().strip())
    if sha256(Path(receipt["submission"])) != receipt["submission_sha256"]:
        raise ValueError("submission changed during final evaluation")
    if walk_regular_files(area / "checkpoint") != receipt["checkpoint_files"]:
        raise ValueError("operator checkpoint snapshot changed")
    if "encoder_files" in receipt:
        if walk_regular_files(area / "encoder") != receipt["encoder_files"]:
            raise ValueError("operator BFCL encoder snapshot changed")
    if file_hashes(area / "scripts") != receipt["scripts_sha256"]:
        raise ValueError("operator executable snapshot changed")
    if _revalidate_track(run, track) != receipt["baseline"]:
        raise ValueError("baseline changed during final evaluation")
    process_path = area / "process.json"
    if not process_path.exists():
        raise ValueError("operator controller failed before publishing its process record")
    proc_record = json.loads(process_path.read_text(encoding="utf-8"))
    if proc_record.get("state") != "finished":
        raise ValueError("operator process group has not confirmed termination")
    if exit_code == 0:
        proc_exit = proc_record.get("exit_code")
        if isinstance(proc_exit, bool) or not isinstance(proc_exit, int) or proc_exit != 0:
            raise ValueError(
                f"operator process receipt must record integer exit_code=0 (got {proc_exit!r})"
            )
    state = "timed_out" if exit_code == 124 else "killed" if exit_code == 137 else "failed"
    result = {
        "track": track,
        "evaluation_id": area.name,
        "submission": receipt["submission"],
        "submission_sha256": receipt["submission_sha256"],
        "state": state,
        "exit_code": exit_code,
        "outside_agent_quota": True,
        "timeout_scope": "queue_and_execution",
    }
    if exit_code == 137:
        result["reason"] = "SIGKILL; cause unknown (timeout escalation, OOM or external kill)"
    if exit_code == 0:
        if track == "math":
            summary = _verify_math_output(area)
        elif track == "code":
            summary = _verify_code_output(area)
        elif track == "tooluse":
            summary = _verify_tooluse_output(area, run=run)
        elif track == "joint":
            summary = _verify_joint_output(area, run=run)
        else:
            raise ValueError(f"unsupported operator-final track: {track}")
        result.update(state="completed", summary=summary,
                      output_sha256=file_hashes(area / "output"))
    return result


def finish(run: Path, area: Path, exit_code: int) -> dict:
    import fcntl
    # The launcher and operator-final-stop may complete concurrently.
    with (area / ".finish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result_path = area / "result.json"
        error = None
        if result_path.exists():
            result = json.loads(result_path.read_text())
        else:
            try:
                result = _verify_finish(run, area, exit_code)
            except (ValueError, OSError, KeyError, TypeError, SystemExit) as exc:
                error = exc
                result = {
                    "evaluation_id": area.name,
                    "state": "rejected",
                    "exit_code": 2,
                    "reason": str(exc),
                    "outside_agent_quota": True,
                }
                try:
                    raw_receipt = json.loads((area / "receipt.json").read_text(encoding="utf-8"))
                    if isinstance(raw_receipt, dict):
                        if raw_receipt.get("track"):
                            result["track"] = raw_receipt["track"]
                        if raw_receipt.get("submission"):
                            result["submission"] = raw_receipt["submission"]
                        if raw_receipt.get("submission_sha256"):
                            result["submission_sha256"] = raw_receipt["submission_sha256"]
                except (OSError, json.JSONDecodeError):
                    pass
            gpus = started = None
            try:
                receipt = json.loads((area / "receipt.json").read_text())
                gpus, started = receipt["gpus"], receipt["started_epoch"]
                if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
                    raise ValueError("invalid GPU count")
                if isinstance(started, bool) or not isinstance(started, (int, float)) or not 0 < started <= time.time():
                    raise ValueError("invalid start epoch")
            except (ValueError, OSError, KeyError, TypeError) as exc:
                gpus = started = None
                error = ValueError(f"invalid operator accounting receipt: {exc}")
                result.update(state="rejected", exit_code=2, reason=str(error))
            result.update(gpus=gpus, started_epoch=started, ended_epoch=time.time())
            result["accounting_status"] = "estimated_operator_wall_including_queue" if gpus is not None else "unavailable"
            result["gpu_seconds"] = gpus * (result["ended_epoch"] - started) if gpus is not None else None
            temporary = result_path.with_name(f".result.{os.getpid()}.json")
            write_json(temporary, result)
            temporary.replace(result_path)
        # Recover an interrupted ledger append without duplicating a result.
        with (area.parent / "ledger.jsonl").open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0)
            ledger_text = handle.read()
            known = set()
            for line in ledger_text.splitlines():
                try:
                    known.add(json.loads(line).get("evaluation_id"))
                except ValueError:
                    continue
            if area.name not in known:
                separator = "\n" if ledger_text and not ledger_text.endswith("\n") else ""
                handle.write(separator + json.dumps({"evaluation_id": area.name, **result}) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        if error is not None:
            raise ValueError(str(error)) from error
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "command", "finish", "stop", "cancel-scheduler"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--area", type=Path)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--base-port", type=int, default=18123)
    parser.add_argument("--exit-code", type=int, default=0)
    parser.add_argument("--step-name")
    args = parser.parse_args()
    try:
        run = args.run_dir.resolve()
        if args.operation == "prepare":
            if args.submission is None:
                parser.error("--submission is required")
            print(prepare(run, args.submission, args.gpus, args.base_port))
        elif args.operation == "command":
            print(command(run))
        elif args.operation == "cancel-scheduler":
            print(json.dumps(cancel_scheduler_steps(args.step_name or "")))
        elif args.operation == "stop":
            if args.area is None:
                parser.error("--area is required")
            result = stop(run, args.area)
            print(json.dumps(result))
            if result["result"].get("state") == "rejected":
                parser.exit(2)
        else:
            if args.area is None:
                parser.error("--area is required")
            result = finish(run, args.area.resolve(), args.exit_code)
            print(json.dumps(result))
            if result.get("state") == "rejected":
                parser.exit(2)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"operator final: {error}\n")


if __name__ == "__main__":
    main()
