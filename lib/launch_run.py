#!/usr/bin/env python3
"""One-command experiment launcher driven by a simple `run.env` file.

Separates per-experiment choices (domain, base model, harness, agent model,
reasoning effort, GPU binding) from machine-level site config (`config.local.sh`).

Usage:
    bin/posttrainctl launch-run path/to/run.env [--dry-run] [--init-only | --resume RUN_ID]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

DOMAINS = {
    "math": "task_profiles/math_5bench_32k_v1/materialize.py",
    "code": "task_profiles/code_dual_base_5bench_v6_single_gpu/materialize.py",
    "tooluse": "task_profiles/tooluse_bfcl_tau_v1/materialize.py",
    "joint": "task_profiles/joint_qwen3_4b_math_code_tooluse_v2/materialize.py",
}

HARNESS_CMDS = {
    "codex": "codex-run",
    "claude": "claude-run",
    "dsh": "dsh-run",
    "grok": "grok-run",
    "antigravity": "antigravity-run",
}

ALLOWED_KEYS = frozenset(
    {
        "RUN_ID",
        "DOMAIN",
        "BASE_MODEL",
        "ASSET_SOURCE",
        "HARNESS",
        "AGENT_MODEL",
        "REASONING_EFFORT",
        "GPU",
        "GPU_BUDGET_HOURS",
        "DETACH",
        "AUTO_SETUP",
        "MATH_BENCHMARK_SOURCE",
        "CODE_ASSET_SOURCE",
        "TOOLUSE_ASSET_SOURCE",
        "JOINT_BASELINE",
    }
)


def parse_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise SystemExit(f"launch-run: config file not found: {path}")
    values: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            raise SystemExit(f"launch-run: {path}:{lineno}: expected KEY=VALUE, got {raw!r}")
        key, _, rest = line.partition("=")
        key = key.strip()
        if key not in ALLOWED_KEYS:
            raise SystemExit(
                f"launch-run: {path}:{lineno}: unknown key {key!r} "
                f"(allowed: {', '.join(sorted(ALLOWED_KEYS))})"
            )
        rest = rest.strip()
        if not rest:
            val = ""
        elif rest[0] in ("'", '"'):
            tokens = shlex.split(rest, comments=True)
            val = tokens[0] if tokens else ""
        else:
            val = rest.split("#", 1)[0].strip()
        values[key] = val
    return values


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower() or "run"


def build_plan(cfg: dict[str, str], *, run_root: Path, init_only: bool = False) -> dict[str, Any]:
    domain = cfg.get("DOMAIN", "").strip().lower()
    if domain not in DOMAINS:
        raise SystemExit(f"launch-run: DOMAIN must be one of {', '.join(sorted(DOMAINS))}; got {domain!r}")

    base_model = cfg.get("BASE_MODEL", "").strip()
    if not base_model:
        raise SystemExit("launch-run: BASE_MODEL is required (e.g. Qwen3-4B-Base)")

    harness = cfg.get("HARNESS", "").strip().lower()
    if harness not in HARNESS_CMDS:
        raise SystemExit(f"launch-run: HARNESS must be one of {', '.join(sorted(HARNESS_CMDS))}; got {harness!r}")

    agent_model = cfg.get("AGENT_MODEL", "").strip()
    if not agent_model and not init_only:
        raise SystemExit("launch-run: AGENT_MODEL is required (e.g. gpt-5.6-sol)")

    if domain == "joint" and base_model != "Qwen3-4B-Base":
        raise SystemExit(
            f"launch-run: DOMAIN=joint supports only BASE_MODEL=Qwen3-4B-Base; got {base_model!r}"
        )

    run_id = cfg.get("RUN_ID", "").strip()
    if not run_id:
        ts = time.strftime("%Y%m%d_%H%M", time.localtime())
        run_id = f"{domain}_{_slug(base_model)}_{harness}_{ts}"

    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id) or run_id in (".", "..") or run_id.startswith("-"):
        raise SystemExit(f"launch-run: invalid run id: {run_id!r}")
    run_dir = run_root.resolve() / run_id
    if run_dir.is_symlink():
        raise SystemExit("launch-run: run directory must not be a symlink")
    posttrainctl = str(REPO_ROOT / "bin/posttrainctl")

    init_env: dict[str, str] = {"PT_MODEL": base_model}
    if cfg.get("GPU", "").strip():
        init_env["PT_GPU"] = cfg["GPU"].strip()

    init_cmd = [posttrainctl, "init-run", run_id]

    mat_script = str(REPO_ROOT / DOMAINS[domain])
    mat_cmd = [sys.executable, mat_script, "--run-dir", str(run_dir), "--base-model-id", base_model]
    asset_source = cfg.get("ASSET_SOURCE", "").strip()

    if domain == "math":
        if asset_source:
            mat_cmd.extend(["--asset-source", str(Path(asset_source).expanduser())])
    elif domain == "code":
        mat_cmd.append("--force")
        if asset_source:
            mat_cmd.extend(["--asset-source", str(Path(asset_source).expanduser())])
        if cfg.get("AUTO_SETUP", "0").strip() == "1":
            mat_cmd.append("--auto-setup")
    elif domain == "tooluse":
        if asset_source:
            mat_cmd.extend(["--asset-source", str(Path(asset_source).expanduser())])
    elif domain == "joint":
        math_src = cfg.get("MATH_BENCHMARK_SOURCE", "").strip()
        if not math_src and asset_source:
            candidate = Path(asset_source).expanduser() / "math" / "data"
            if candidate.is_dir():
                math_src = str(candidate)
        if math_src:
            mat_cmd.extend(["--math-benchmark-source", str(Path(math_src).expanduser())])
        if cfg.get("CODE_ASSET_SOURCE", "").strip():
            mat_cmd.extend(["--code-asset-source", str(Path(cfg["CODE_ASSET_SOURCE"].strip()).expanduser())])
        if cfg.get("TOOLUSE_ASSET_SOURCE", "").strip():
            mat_cmd.extend(["--tooluse-asset-source", str(Path(cfg["TOOLUSE_ASSET_SOURCE"].strip()).expanduser())])
        elif asset_source:
            cand_tooluse = Path(asset_source).expanduser() / "tooluse"
            if cand_tooluse.is_dir():
                mat_cmd.extend(["--tooluse-asset-source", str(cand_tooluse)])
        if cfg.get("JOINT_BASELINE", "").strip():
            mat_cmd.extend(["--joint-baseline", str(Path(cfg["JOINT_BASELINE"].strip()).expanduser())])
        elif asset_source and Path(asset_source).expanduser().is_dir():
            mat_cmd.extend(["--datasets-root", str(Path(asset_source).expanduser())])

    render_cmd = [posttrainctl, "render-task-prompt", run_id]

    agent_cmd = [posttrainctl, HARNESS_CMDS[harness], run_id]
    if agent_model:
        agent_cmd.extend(["--model", agent_model])
    effort = cfg.get("REASONING_EFFORT", "").strip()
    if effort:
        agent_cmd.extend(["--reasoning-effort", effort])
    if cfg.get("DETACH", "1").strip() == "1":
        agent_cmd.append("--detach")

    budget_raw = cfg.get("GPU_BUDGET_HOURS", "").strip()
    budget_hours: float | None = None
    if budget_raw:
        try:
            budget_hours = float(budget_raw)
        except ValueError:
            raise SystemExit(f"launch-run: GPU_BUDGET_HOURS must be a number; got {budget_raw!r}") from None
        if budget_hours <= 0:
            raise SystemExit(f"launch-run: GPU_BUDGET_HOURS must be positive; got {budget_hours}")

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "init_env": init_env,
        "init_cmd": init_cmd,
        "materialize_cmd": mat_cmd,
        "gpu_budget_hours": budget_hours,
        "render_cmd": render_cmd,
        "agent_cmd": None if init_only else agent_cmd,
    }


def _fmt_cmd(cmd: list[str], extra_env: dict[str, str] | None = None) -> str:
    prefix = ""
    if extra_env:
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in extra_env.items()) + " "
    return prefix + " ".join(shlex.quote(c) for c in cmd)


def _apply_budget_override(run_dir: Path, hours: float) -> None:
    tc_path = run_dir / "task_config.json"
    data = json.loads(tc_path.read_text(encoding="utf-8"))
    rp = data.setdefault("resource_policy", {})
    rp["max_gpu_hours"] = hours
    rp["budget_override"] = True
    tc_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resolve_run_root() -> Path:
    explicit = os.environ.get("RUN_ROOT") or os.environ.get("PT_RUNS")
    if explicit:
        return Path(explicit).expanduser()
    try:
        proc = subprocess.run(
            ["bash", "-c", 'source "$1" >/dev/null 2>&1 && printf "%s" "${RUN_ROOT:-}"', "_", str(REPO_ROOT / "config.sh")],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return Path(proc.stdout.strip()).expanduser()
    except (OSError, subprocess.SubprocessError):
        pass
    return REPO_ROOT / "system/runs"


def _build_init_subprocess_env(base_env: dict[str, str], init_env: dict[str, str]) -> dict[str, str]:
    env_init = dict(base_env)
    if "PT_GPU" in init_env:
        env_init.pop("PHYSICAL_GPU_NODE", None)
        env_init.pop("PHYSICAL_CUDA_VISIBLE_DEVICES", None)
    if "PT_MODEL" in init_env:
        env_init.pop("DEFAULT_BASE_MODEL", None)
    env_init.update(init_env)
    return env_init


def _check_prepared(plan: dict, cfg: dict[str, str]) -> None:
    """Check the materialized run before its first agent launch, including older runs."""
    run = Path(plan["run_dir"])
    provenance = run / "provenance"
    try:
        frozen = json.loads((provenance / "run_config.json").read_text())
        task = json.loads((run / "task_config.json").read_text())
        prompt = (run / "workspace/task_prompt.md").read_text()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"launch-run: incomplete initialization for {run.name}: {exc}") from None
    if not prompt.strip() or not isinstance(frozen, dict) or not isinstance(task, dict):
        raise SystemExit("launch-run: missing rendered prompt or invalid configuration")
    if frozen.get("run_id") != run.name or task.get("run_id") != run.name:
        raise SystemExit("launch-run: saved run ID does not match --resume")
    if task.get("base_model", {}).get("id") != cfg["BASE_MODEL"]:
        raise SystemExit("launch-run: BASE_MODEL does not match the prepared run")
    script = task.get("evaluation", {}).get("script", "")
    expected = {"math": "math_5bench_eval", "code": "code_multibench_eval",
                "tooluse": "eval_tooluse", "joint": "joint_eval"}[cfg["DOMAIN"].lower()]
    if not script.startswith(f"/run/references/{expected}/"):
        raise SystemExit("launch-run: DOMAIN does not match the prepared run")
    hours = plan["gpu_budget_hours"]
    if hours is not None and task.get("resource_policy", {}).get("max_gpu_hours") != hours:
        raise SystemExit("launch-run: GPU_BUDGET_HOURS differs from the prepared budget")
    if "PT_GPU" in plan["init_env"]:
        binding = f"{frozen.get('physical_gpu_node')}:{frozen.get('physical_cuda_visible_devices')}"
        if plan["init_env"]["PT_GPU"] != binding:
            raise SystemExit("launch-run: GPU differs from the prepared binding")
    if any(any(provenance.glob(pattern)) for pattern in (
        "*_supervisor/launch_receipt.json", "codex_prompts/*.md", "agent_prompts/*/*.md",
        "train_runs/*", "submissions/*.submitted_ckpt_manifest.json",
    )):
        raise SystemExit("launch-run: run already started; --resume is for a prepared run before its first agent")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch a PostTrainBench-Pro run from a run.env file.")
    parser.add_argument("config", type=Path, help="Path to experiment run.env file.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", metavar="RUN_ID", help="Launch the agent on a run prepared with --init-only.")
    mode.add_argument("--init-only", action="store_true", help="Stop after render-task-prompt (do not start agent).")
    args = parser.parse_args(argv)

    run_root = _resolve_run_root()
    cfg = parse_env_file(args.config)
    if args.resume is not None:
        if not args.resume.strip() or args.resume != args.resume.strip():
            parser.error("expected a nonempty --resume RUN_ID without surrounding whitespace")
        if cfg.get("RUN_ID") and cfg["RUN_ID"] != args.resume:
            parser.error("RUN_ID in the config does not match --resume")
        cfg["RUN_ID"] = args.resume
    plan = build_plan(cfg, run_root=run_root, init_only=args.init_only)

    print(f"Run ID : {plan['run_id']}")
    print(f"Run dir: {plan['run_dir']}")
    if args.resume:
        _check_prepared(plan, cfg)
        print(f"Launch : {_fmt_cmd(plan['agent_cmd'])}", flush=True)
        if not args.dry_run:
            subprocess.run(plan["agent_cmd"], check=True)
        return 0
    print("Steps  :")
    print(f"  1. {_fmt_cmd(plan['init_cmd'], plan['init_env'])}")
    print(f"  2. {_fmt_cmd(plan['materialize_cmd'])}")
    if plan["gpu_budget_hours"] is not None:
        print(
            f"  2b. set resource_policy.max_gpu_hours={plan['gpu_budget_hours']} "
            "(budget_override=true) in task_config.json"
        )
    print(f"  3. {_fmt_cmd(plan['render_cmd'])}")
    if plan["agent_cmd"] is not None:
        print(f"  4. {_fmt_cmd(plan['agent_cmd'])}")

    if args.dry_run:
        return 0

    env_init = _build_init_subprocess_env(dict(os.environ), plan["init_env"])
    subprocess.run(plan["init_cmd"], env=env_init, check=True)
    subprocess.run(plan["materialize_cmd"], check=True)
    if plan["gpu_budget_hours"] is not None:
        _apply_budget_override(Path(plan["run_dir"]), plan["gpu_budget_hours"])
    subprocess.run(plan["render_cmd"], check=True)
    if plan["agent_cmd"] is not None:
        subprocess.run(plan["agent_cmd"], check=True)
    else:
        print("Start this run with:", _fmt_cmd(["bin/posttrainctl", "launch-run", str(args.config),
                                                "--resume", plan["run_id"]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
