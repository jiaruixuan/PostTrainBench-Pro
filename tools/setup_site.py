#!/usr/bin/env python3
"""Interactive-free site onboarding, generator, and doctor for PostTrainBench-Pro.

Goal: a user on a blank server should only need to choose a few predefined
deployment options and fill in a handful of paths, then run ``--doctor`` to
confirm the machine is ready.

Usage:
    python3 tools/setup_site.py --detect [--json]
    python3 tools/setup_site.py --init-local [config.local.sh] [options...]
    python3 tools/setup_site.py --init-site site.json [options...]
    python3 tools/setup_site.py --doctor [--config PATH] [--site PATH] [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_SH = REPO_ROOT / "config.sh"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lib.site_config import (  # noqa: E402
    ISOLATIONS,
    RUNTIMES,
    available_backends,
    validate_site_config,
)


def _which(name: str, extra_dir: str = "") -> str | None:
    if extra_dir:
        candidate = Path(extra_dir) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(name)


def _run_quick(cmd: list[str], timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)


def _infer_gpu_type(gpu_names: list[str]) -> str:
    joined = " ".join(gpu_names).lower()
    for token in ("b200", "h200", "h100", "h800", "a100", "a800", "l40s", "l40", "v100", "rtx4090", "4090"):
        if token in joined:
            return "rtx4090" if token == "4090" else token
    return "h100"


def detect_environment() -> dict[str, Any]:
    """Probe the current host for scheduler, container runtime, GPUs, conda, CUDA."""
    srun = _which("srun")
    sinfo = _which("sinfo")
    partitions: list[str] = []
    if sinfo:
        rc, out, _ = _run_quick([sinfo, "-h", "-o", "%P"])
        if rc == 0 and out:
            seen: set[str] = set()
            for raw in out.splitlines():
                name = raw.strip().rstrip("*")
                if name and name not in seen:
                    seen.add(name)
                    partitions.append(name)

    runtimes_found: dict[str, str] = {}
    for rt in RUNTIMES:
        found = _which(rt)
        if found:
            runtimes_found[rt] = found

    gpus: list[dict[str, str]] = []
    nvidia_smi = _which("nvidia-smi")
    if nvidia_smi:
        rc, out, _ = _run_quick(
            [nvidia_smi, "--query-gpu=index,name,memory.total", "--format=csv,noheader"]
        )
        if rc == 0 and out:
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    gpus.append(
                        {
                            "index": parts[0],
                            "name": parts[1],
                            "memory": parts[2] if len(parts) >= 3 else "",
                        }
                    )

    conda_exe = _which("conda")
    conda_root = str(Path(conda_exe).resolve().parent.parent) if conda_exe else ""

    cuda_path = ""
    for candidate in (os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"):
        if candidate and Path(candidate).is_dir():
            cuda_path = candidate
            break

    has_slurm = bool(srun)
    if has_slurm and ("singularity" in runtimes_found or "apptainer" in runtimes_found):
        rec_backend = "slurm"
        rec_container = "singularity" if "singularity" in runtimes_found else "apptainer"
    elif "docker" in runtimes_found:
        rec_backend = "local"
        rec_container = "docker"
    elif has_slurm:
        rec_backend = "slurm"
        rec_container = "singularity"
    else:
        rec_backend = "local"
        rec_container = next(iter(runtimes_found), "docker")

    gpu_type = _infer_gpu_type([g["name"] for g in gpus]) if gpus else "h100"

    return {
        "scheduler": {
            "slurm_available": has_slurm,
            "srun": srun or "",
            "partitions": partitions,
            "available_backends": list(available_backends()),
        },
        "containers": runtimes_found,
        "gpus": gpus,
        "conda_root": conda_root,
        "cuda_path": cuda_path,
        "recommended": {
            "PT_BACKEND": rec_backend,
            "PT_CONTAINER": rec_container,
            "PT_NET": "isolated",
            "PT_PARTITION": partitions[0] if (rec_backend == "slurm" and partitions) else "",
            "PT_GPU_TYPE": gpu_type,
        },
    }


from lib.io_utils import sha256_file as _raw_sha256_file


def _sha256_file(path: Path) -> str:
    return f"sha256:{_raw_sha256_file(path)}"


def _resolve_image_digest(image: str, runtime: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    img_path = Path(image)
    if runtime in ("singularity", "apptainer") and img_path.is_file():
        return _sha256_file(img_path)
    if runtime == "docker" and _which("docker"):
        rc, out, _ = _run_quick(["docker", "inspect", "--format={{.Id}}", image], timeout=10.0)
        if rc == 0 and re.match(r"^sha256:[0-9a-f]{64}$", out):
            return out
    raise SystemExit(
        "setup_site: cannot auto-compute container.image_digest for "
        f"{image!r}; pass --image-digest sha256:<64-hex-chars> or point --image at an existing .sif file"
    )


def render_local_config(
    *,
    backend: str,
    container: str,
    net: str,
    partition: str,
    gpu_type: str,
    image: str,
    models: str,
    runs: str,
    env_verl: str,
    env_base: str,
    proxy: str = "",
    gpu: str = "",
    singularity_bin: str = "",
) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "# Generated by: python3 tools/setup_site.py --init-local",
        "# Verify with:  python3 tools/setup_site.py --doctor",
        "# Full reference (60+ optional knobs): docs/environment-variables.md",
        "",
        "# --- 1. Deployment choices ---",
        f'PT_BACKEND="${{PT_BACKEND:-{backend}}}"           # slurm | local',
        f'PT_CONTAINER="${{PT_CONTAINER:-{container}}}" # singularity | apptainer | docker',
        f'PT_NET="${{PT_NET:-{net}}}"                # isolated | shared',
    ]
    if backend == "slurm":
        lines.append(f'PT_PARTITION="${{PT_PARTITION:-{partition}}}"')
        lines.append(f'PT_GPU_TYPE="${{PT_GPU_TYPE:-{gpu_type}}}"')
        if container == "docker":
            lines.append('PT_GPU_PIN="${PT_GPU_PIN:-1}"')
        else:
            lines.append('PT_GPU_PIN="${PT_GPU_PIN:-0}"')
    else:
        lines.append('PT_GPU_PIN="${PT_GPU_PIN:-1}"')
        if gpu:
            lines.append(f'PT_GPU="${{PT_GPU:-{gpu}}}"')
        else:
            lines.append('# Pass PT_GPU per run (e.g. PT_GPU=local:0 posttrainctl init-run ...)')

    lines.extend(
        [
            "",
            "# --- 2. Machine paths ---",
            f'PT_IMAGE="${{PT_IMAGE:-{image}}}"',
            f'PT_MODELS="${{PT_MODELS:-{models}}}"',
            f'PT_RUNS="${{PT_RUNS:-{runs}}}"',
        ]
    )
    if container in ("singularity", "apptainer") or env_verl or env_base:
        if env_verl:
            lines.append(f'PT_ENV_VERL="${{PT_ENV_VERL:-{env_verl}}}"')
        if env_base:
            lines.append(f'PT_ENV_BASE="${{PT_ENV_BASE:-{env_base}}}"')

    extras: list[str] = []
    if proxy:
        extras.append(f'PT_PROXY="${{PT_PROXY:-{proxy}}}"')
    if singularity_bin:
        extras.append(f'PT_SINGULARITY_BIN="${{PT_SINGULARITY_BIN:-{singularity_bin}}}"')
    if backend == "slurm" and gpu:
        extras.append(f'PT_GPU="${{PT_GPU:-{gpu}}}"')
    if extras:
        lines.append("")
        lines.append("# --- 3. Optional overrides ---")
        lines.extend(extras)

    lines.append("")
    return "\n".join(lines)


def build_site_payload(
    *,
    name: str,
    backend: str,
    container: str,
    net: str,
    partition: str,
    gpu_type: str,
    gpus_per_node: int,
    cpus_per_gpu: int,
    mem_mb_per_gpu: int,
    image: str,
    image_digest: str,
    models: str,
    runs: str,
    asset_root: str,
    cache_root: str,
    proxy: str = "",
    egress: bool = True,
) -> dict[str, Any]:
    resource: dict[str, Any] = {"backend": backend}
    if backend != "local":
        resource["partition"] = partition
        resource["gres"] = f"gpu:{gpu_type}:{gpus_per_node}"
        resource["limits"] = {
            "cpus_per_gpu": cpus_per_gpu,
            "mem_mb_per_gpu": mem_mb_per_gpu,
        }

    physical_lock = backend == "local" or container == "docker"
    gpu_binding: dict[str, Any] = {
        "strength": "device" if container == "docker" else "env",
        "physical_lock": physical_lock,
    }
    if physical_lock:
        gpu_binding["index_mapping"] = "identity"

    container_section: dict[str, Any] = {
        "runtime": container,
        "image": image,
        "image_digest": image_digest,
        "network_isolation": net,
        "mounts": [
            {
                "source": models,
                "target": "/checkpoints/base_models",
                "read_only": True,
            },
            {
                "source": asset_root,
                "target": "/assets/benchmarks",
                "read_only": True,
            },
        ],
    }
    if container == "docker":
        container_section["shm_size_mb"] = 8192

    network_section: dict[str, Any] = {
        "egress": bool(egress),
        "port_lease": "none" if net == "isolated" else "lease",
    }
    if proxy:
        network_section["proxy_url"] = proxy

    payload: dict[str, Any] = {
        "name": name,
        "description": f"Generated by tools/setup_site.py ({backend} + {container})",
        "resource": resource,
        "gpu_binding": gpu_binding,
        "container": container_section,
        "storage": {
            "run_root": runs,
            "asset_root": asset_root,
            "cache_root": cache_root,
        },
        "network": network_section,
    }
    # Fail-closed validation through the canonical schema before returning.
    validate_site_config(payload)
    return payload


def _read_effective_config(
    config_path: str | None = None, site_path: str | None = None
) -> tuple[int, dict[str, str], str]:
    env = dict(os.environ)
    if config_path is not None:
        env["PT_CONFIG"] = config_path
    if site_path is not None:
        env["PT_SITE"] = site_path

    keys = [
        "PT_CONFIG",
        "PT_SITE",
        "PT_BACKEND",
        "PT_CONTAINER",
        "PT_NET",
        "PT_PARTITION",
        "PT_GPU_TYPE",
        "PT_GPU_PIN",
        "PT_GPU",
        "PT_IMAGE",
        "PT_MODELS",
        "PT_RUNS",
        "PT_ENV_VERL",
        "PT_ENV_BASE",
        "PT_SINGULARITY_BIN",
        "PT_PROXY",
    ]
    script = (
        f'source "{CONFIG_SH}"\n'
        'for K in "$@"; do printf "%s=%s\\n" "$K" "${!K-}"; done\n'
    )
    proc = subprocess.run(
        ["bash", "-c", script, "doctor", *keys],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    values: dict[str, str] = {}
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            k, _, v = line.partition("=")
            values[k] = v
    return proc.returncode, values, proc.stderr.strip()


def run_doctor(
    *, config_path: str | None = None, site_path: str | None = None
) -> dict[str, Any]:
    checks: list[dict[str, str]] = []

    def add(status: str, name: str, detail: str, fix: str = "") -> None:
        entry = {"status": status, "check": name, "detail": detail}
        if fix:
            entry["fix"] = fix
        checks.append(entry)

    rc, cfg, err = _read_effective_config(config_path=config_path, site_path=site_path)
    if rc != 0:
        add(
            "FAIL",
            "config.sh",
            f"failed to load configuration: {err or f'exit {rc}'}",
            "Check config.local.sh syntax or PT_SITE validation errors.",
        )
        return {"ok": False, "checks": checks, "effective": {}}

    add("OK", "config.sh", "loaded cleanly")

    backends = available_backends()
    raw_backend = cfg.get("PT_BACKEND", "")
    if not raw_backend:
        backend = "slurm"
        add(
            "WARN",
            "PT_BACKEND",
            "unset (defaults to slurm)",
            "Set PT_BACKEND=slurm or PT_BACKEND=local explicitly in config.local.sh.",
        )
    elif raw_backend in backends:
        backend = raw_backend
        add("OK", "PT_BACKEND", backend)
    else:
        backend = raw_backend
        add(
            "FAIL",
            "PT_BACKEND",
            f"unsupported backend {raw_backend!r} (available: {', '.join(backends)})",
            "Set PT_BACKEND=slurm or PT_BACKEND=local.",
        )

    if backend == "slurm":
        partition = cfg.get("PT_PARTITION", "")
        if partition:
            add("OK", "PT_PARTITION", partition)
        else:
            add(
                "FAIL",
                "PT_PARTITION",
                "empty (required when PT_BACKEND=slurm)",
                "Set PT_PARTITION=<your-slurm-partition> in config.local.sh.",
            )
        srun = _which("srun")
        if srun:
            add("OK", "srun", srun)
        else:
            add(
                "FAIL",
                "srun",
                "not found on PATH",
                "Run on a Slurm login node or switch to PT_BACKEND=local.",
            )

    runtime = cfg.get("PT_CONTAINER", "")
    if runtime in RUNTIMES:
        rt_bin = _which(runtime, cfg.get("PT_SINGULARITY_BIN", ""))
        if rt_bin:
            add("OK", "PT_CONTAINER", f"{runtime} ({rt_bin})")
        else:
            add(
                "FAIL",
                "PT_CONTAINER",
                f"{runtime} binary not found",
                f"Install {runtime}, load its module, or set PT_SINGULARITY_BIN.",
            )
    else:
        add(
            "FAIL",
            "PT_CONTAINER",
            f"unsupported runtime {runtime!r} (choose: {', '.join(RUNTIMES)})",
            "Set PT_CONTAINER=singularity, apptainer, or docker.",
        )

    net = cfg.get("PT_NET", "")
    if net in ISOLATIONS:
        add("OK", "PT_NET", net)
    else:
        add(
            "FAIL",
            "PT_NET",
            f"must be 'isolated' or 'shared', got {net!r}",
            "Declare PT_NET=isolated (recommended) or PT_NET=shared in config.local.sh.",
        )

    if backend == "local" or runtime == "docker":
        pin = cfg.get("PT_GPU_PIN", "")
        if pin == "1":
            add("OK", "PT_GPU_PIN", "1 (required for local/docker)")
        else:
            add(
                "FAIL",
                "PT_GPU_PIN",
                f"got {pin!r}, but local/docker sites require PT_GPU_PIN=1",
                "Set PT_GPU_PIN=1 in config.local.sh.",
            )
    if cfg.get("PT_GPU_PIN", "") == "1" and not cfg.get("PT_GPU", "").strip():
        add(
            "WARN",
            "PT_GPU",
            "not set in site config while PT_GPU_PIN=1",
            "Set PT_GPU in config.local.sh or pass GPU=... in run.env / PT_GPU=... before init-run.",
        )

    image = cfg.get("PT_IMAGE", "")
    if not image:
        add("FAIL", "PT_IMAGE", "empty", "Set PT_IMAGE to your .sif path or Docker image ref.")
    elif runtime in ("singularity", "apptainer"):
        if Path(image).is_file():
            add("OK", "PT_IMAGE", image)
        else:
            add(
                "FAIL",
                "PT_IMAGE",
                f"file not found: {image}",
                "Set PT_IMAGE to an existing .sif file.",
            )
    else:
        add("OK", "PT_IMAGE", f"{image} (docker ref)")

    models = cfg.get("PT_MODELS", "")
    if models and Path(models).is_dir():
        subdirs = sorted(p.name for p in Path(models).iterdir() if p.is_dir())
        if subdirs:
            preview = ", ".join(subdirs[:4]) + (" ..." if len(subdirs) > 4 else "")
            add("OK", "PT_MODELS", f"{models} ({len(subdirs)} models: {preview})")
        else:
            add(
                "WARN",
                "PT_MODELS",
                f"{models} exists but has no model subdirectories yet",
                "Download base models (e.g. Qwen3-4B-Base) into PT_MODELS.",
            )
    else:
        add(
            "FAIL",
            "PT_MODELS",
            f"directory not found: {models!r}",
            "Set PT_MODELS to the directory containing base models.",
        )

    runs = cfg.get("PT_RUNS", "")
    if runs:
        runs_path = Path(runs)
        if runs_path.is_dir() and os.access(runs_path, os.W_OK):
            add("OK", "PT_RUNS", runs)
        elif not runs_path.exists() and runs_path.parent.is_dir() and os.access(runs_path.parent, os.W_OK):
            add("OK", "PT_RUNS", f"{runs} (will be created on first run)")
        else:
            add(
                "FAIL",
                "PT_RUNS",
                f"not writable: {runs}",
                "Set PT_RUNS to a writable directory.",
            )
    else:
        add("FAIL", "PT_RUNS", "empty", "Set PT_RUNS to a writable directory.")

    if runtime in ("singularity", "apptainer"):
        for key in ("PT_ENV_VERL", "PT_ENV_BASE"):
            val = cfg.get(key, "")
            if val and Path(val).is_dir():
                add("OK", key, val)
            else:
                add(
                    "WARN",
                    key,
                    f"directory not found: {val!r}",
                    f"Set {key} to your site conda environment if training/eval uses host-mounted envs.",
                )


    # Host utility checks (required for detached runs, locks, hashing, port guards)
    missing_req = [cmd for cmd in ("flock", "sha256sum", "git", "setsid") if not _which(cmd)]
    if missing_req:
        add(
            "FAIL",
            "host_tools",
            f"missing required utilities: {', '.join(missing_req)}",
            f"Install {', '.join(missing_req)} on the host.",
        )
    else:
        add("OK", "host_tools", "flock, sha256sum, git, setsid available")

    missing_opt = [cmd for cmd in ("tmux",) if not _which(cmd)]
    if not (_which("ss") or _which("lsof")):
        missing_opt.append("ss/lsof")
    if missing_opt:
        add(
            "WARN",
            "host_tools_opt",
            f"missing recommended utilities: {', '.join(missing_opt)}",
            "Install tmux (for --detach runs) and iproute2 (ss) or lsof (for port guard).",
        )
    else:
        add("OK", "host_tools_opt", "tmux and ss/lsof available")

    ok = all(item["status"] != "FAIL" for item in checks)
    return {"ok": ok, "checks": checks, "effective": cfg}


def _print_detect(info: dict[str, Any]) -> None:
    print("PostTrainBench-Pro host detection")
    print("---------------------------------")
    sched = info["scheduler"]
    print(
        f"Scheduler : {'slurm (' + sched['srun'] + ')' if sched['slurm_available'] else 'local (no srun)'}"
    )
    if sched["partitions"]:
        print(f"Partitions: {', '.join(sched['partitions'][:8])}")
    rts = info["containers"]
    print(f"Containers: {', '.join(f'{k}={v}' for k, v in rts.items()) or 'none found'}")
    gpus = info["gpus"]
    if gpus:
        summary = f"{len(gpus)}x {gpus[0]['name']}"
        if gpus[0]["memory"]:
            summary += f" ({gpus[0]['memory']})"
        print(f"GPUs      : {summary}")
    else:
        print("GPUs      : none visible on this node (normal for Slurm login nodes)")
    if info["conda_root"]:
        print(f"Conda root: {info['conda_root']}")
    if info["cuda_path"]:
        print(f"CUDA path : {info['cuda_path']}")
    rec = info["recommended"]
    print("\nRecommended deployment choices:")
    for k, v in rec.items():
        if v:
            print(f"  {k}={v}")


def _print_doctor(report: dict[str, Any]) -> None:
    for item in report["checks"]:
        tag = f"[{item['status']:4s}]"
        print(f"{tag} {item['check']:16s} {item['detail']}")
        if item.get("fix"):
            print(f"       -> fix: {item['fix']}")
    print()
    if report["ok"]:
        print("Doctor result: READY (all required checks passed).")
    else:
        print("Doctor result: NOT READY (fix the [FAIL] items above).")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect host capabilities, generate minimal site config, or run preflight doctor."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--detect", action="store_true", help="Probe host scheduler, runtime, and GPUs.")
    mode.add_argument(
        "--init-local",
        nargs="?",
        const="config.local.sh",
        metavar="PATH",
        help="Generate a minimal config.local.sh (default: config.local.sh).",
    )
    mode.add_argument(
        "--init-site",
        metavar="PATH",
        help="Generate and validate a typed site.json file.",
    )
    mode.add_argument(
        "--doctor",
        action="store_true",
        help="Validate effective site configuration and host paths.",
    )

    parser.add_argument("--json", action="store_true", help="Emit JSON for --detect or --doctor.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output file.")
    parser.add_argument("--config", help="Override PT_CONFIG path for --doctor.")
    parser.add_argument("--site", help="Override PT_SITE path for --doctor.")

    # Selectable choices + required paths for --init-local / --init-site
    parser.add_argument("--name", default="my-site", help="Site name for --init-site.")
    parser.add_argument("--backend", choices=available_backends() or ("slurm", "local"))
    parser.add_argument("--container", choices=RUNTIMES)
    parser.add_argument("--net", choices=ISOLATIONS, default="isolated")
    parser.add_argument("--partition", default="")
    parser.add_argument("--gpu-type", default="")
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--cpus-per-gpu", type=int, default=14)
    parser.add_argument("--mem-mb-per-gpu", type=int, default=225280)
    parser.add_argument("--image", default="")
    parser.add_argument("--image-digest", default="")
    parser.add_argument("--models", default="")
    parser.add_argument("--runs", default="")
    parser.add_argument("--asset-root", default="")
    parser.add_argument("--cache-root", default="")
    parser.add_argument("--env-verl", default="")
    parser.add_argument("--env-base", default="")
    parser.add_argument("--proxy", default="")
    parser.add_argument(
        "--no-egress",
        action="store_true",
        help="Disable login-side agent outbound network egress in --init-site (default: egress enabled).",
    )
    parser.add_argument("--gpu", default="")
    parser.add_argument("--singularity-bin", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.detect:
        info = detect_environment()
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            _print_detect(info)
        return 0

    if args.doctor:
        report = run_doctor(config_path=args.config, site_path=args.site)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_doctor(report)
        return 0 if report["ok"] else 1

    detected = detect_environment()["recommended"]
    backend = args.backend or detected["PT_BACKEND"]
    container = args.container or detected["PT_CONTAINER"]
    net = args.net
    partition = args.partition or (detected["PT_PARTITION"] if backend == "slurm" else "")
    gpu_type = args.gpu_type or detected["PT_GPU_TYPE"]

    default_image = (
        str(REPO_ROOT / "system/images/posttrain_base.sif")
        if container in ("singularity", "apptainer")
        else "posttrain-base:latest"
    )
    image = args.image or default_image
    models = args.models or str((REPO_ROOT.parent / "base-models").resolve())
    runs = args.runs or str((REPO_ROOT / "system/runs").resolve())

    if args.init_local is not None:
        out_path = Path(args.init_local)
        if out_path.exists() and not args.force:
            raise SystemExit(f"setup_site: {out_path} already exists (pass --force to overwrite)")
        content = render_local_config(
            backend=backend,
            container=container,
            net=net,
            partition=partition,
            gpu_type=gpu_type,
            image=image,
            models=models,
            runs=runs,
            env_verl=args.env_verl,
            env_base=args.env_base,
            proxy=args.proxy,
            gpu=args.gpu,
            singularity_bin=args.singularity_bin,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(f"Wrote {out_path}")
        print(f"Next: review {out_path} and run: python3 tools/setup_site.py --doctor --config {out_path}")
        return 0

    if args.init_site:
        out_path = Path(args.init_site)
        if out_path.exists() and not args.force:
            raise SystemExit(f"setup_site: {out_path} already exists (pass --force to overwrite)")
        if backend == "slurm" and not partition:
            raise SystemExit("setup_site: --partition is required for --init-site with backend=slurm")
        digest = _resolve_image_digest(image, container, args.image_digest or None)
        asset_root = args.asset_root or str((REPO_ROOT.parent / "datasets").resolve())
        cache_root = args.cache_root or str((REPO_ROOT.parent / "hf_home").resolve())
        payload = build_site_payload(
            name=args.name,
            backend=backend,
            container=container,
            net=net,
            partition=partition,
            gpu_type=gpu_type,
            gpus_per_node=args.gpus_per_node,
            cpus_per_gpu=args.cpus_per_gpu,
            mem_mb_per_gpu=args.mem_mb_per_gpu,
            image=image,
            image_digest=digest,
            models=models,
            runs=runs,
            asset_root=asset_root,
            cache_root=cache_root,
            proxy=args.proxy,
            egress=not args.no_egress,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote and validated {out_path}")
        print(f"Next: export PT_SITE={out_path.resolve()} && python3 tools/setup_site.py --doctor")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
