#!/usr/bin/env python3
"""Build or verify the pinned `verl` and `base` (LLaMA-Factory) Python environments.

Reads `env_specs/env_spec.json`, `requirements-*.txt`, and `*.patch` so a blank
server can reproduce the exact training/evaluation environments without any
hidden host priors.

Usage:
    python3 tools/setup_envs.py --print-plan
    python3 tools/setup_envs.py --build all --dest ../conda_envs
    python3 tools/setup_envs.py --build verl --dest ../conda_envs --method venv
    python3 tools/setup_envs.py --check --verl ../conda_envs/complete_posttrain_env --base ../conda_envs/base_posttrain_env
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO_ROOT / "env_specs"
SPEC_PATH = SPEC_DIR / "env_spec.json"


def load_spec(path: Path = SPEC_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _resolve_venv_python(py_ver: str) -> str:
    """Resolve a host Python binary matching the pinned major.minor version."""
    parts = py_ver.split(".")
    major_minor = ".".join(parts[:2]) if len(parts) >= 2 else py_ver
    candidates = [
        shutil.which(f"python{major_minor}"),
        sys.executable,
    ]
    for cand in candidates:
        if not cand:
            continue
        proc = subprocess.run(
            [cand, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip() == major_minor:
            return cand
    raise SystemExit(
        f"setup_envs: --method venv requires Python {major_minor} (pinned {py_ver}), "
        f"but python{major_minor} was not found and {sys.executable} has a different version. "
        f"Install python{major_minor} or use --method conda."
    )


def build_one(name: str, entry: dict[str, Any], dest_root: Path, method: str = "auto") -> Path:
    env_dir = (dest_root / entry["default_dir_name"]).resolve()
    py_ver = entry["python_version"]
    req_file = SPEC_DIR / entry["requirements"]
    src_info = entry["source"]
    patch_file = SPEC_DIR / src_info["patch"]

    if method == "auto":
        method = "conda" if shutil.which("conda") else "venv"

    if not (env_dir / "bin/python3").is_file():
        env_dir.parent.mkdir(parents=True, exist_ok=True)
        if method == "conda":
            conda = shutil.which("conda")
            if not conda:
                raise SystemExit("conda not found on PATH; pass --method venv or install conda")
            _run([conda, "create", "-y", "-p", str(env_dir), f"python={py_ver}"])
        else:
            py_host = _resolve_venv_python(py_ver)
            _run([py_host, "-m", "venv", str(env_dir)])

    py_bin = str(env_dir / "bin/python3")
    _run([py_bin, "-m", "pip", "install", "--upgrade", "pip"])
    _run([py_bin, "-m", "pip", "install", "-r", str(req_file)])

    src_dir = env_dir / entry["source_subdir"]
    if not (src_dir / ".git").exists():
        src_dir.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", src_info["repo"], str(src_dir)])
    _run(["git", "-C", str(src_dir), "fetch", "--all", "--tags"])
    _run(["git", "-C", str(src_dir), "checkout", "--force", src_info["commit"]])
    _run(["git", "-C", str(src_dir), "reset", "--hard", src_info["commit"]])

    if patch_file.is_file() and patch_file.stat().st_size > 0:
        _run(["git", "-C", str(src_dir), "apply", "--check", str(patch_file)])
        _run(["git", "-C", str(src_dir), "apply", str(patch_file)])

    _run([py_bin, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(src_dir)])
    return env_dir


def check_one(name: str, entry: dict[str, Any], env_dir: Path) -> list[str]:
    issues: list[str] = []
    if not env_dir.is_dir():
        return [f"{name}: directory not found: {env_dir}"]
    py = env_dir / "bin/python3"
    if not py.is_file():
        issues.append(f"{name}: missing python3 binary: {py}")
    src_dir = env_dir / entry["source_subdir"]
    if not src_dir.is_dir():
        issues.append(f"{name}: missing source directory: {src_dir}")
    elif (src_dir / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(src_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        head = proc.stdout.strip()
        expected = entry["source"]["commit"]
        if head != expected:
            issues.append(f"{name}: source HEAD {head[:12]} != pinned {expected[:12]}")
        patch_file = SPEC_DIR / entry["source"]["patch"]
        if patch_file.is_file() and patch_file.stat().st_size > 0:
            diff_proc = subprocess.run(
                ["git", "-C", str(src_dir), "diff", "--quiet"],
                capture_output=True,
                check=False,
            )
            if diff_proc.returncode == 0:
                issues.append(f"{name}: pinned patch {patch_file.name} does not appear to be applied in {src_dir}")
    return issues


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or verify pinned verl/base environments.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print-plan", action="store_true", help="Print pinned versions, commits, and patches.")
    mode.add_argument("--build", choices=("verl", "base", "all"), help="Build one or both environments.")
    mode.add_argument("--check", action="store_true", help="Verify existing verl/base environment directories.")
    parser.add_argument("--dest", type=Path, default=REPO_ROOT.parent / "conda_envs", help="Target directory for --build.")
    parser.add_argument("--method", choices=("auto", "conda", "venv"), default="auto")
    parser.add_argument("--verl", type=Path, help="Existing verl env path for --check.")
    parser.add_argument("--base", type=Path, help="Existing base env path for --check.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    spec = load_spec()
    envs = spec["envs"]

    if args.print_plan:
        for name, entry in envs.items():
            req_path = SPEC_DIR / entry["requirements"]
            pkg_count = sum(1 for ln in req_path.read_text(encoding="utf-8").splitlines() if ln.strip())
            src = entry["source"]
            print(f"[{name}] dir={entry['default_dir_name']} python={entry['python_version']} packages={pkg_count}")
            print(f"  source: {src['repo']} @ {src['commit'][:12]} + {src['patch']} ({src['patch_bytes']} bytes)")
        return 0

    if args.build:
        targets = ["verl", "base"] if args.build == "all" else [args.build]
        for name in targets:
            out = build_one(name, envs[name], args.dest, method=args.method)
            print(f"Built {name}: {out}")
        return 0

    if args.check:
        all_issues: list[str] = []
        verl_dir = args.verl or (args.dest / envs["verl"]["default_dir_name"])
        base_dir = args.base or (args.dest / envs["base"]["default_dir_name"])
        all_issues.extend(check_one("verl", envs["verl"], verl_dir))
        all_issues.extend(check_one("base", envs["base"], base_dir))
        if all_issues:
            for item in all_issues:
                print(f"[FAIL] {item}", file=sys.stderr)
            return 1
        print(f"[OK] verl={verl_dir}")
        print(f"[OK] base={base_dir}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
