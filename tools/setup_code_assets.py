#!/usr/bin/env python3
"""Bootstrap and verify Code v6 external assets on a blank server.

Reads ``task_profiles/code_dual_base_5bench_v6_single_gpu/asset_spec.json`` and
``requirements-py310.txt`` so an operator on a fresh machine can:

* inspect the exact pinned Python version, upstream vendor commits, and 10
  benchmark input SHA-256 hashes (``--print-plan``);
* build the isolated Python 3.10.20 evaluation runtime from scratch
  (``--build-runtime``);
* download and SHA-256-verify the 10 benchmark input files from a Hugging Face
  dataset repo or local mirror (``--fetch-inputs``); and
* audit an existing ``--asset-source`` directory before materializing any run
  (``--check``).

Standard library only.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = REPO_ROOT / "task_profiles" / "code_dual_base_5bench_v6_single_gpu"
DEFAULT_SPEC = PROFILE_DIR / "asset_spec.json"
CHUNK = 1 << 20


def load_spec(path: Path = DEFAULT_SPEC) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise SystemExit(f"{path}: unsupported asset_spec schema_version")
    return data


def default_asset_root(spec: dict[str, Any]) -> Path:
    env_name = str(spec.get("env_var") or "POSTTRAIN_CODE_ASSETS")
    env_val = os.environ.get(env_name, "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    rel = str(spec.get("default_relative_path") or "system/task_assets/code_multibench_posttrain_aligned_v6_dual_single_gpu")
    return (REPO_ROOT / rel).resolve()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def print_plan(spec: dict[str, Any], asset_root: Path) -> None:
    runtime = spec["runtime"]
    req_path = PROFILE_DIR / runtime["requirements_file"]
    print(f"Code v6 Asset Setup Plan (protocol: {spec['protocol_id']})")
    print(f"Target directory (--asset-source / ${spec['env_var']}): {asset_root}")
    print()
    print("1. Build isolated Python runtime:")
    print(f"   python3 tools/setup_code_assets.py --asset-source {asset_root} --build-runtime")
    print(f"   (Python {runtime['python_version']} + {req_path.relative_to(REPO_ROOT)})")
    print()
    print("2. Bootstrap upstream vendor scorers (pinned commits/releases):")
    print(f"   python3 tools/setup_code_assets.py --asset-source {asset_root} --bootstrap-vendor")
    for name, info in sorted(spec["vendor_sources"].items()):
        if "repo" in info:
            print(f"   - {name}: {info['repo']} @ {info['commit']} -> {info['relative_dir']}")
        else:
            print(f"   - {name}: {info['package']}=={info['version']} -> {info['relative_dir']}")
    print()
    print(f"3. Fetch & verify {len(spec['inputs'])} benchmark input files:")
    print(
        f"   python3 tools/setup_code_assets.py "
        f"--asset-source {asset_root} --fetch-inputs --repo zx10086/posttrain-datasets"
    )
    print()
    print("4. Verify full asset bundle before materializing a run:")
    print(f"   python3 tools/setup_code_assets.py --asset-source {asset_root} --check")
    print(f"   export {spec['env_var']}={asset_root}")



SHIPPED = PROFILE_DIR / "references"
PROTOCOL = PROFILE_DIR / "protocol/protocol.json"


def resolve_code_inputs_dir(asset_root: Path) -> Path:
    """Prefer an installed bundle over an empty directory left by a failed fetch."""
    candidates = [asset_root / rel for rel in ("code_multibench_inputs", "inputs", "code/inputs")]
    if asset_root.resolve() == (REPO_ROOT / load_spec()["default_relative_path"]).resolve():
        candidates.append(REPO_ROOT.parent / "datasets/code/inputs")
    for path in candidates:
        if (path / "input_manifest.json").is_file():
            return path
    return next((p for p in candidates if p.is_dir()), candidates[0])


def required_file(asset_root: Path, relative: str) -> Path:
    if relative.startswith("code_multibench_inputs/"):
        return resolve_code_inputs_dir(asset_root) / relative.split("/", 1)[1]
    if relative == "code_multibench_eval/protocol.json":
        return PROTOCOL
    return SHIPPED / relative


VENDOR_PAYLOAD_FILES: dict[str, str] = {
    "bigcodebench": "bigcodebench/evaluate.py",
    "cruxeval": "evaluation/utils_general.py",
    "evalplus": "evalplus/__init__.py",
    "livecodebench": "lcb_runner/evaluation/compute_code_generation_metrics.py",
}
# Kept for backwards compatibility with callers/tests that inspect the top-level directory name.
VENDOR_PAYLOAD_MARKERS: dict[str, str] = {
    name: Path(rel).parts[0] for name, rel in VENDOR_PAYLOAD_FILES.items()
}


def vendor_payload(name: str) -> str:
    return "_vendor" if name == "evalplus" else "official_" + name


def runtime_receipt_path(spec: dict[str, Any], asset_root: Path) -> Path:
    rel_dir = str(spec["runtime"]["relative_dir"])
    if rel_dir.startswith("code_multibench_eval/"):
        return asset_root / "code_multibench_eval" / "runtime_install_receipt.json"
    return (asset_root / rel_dir).parent / "runtime_install_receipt.json"


def check_runtime_ready(spec: dict[str, Any], asset_root: Path) -> list[str]:
    issues: list[str] = []
    rel_dir = str(spec["runtime"]["relative_dir"])
    runtime_root = asset_root / rel_dir
    if not runtime_root.is_dir():
        return [f"missing Code v6 Python runtime directory: {rel_dir} (run --build-runtime)"]
    runtime_py = runtime_root / "bin" / "python"
    if not runtime_py.exists():
        issues.append(f"missing Code v6 Python executable: {rel_dir}/bin/python (run --build-runtime)")
        return issues
    try:
        resolved_py = runtime_py.resolve(strict=True)
        resolved_root = runtime_root.resolve(strict=True)
    except OSError as exc:
        issues.append(f"unresolvable Code v6 Python executable {rel_dir}/bin/python: {exc}")
        return issues
    if not resolved_py.is_relative_to(resolved_root):
        issues.append(f"Code v6 Python executable escapes runtime root: {runtime_py} -> {resolved_py}")
    if not resolved_py.is_file() or not os.access(resolved_py, os.X_OK):
        issues.append(f"Code v6 Python binary is not executable: {rel_dir}/bin/python")
    receipt = runtime_receipt_path(spec, asset_root)
    if receipt.is_symlink() or not receipt.is_file():
        issues.append(f"missing Code v6 runtime install receipt: {receipt} (run --build-runtime)")
        return issues
    try:
        payload = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(f"invalid Code v6 runtime install receipt {receipt}: {exc}")
        return issues
    if not isinstance(payload, dict):
        issues.append(f"Code v6 runtime install receipt must be a JSON object: {receipt}")
        return issues
    if payload.get("delivery") != "copied_snapshot":
        issues.append(
            f"Code v6 runtime install receipt has unexpected delivery={payload.get('delivery')!r} "
            "(expected 'copied_snapshot')"
        )
    if resolved_py.is_file():
        actual_sha = sha256_of(resolved_py)
        if payload.get("python_sha256") != actual_sha:
            issues.append(
                f"Code v6 runtime install receipt python_sha256 mismatch for {rel_dir}/bin/python"
            )
    return issues


def check_vendor_ready(name: str, info: dict[str, Any], asset_root: Path) -> list[str]:
    issues: list[str] = []
    if "scorer_sha256" in info:
        scripts = SHIPPED / info["relative_dir"] / "scripts"
        if not any(sha256_of(p) == info["scorer_sha256"] for p in scripts.glob("*.py")):
            issues.append(f"missing or mismatched shipped scorer for {name}")
    base_dir = asset_root / info["relative_dir"]
    payload_dir = base_dir / vendor_payload(name)
    if not payload_dir.is_dir():
        issues.append(
            f"missing vendor payload directory for {name}: {info['relative_dir']}/{vendor_payload(name)}"
        )
        return issues
    if not any(payload_dir.iterdir()):
        issues.append(
            f"empty vendor payload directory for {name}: {info['relative_dir']}/{vendor_payload(name)}"
        )
        return issues
    marker_file = VENDOR_PAYLOAD_FILES.get(name)
    if marker_file:
        marker_path = payload_dir / marker_file
        if marker_path.is_symlink() or not marker_path.is_file():
            issues.append(
                f"incomplete vendor payload for {name}: missing file {marker_file!r} under "
                f"{info['relative_dir']}/{vendor_payload(name)}"
            )
    return issues


def stage_evaluator(asset_root: Path, target: Path) -> list[dict[str, str]]:
    """Copy only release-owned code. Bind upstream dependencies below the wrappers."""
    source = asset_root / "code_multibench_eval"
    shutil.copytree(
        SHIPPED / "code_multibench_eval",
        target,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copy2(PROTOCOL, target / "protocol.json")
    receipt = source / "runtime_install_receipt.json"
    if receipt.is_file():
        shutil.copy2(receipt, target / receipt.name)
    mounts = []
    paths = [Path("runtime")]
    for name in load_spec()["vendor_sources"]:
        paths.append(Path("vendor") / name / vendor_payload(name))
    for rel in paths:
        if (source / rel).is_dir():
            (target / rel).mkdir(parents=True, exist_ok=True)
            mounts.append({"source": str((source / rel).resolve()), "target": str(target / rel)})
    return mounts


@contextmanager
def setup_lock(asset_root: Path):
    """Serialize explicit provisioning. Ordinary materialization needs no writes."""
    asset_root.mkdir(parents=True, exist_ok=True)
    with (asset_root / ".code-setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _write_runtime_receipt(asset_root: Path, runtime_python: Path, py_ver: str) -> Path:
    import datetime as dt

    receipt_path = asset_root / "code_multibench_eval" / "runtime_install_receipt.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_ver = py_ver
    try:
        proc = subprocess.run([str(runtime_python), "--version"], capture_output=True, text=True, check=True)
        resolved_ver = (proc.stdout or proc.stderr).strip() or f"Python {py_ver}"
    except Exception:
        resolved_ver = f"Python {py_ver}"
    receipt = {
        "schema_version": 1,
        "delivery": "copied_snapshot",
        "agent_mount_mode": "read_only",
        "python_version": resolved_ver,
        "python_sha256": sha256_of(runtime_python),
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt_path


def bootstrap_vendor(spec: dict[str, Any], asset_root: Path) -> None:
    """Fetch pinned upstream vendor trees into asset_root."""
    runtime_py = asset_root / spec["runtime"]["relative_dir"] / "bin" / "python"
    if not runtime_py.exists():
        runtime_py = asset_root / spec["runtime"]["relative_dir"] / "bin" / "python3"

    for name, info in sorted(spec["vendor_sources"].items()):
        vdir = asset_root / info["relative_dir"]
        vdir.mkdir(parents=True, exist_ok=True)
        if "repo" in info:
            checkout_dir = vdir / vendor_payload(name)
            if checkout_dir.is_dir() and not (checkout_dir / ".git").exists():
                if any(checkout_dir.iterdir()):
                    raise SystemExit(
                        f"refusing to overwrite non-empty non-git vendor directory: {checkout_dir}"
                    )
                checkout_dir.rmdir()
            if not checkout_dir.is_dir():
                subprocess.run(["git", "clone", info["repo"], str(checkout_dir)], check=True)
            subprocess.run(["git", "-C", str(checkout_dir), "checkout", "--detach", info["commit"]], check=True)
        elif info.get("package") == "evalplus":
            vendor_pkg = vdir / "_vendor"
            if not (vendor_pkg / "evalplus" / "__init__.py").is_file():
                vendor_pkg.mkdir(parents=True, exist_ok=True)
                py = str(runtime_py) if runtime_py.exists() else sys.executable
                subprocess.run(
                    [
                        py,
                        "-m",
                        "pip",
                        "install",
                        "--no-cache-dir",
                        "--no-deps",
                        "--target",
                        str(vendor_pkg),
                        f"evalplus=={info['version']}",
                    ],
                    check=True,
                )
    print(f"Bootstrapped Code v6 vendor scorers under {asset_root / 'code_multibench_eval/vendor'}")


def build_runtime(
    spec: dict[str, Any],
    asset_root: Path,
    *,
    method: str = "auto",
    python_bin: str | None = None,
) -> None:
    runtime = spec["runtime"]
    py_ver = runtime["python_version"]
    target_env = asset_root / runtime["relative_dir"]
    req_file = PROFILE_DIR / runtime["requirements_file"]
    if not req_file.is_file():
        raise SystemExit(f"missing pinned requirements file: {req_file}")

    target_env.parent.mkdir(parents=True, exist_ok=True)
    conda = shutil.which("conda")
    use_conda = method == "conda" or (method == "auto" and conda is not None)
    if use_conda:
        if conda is None:
            raise SystemExit("conda was requested but is not on PATH")
        if not (target_env / "bin" / "python3").exists():
            subprocess.run(
                [conda, "create", "-y", "-p", str(target_env), f"python={py_ver}", "pip"],
                check=True,
            )
    else:
        py = python_bin or shutil.which("python3.10") or sys.executable
        if not (target_env / "bin" / "python3").exists():
            subprocess.run([py, "-m", "venv", "--copies", str(target_env)], check=True)

    env_python = target_env / "bin" / "python3"
    subprocess.run(
        [str(env_python), "-m", "pip", "install", "--no-cache-dir", "-r", str(req_file)],
        check=True,
    )
    runtime_python = target_env / "bin" / "python"
    if not runtime_python.exists() and env_python.exists():
        shutil.copy2(env_python, runtime_python)
    _write_runtime_receipt(asset_root, runtime_python if runtime_python.exists() else env_python, py_ver)
    print(f"Built Code v6 runtime at {target_env}")


def _download_file(url: str, destination: Path, token: str | None) -> None:
    headers = {"User-Agent": "posttrainbench-pro/setup-code-assets"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=300) as response, partial.open("wb") as handle:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                handle.write(chunk)
    except urllib.error.HTTPError as exc:
        partial.unlink(missing_ok=True)
        if exc.code in (401, 403):
            raise SystemExit(f"{url}: HTTP {exc.code}; set HF_TOKEN for private repo access") from exc
        raise SystemExit(f"{url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"{url}: {exc.reason}") from exc
    partial.replace(destination)


def fetch_inputs(
    spec: dict[str, Any],
    asset_root: Path,
    *,
    repo: str | None,
    remote_prefix: str = "code",
    token: str | None = None,
    force: bool = False,
) -> None:
    inputs_root = resolve_code_inputs_dir(asset_root)
    inputs_root.mkdir(parents=True, exist_ok=True)
    manifest_files: list[dict[str, Any]] = []

    for item in spec["inputs"]:
        rel = item["path"]
        expected_sha = item["sha256"]
        expected_bytes = int(item["bytes"])
        target = inputs_root / rel
        if target.is_file() and not force:
            actual_sha = sha256_of(target)
            if actual_sha == expected_sha:
                print(f"ok       {rel}")
                manifest_files.append(
                    {"destination": rel, "sha256": expected_sha, "size": expected_bytes}
                )
                continue
        if not repo:
            raise SystemExit(
                f"missing or mismatched input {target}; pass --repo <owner>/<dataset-repo> to download"
            )
        prefix = remote_prefix.strip("/")
        remote_path = f"{prefix}/{rel}" if prefix else rel
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{remote_path}"
        print(f"fetch    {rel}")
        _download_file(url, target, token)
        actual_sha = sha256_of(target)
        if actual_sha != expected_sha:
            target.unlink(missing_ok=True)
            raise SystemExit(
                f"sha256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}"
            )
        manifest_files.append(
            {"destination": rel, "sha256": expected_sha, "size": expected_bytes}
        )

    manifest_path = inputs_root / "input_manifest.json"
    # Already published inputs may be mounted read-only.
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            old = None
        if isinstance(old, dict) and old.get("verified") is True and old.get("files") == manifest_files:
            return
    temporary = manifest_path.with_suffix(".json.part")
    temporary.write_text(
        json.dumps(
            {"schema_version": 1, "verified": True, "files": manifest_files},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(manifest_path)
    print(f"Verified {len(manifest_files)} Code v6 input files and wrote {manifest_path}")


def check_assets(
    spec: dict[str, Any],
    asset_root: Path,
    *,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    issues: list[str] = []
    if not asset_root.is_dir():
        issues.append(f"asset directory does not exist: {asset_root}")
        return {"ok": False, "asset_root": str(asset_root), "issues": issues}

    for rel in spec["required_files"]:
        path = required_file(asset_root, rel)
        if not path.is_file():
            issues.append(f"missing required file: {path}")

    issues.extend(check_runtime_ready(spec, asset_root))

    for name, info in sorted(spec["vendor_sources"].items()):
        issues.extend(check_vendor_ready(name, info, asset_root))

    inputs_root = resolve_code_inputs_dir(asset_root)
    for item in spec["inputs"]:
        rel = item["path"]
        target = inputs_root / rel
        if not target.is_file():
            issues.append(f"missing input file: {target}")
            continue
        actual_size = target.stat().st_size
        if actual_size != int(item["bytes"]):
            issues.append(
                f"size mismatch for {rel}: expected {item['bytes']}, got {actual_size}"
            )
            continue
        if verify_hashes:
            actual_sha = sha256_of(target)
            if actual_sha != item["sha256"]:
                issues.append(
                    f"sha256 mismatch for {rel}: expected {item['sha256']}, got {actual_sha}"
                )

    return {"ok": not issues, "asset_root": str(asset_root), "issues": issues}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument(
        "--asset-source",
        type=Path,
        default=None,
        help="Target Code v6 asset directory (default: $POSTTRAIN_CODE_ASSETS or repo default)",
    )
    parser.add_argument("--print-plan", action="store_true", help="Print blank-server setup steps")
    parser.add_argument("--build-runtime", action="store_true", help="Create runtime/py310 from requirements-py310.txt")
    parser.add_argument("--bootstrap-vendor", action="store_true", help="Seed shipped scorers and fetch pinned upstream vendor repos")
    parser.add_argument("--runtime-method", choices=("auto", "conda", "venv"), default="auto")
    parser.add_argument("--python", default=None, help="Python 3.10 binary for --runtime-method venv")
    parser.add_argument("--fetch-inputs", action="store_true", help="Download and verify the 10 Code v6 input files")
    parser.add_argument("--repo", default=os.environ.get("POSTTRAIN_CODE_DATASET_REPO"), help="HF dataset repo for --fetch-inputs")
    parser.add_argument("--remote-prefix", default="code")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--force", action="store_true", help="Re-download existing input files")
    parser.add_argument("--check", action="store_true", help="Audit an existing Code v6 asset directory")
    parser.add_argument("--quick", action="store_true", help="With --check, verify sizes and paths without hashing large files")
    parser.add_argument("--json", action="store_true", help="Emit JSON for --check")
    args = parser.parse_args(argv)

    spec = load_spec(args.spec)
    asset_root = args.asset_source.expanduser().resolve() if args.asset_source else default_asset_root(spec)

    if not any((args.print_plan, args.build_runtime, args.bootstrap_vendor, args.fetch_inputs, args.check)):
        print_plan(spec, asset_root)
        return 0

    if args.print_plan:
        print_plan(spec, asset_root)
    if args.build_runtime or args.bootstrap_vendor or args.fetch_inputs:
        with setup_lock(asset_root):
            if args.build_runtime:
                build_runtime(spec, asset_root, method=args.runtime_method, python_bin=args.python)
            if args.bootstrap_vendor:
                bootstrap_vendor(spec, asset_root)
            if args.fetch_inputs:
                fetch_inputs(
                    spec,
                    asset_root,
                    repo=args.repo,
                    remote_prefix=args.remote_prefix,
                    token=args.token,
                    force=args.force,
                )
    if args.check:
        report = check_assets(spec, asset_root, verify_hashes=not args.quick)
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        elif report["ok"]:
            print(f"OK: Code v6 assets verified at {asset_root}")
        else:
            print(f"FAIL: Code v6 assets incomplete at {asset_root}:", file=sys.stderr)
            for issue in report["issues"]:
                print(f"  - {issue}", file=sys.stderr)
        return 0 if report["ok"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
