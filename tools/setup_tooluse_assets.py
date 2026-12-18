#!/usr/bin/env python3
"""Bootstrap and verify Tool-use (BFCL + Tau) external assets on a blank server.

Standard library only. Supports:
* ``--print-plan``: print zero-prior setup steps for a blank server;
* ``--fetch-encoder``: download ``sentence-transformers/all-MiniLM-L6-v2``
  (required offline by BFCL v4 ``memory_vector``) into ``cache/models/all-MiniLM-L6-v2``;
* ``--check``: audit ``POSTTRAIN_TOOL_ASSETS`` and host Tau API configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENCODER_REPO = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
ENCODER_PINNED_SHA256 = {
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
ENCODER_FILES = (
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "model.safetensors",
    "1_Pooling/config.json",
)
CHUNK = 1 << 20


def default_asset_root() -> Path:
    env_val = os.environ.get("POSTTRAIN_TOOL_ASSETS", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return (REPO_ROOT / "system" / "task_assets" / "tooluse_bfcl_tau_v1").resolve()


def _download(url: str, destination: Path, token: str | None = None) -> None:
    headers = {"User-Agent": "posttrainbench-pro/setup-tooluse-assets"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, partial.open("wb") as handle:
            for chunk in iter(lambda: resp.read(CHUNK), b""):
                handle.write(chunk)
    except (urllib.error.HTTPError, urllib.error.URLError) as exc:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"failed to download {url}: {exc}") from exc
    partial.replace(destination)


def fetch_encoder(asset_root: Path, *, hf_endpoint: str = "https://huggingface.co", token: str | None = None, force: bool = False) -> Path:
    import hashlib

    dest_dir = asset_root / "cache" / "models" / "all-MiniLM-L6-v2"
    base = hf_endpoint.rstrip("/")
    for rel in ENCODER_FILES:
        target = dest_dir / rel
        if target.is_file() and target.stat().st_size > 0 and not force:
            print(f"ok       {rel}")
            continue
        url = f"{base}/{ENCODER_REPO}/resolve/{ENCODER_REVISION}/{rel}"
        print(f"fetch    {rel}")
        _download(url, target, token=token)
    for rel, expected_sha in ENCODER_PINNED_SHA256.items():
        actual_sha = hashlib.sha256((dest_dir / rel).read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise SystemExit(
                f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}"
            )
    manifest = {
        "repo_id": ENCODER_REPO,
        "revision": ENCODER_REVISION,
        "embedding_dimension": 384,
        "files": dict(ENCODER_PINNED_SHA256),
    }
    (dest_dir / ".posttrain-fixed-asset.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Ready: {dest_dir}")
    return dest_dir


def check_assets(asset_root: Path, *, require_tau_api: bool = False) -> dict:
    issues: list[str] = []
    if not asset_root.is_dir():
        issues.append(f"asset directory does not exist: {asset_root}")
    else:
        encoder_dir = asset_root / "cache" / "models" / "all-MiniLM-L6-v2"
        missing_files = [
            rel for rel in ENCODER_FILES if not (encoder_dir / rel).is_file()
        ]
        if missing_files:
            issues.append(
                f"missing BFCL memory_vector encoder file(s) at {encoder_dir}: "
                f"{', '.join(missing_files)} (run --fetch-encoder)"
            )
        if not (encoder_dir / ".posttrain-fixed-asset.json").is_file():
            issues.append(
                f"missing pinned encoder manifest {encoder_dir / '.posttrain-fixed-asset.json'} (run --fetch-encoder)"
            )
    if require_tau_api:
        base = (os.environ.get("TAU_EXTERNAL_API_BASE") or os.environ.get("OR_PROXY_BASE") or "").strip()
        key = (os.environ.get("TAU_EXTERNAL_API_KEY") or os.environ.get("OR_PROXY_KEY") or "").strip()
        if not base or not key:
            issues.append("missing TAU_EXTERNAL_API_BASE / TAU_EXTERNAL_API_KEY on host")
    return {"ok": not issues, "asset_root": str(asset_root), "issues": issues}


def print_plan(asset_root: Path) -> None:
    print("Tool-use (BFCL v4 + Tau-bench) Blank-Server Setup Plan")
    print(f"Target directory (--asset-source / $POSTTRAIN_TOOL_ASSETS): {asset_root}")
    print()
    print("1. Download offline BFCL memory_vector encoder (sentence-transformers/all-MiniLM-L6-v2, ~90 MB):")
    print(f"   python3 tools/setup_tooluse_assets.py --asset-source {asset_root} --fetch-encoder")
    print()
    print("2. Configure host-only external API credentials for Tau-bench User/Judge simulator:")
    print("   export TAU_EXTERNAL_API_BASE=https://<your-openai-compatible-endpoint>/v1")
    print("   export TAU_EXTERNAL_API_KEY=<your-api-key>")
    print()
    print("3. Verify assets and export POSTTRAIN_TOOL_ASSETS:")
    print(f"   python3 tools/setup_tooluse_assets.py --asset-source {asset_root} --check")
    print(f"   export POSTTRAIN_TOOL_ASSETS={asset_root}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--asset-source", type=Path, default=None)
    parser.add_argument("--print-plan", action="store_true")
    parser.add_argument("--fetch-encoder", action="store_true")
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--require-tau-api", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    asset_root = args.asset_source.expanduser().resolve() if args.asset_source else default_asset_root()
    if not any((args.print_plan, args.fetch_encoder, args.check)):
        print_plan(asset_root)
        return 0
    if args.print_plan:
        print_plan(asset_root)
    if args.fetch_encoder:
        fetch_encoder(asset_root, hf_endpoint=args.hf_endpoint, token=args.token, force=args.force)
    if args.check:
        report = check_assets(asset_root, require_tau_api=args.require_tau_api)
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        elif report["ok"]:
            print(f"OK: Tool-use assets verified at {asset_root}")
        else:
            print(f"FAIL: Tool-use assets incomplete at {asset_root}:", file=sys.stderr)
            for issue in report["issues"]:
                print(f"  - {issue}", file=sys.stderr)
        return 0 if report["ok"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
