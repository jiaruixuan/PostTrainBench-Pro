#!/usr/bin/env python3
"""Fetch the benchmark inputs this harness expects, from theirs and ours.

The harness carries logic, not bytes: a task profile verifies every benchmark
file by sha256 before it stages anything, so the bytes can live in object
storage instead of in git.  `datasets/manifest.json` says what is needed and
where it goes; this tool puts it there.

Two kinds of entry appear in a manifest:

* ``source: "public"`` or ``"private"`` -- curated bundles in the Hugging Face
  repository named by ``repo``. Only private bundles require a read token.
* ``source: "upstream"`` -- a third-party benchmark, pinned by repository and
  revision.  Those keep their own licence; this tool only downloads them.

Usage::

    export HF_TOKEN=hf_...                      # only for private bundles
    python3 tools/fetch_datasets.py --dest ..   # beside this checkout
    python3 tools/fetch_datasets.py --bundle math --check

Exit codes: 0 ok, 2 usage or verification failure, 3 missing token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "datasets/manifest.json"
# Task profiles resolve benchmark inputs as <repo>/../datasets/..., so the
# default destination is the checkout's parent.
DEFAULT_DEST = REPO_ROOT.parent
CHUNK = 1 << 20


@dataclass(frozen=True)
class RemoteFile:
    path: str
    bytes: int
    sha256: str


def load_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise SystemExit(f"{path}: unsupported manifest schema_version")
    return payload


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, token: str | None) -> None:
    headers = {"User-Agent": "PostTrainBench-Pro/fetch-datasets"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
            for chunk in iter(lambda: response.read(CHUNK), b""):
                handle.write(chunk)
    except urllib.error.HTTPError as exc:
        partial.unlink(missing_ok=True)
        if exc.code in (401, 403):
            raise SystemExit(
                f"{url}: HTTP {exc.code}. Check dataset visibility and access permissions."
            ) from exc
        raise SystemExit(f"{url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        partial.unlink(missing_ok=True)
        raise SystemExit(
            f"{url}: {exc.reason}. If this machine has no direct egress, set "
            "HTTPS_PROXY to the site proxy."
        ) from exc
    partial.replace(destination)


def dataset_url(repo: str, remote_path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{remote_path}"


def upstream_url(spec: dict, remote_path: str) -> str:
    if spec.get("kind") == "git":
        return spec["url"].rstrip("/") + "/raw/" + spec["revision"] + "/" + remote_path
    return dataset_url(spec["repo"], remote_path)


def plan(manifest: dict, bundle_names: list[str], dest: Path) -> list[tuple[dict, RemoteFile, Path]]:
    wanted = []
    known = {bundle["name"] for bundle in manifest["bundles"]}
    unknown = sorted(set(bundle_names) - known)
    if unknown:
        raise SystemExit(f"unknown bundle(s): {', '.join(unknown)}; known: {', '.join(sorted(known))}")
    for bundle in manifest["bundles"]:
        if bundle_names and bundle["name"] not in bundle_names:
            continue
        source = bundle.get("source", "private")
        if source not in {"public", "private", "upstream"}:
            raise SystemExit(f"unknown dataset source: {source}")
        for entry in bundle["files"]:
            remote = RemoteFile(entry["path"], int(entry["bytes"]), entry["sha256"])
            wanted.append(({"bundle": bundle, "source": source}, remote, dest / bundle["dest"] / remote.path))
    return wanted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST,
                        help="asset root; bundle.dest is appended (default: this checkout's parent)")
    parser.add_argument("--bundle", action="append", default=[],
                        help="fetch only this bundle (repeatable)")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"),
                        help="Hugging Face token (default: $HF_TOKEN)")
    parser.add_argument("--force", action="store_true", help="re-download files that already verify")
    parser.add_argument("--check", action="store_true", help="verify only; never write")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    destination_root = args.dest.resolve()
    items = plan(manifest, args.bundle, destination_root)

    fetched = verified = 0
    for context, remote, target in items:
        bundle = context["bundle"]
        needs_private = context["source"] == "private"
        if target.exists() and not args.force:
            if sha256_of(target) == remote.sha256:
                verified += 1
                print(f"ok       {target.relative_to(destination_root)}")
                continue
            if args.check:
                print(f"mismatch {target.relative_to(destination_root)}", file=sys.stderr)
                return 2
        if args.check:
            print(f"missing  {target.relative_to(destination_root)}", file=sys.stderr)
            return 2
        if needs_private and not args.token:
            print(
                f"{bundle['name']}: bundle is private and no HF_TOKEN is set.\n"
                f"  create a read token at https://huggingface.co/settings/tokens\n"
                f"  then: export HF_TOKEN=hf_...",
                file=sys.stderr,
            )
            return 3
        if context["source"] == "upstream":
            url = upstream_url(bundle["upstream"], remote.path)
        else:
            url = dataset_url(manifest["repo"], f"{bundle['name']}/{remote.path}")
        print(f"fetching {target.relative_to(destination_root)} ({remote.bytes/1e6:.1f} MB)")
        download(url, target, args.token if needs_private else None)
        actual = sha256_of(target)
        if actual != remote.sha256:
            target.unlink(missing_ok=True)
            print(f"{target}: sha256 {actual} != {remote.sha256}", file=sys.stderr)
            return 2
        fetched += 1

    print(f"\n{verified} already present, {fetched} fetched, {len(items)} in the manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
