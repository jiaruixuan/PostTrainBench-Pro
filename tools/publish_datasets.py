#!/usr/bin/env python3
"""Build `datasets/manifest.json` from local inputs, and optionally publish them.

The manifest is the contract between this repository and whoever runs it: it
names every benchmark file, its size and its sha256, so a profile can refuse to
stage bytes it did not expect (see `math_materialize.stage_benchmarks`).

Two steps, deliberately separate:

    # always: (re)write the manifest from what is on disk
    python3 tools/publish_datasets.py --source-root ../datasets

    # publish the curated bundles to a *private* dataset repository
    HF_TOKEN=hf_... python3 tools/publish_datasets.py \
        --source-root ../datasets --upload --repo <user>/posttrain-datasets

Uploading is opt-in and creates the repository as private unless `--public` is
given, because these inputs are curated for our runs and some upstream licences
do not allow redistribution.  The upload uses the Hub's HTTP API directly, so
this repository keeps its "standard library only" property.

Exit codes: 0 ok, 2 usage/verification failure, 3 missing token.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "datasets/manifest.json"
HUB = "https://huggingface.co"
API = HUB + "/api"
# Files at or above this size go through the LFS endpoint; the commit API takes
# the pointer text instead of the bytes.
LFS_THRESHOLD = 5 << 20

BUNDLES = {
    # bundle name -> (source directory under --source-root, destination relative to --dest, description)
    "math": (
        "math/data",
        "datasets/math/data",
        "Curated Math 5-bench inputs and leakage reference.",
    ),
    "math_baselines": (
        "math/baselines",
        "datasets/math/baselines",
        "Base references for 32k Math tasks: Qwen 32k, SmolLM3 and Granite 16k (baseline.json, trace/, protocol.json, summary.sha256).",
    ),
    "code": (
        "code/inputs",
        "datasets/code/inputs",
        "Code v6 benchmark input files (BigCodeBench, EvalPlus, CruxEval, LiveCodeBench).",
    ),
    "code_baselines": (
        "code/baselines",
        "datasets/code/baselines",
        "Operator-verified Code v6 base-model baselines and traces (qwen3_4b, smollm3, granite).",
    ),
    "tooluse_baselines": (
        "tooluse/baselines",
        "datasets/tooluse/baselines",
        "Operator-verified Tool-use (BFCL + Tau) base-model baselines and traces (qwen3_4b, smollm3, granite).",
    ),
    "tooluse": (
        "tooluse",
        "datasets/tooluse",
        "Tool-use offline reference assets and inputs.",
    ),
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(source_root: Path, name: str, relative: str) -> dict:
    directory = source_root / relative
    if not directory.is_dir():
        raise SystemExit(f"bundle {name}: {directory} is not a directory")
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        files.append(
            {
                "path": str(path.relative_to(directory)),
                "bytes": path.stat().st_size,
                "sha256": sha256_of(path),
            }
        )
    if not files:
        raise SystemExit(f"bundle {name}: {directory} is empty")
    return {
        "name": name,
        "source": "private",
        "dest": BUNDLES[name][1],
        "description": BUNDLES[name][2],
        "files": files,
    }


class HubError(Exception):
    pass


class Hub:
    def __init__(self, token: str) -> None:
        self.token = token

    def _request(self, url: str, *, payload: dict | None = None, raw: bytes | None = None,
                 content_type: str = "application/json", accept: str = "application/json",
                 method: str | None = None, auth: bool = True,
                 extra_headers: dict[str, str] | None = None) -> tuple[int, bytes]:
        body = raw if raw is not None else (json.dumps(payload).encode() if payload is not None else None)
        headers = {"Content-Type": content_type, "Accept": accept}
        if auth:
            headers["Authorization"] = f"Bearer {self.token}"
        if extra_headers:
            headers.update(extra_headers)
        request = urllib.request.Request(
            url, data=body, method=method or ("POST" if body is not None else "GET"),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except urllib.error.URLError as exc:
            raise HubError(f"{url}: {exc.reason} (set HTTPS_PROXY if this machine has no egress)") from exc

    def ensure_repo(self, repo: str, private: bool) -> None:
        status, body = self._request(f"{API}/datasets/{repo}")
        if status == 200:
            return
        if status != 404:
            raise HubError(f"GET {repo}: {status} {body[:200]!r}")
        status, body = self._request(
            f"{API}/repos/create",
            payload={"name": repo.split("/")[-1], "type": "dataset", "private": private},
        )
        if status not in (200, 201, 409):
            raise HubError(f"create {repo}: {status} {body[:300]!r}")

    def preupload(self, repo: str, remote_path: str, size: int, digest: str, sample: bytes) -> str:
        status, body = self._request(
            f"{API}/datasets/{repo}/preupload/main",
            payload={"files": [{"path": remote_path, "size": size, "sha256": digest,
                                "sample": base64.b64encode(sample).decode()}]},
        )
        if status != 200:
            raise HubError(f"preupload {remote_path}: {status} {body[:300]!r}")
        return json.loads(body)["files"][0]["uploadMode"]

    def commit(self, repo: str, entries: list[dict], summary: str) -> None:
        status, body = self._request(
            f"{API}/datasets/{repo}/commit/main", payload={"summary": summary, "files": entries}
        )
        if status != 200:
            raise HubError(f"commit {summary}: {status} {body[:300]!r}")

    def lfs_upload(self, repo: str, digest: str, payload: bytes) -> None:
        status, body = self._request(
            f"{HUB}/datasets/{repo}.git/info/lfs/objects/batch",
            payload={"operation": "upload", "transfers": ["basic"],
                     "objects": [{"oid": digest, "size": len(payload)}]},
            content_type="application/vnd.git-lfs+json",
            accept="application/vnd.git-lfs+json",
        )
        if status != 200:
            raise HubError(f"lfs batch {digest[:12]}: {status} {body[:300]!r}")
        action = (json.loads(body)["objects"][0].get("actions") or {}).get("upload")
        if action is None:  # already in the LFS store
            return
        status, text = self._request(action["href"], raw=payload, method="PUT",
                                     content_type="application/octet-stream",
                                     auth=False, extra_headers=action.get("header"))
        if status not in (200, 201):
            raise HubError(f"lfs put {digest[:12]}: {status} {text[:200]!r}")


def upload_bundle(hub: Hub, repo: str, source_root: Path, bundle: dict) -> int:
    uploaded = 0
    for entry in bundle["files"]:
        source = source_root / BUNDLES[bundle["name"]][0] / entry["path"]
        remote_path = f"{bundle['name']}/{entry['path']}"
        payload = source.read_bytes()
        digest = entry["sha256"]
        if len(payload) != entry["bytes"] or sha256_of(source) != digest:
            raise SystemExit(f"{source}: changed while publishing; re-run")
        mode = hub.preupload(repo, remote_path, len(payload), digest, payload[:512])
        if mode == "lfs":
            hub.lfs_upload(repo, digest, payload)
            pointer = (f"version https://git-lfs.github.com/spec/v1\n"
                       f"oid sha256:{digest}\nsize {len(payload)}\n")
            hub.commit(repo, [{"path": remote_path, "content": pointer, "encoding": "utf-8"}],
                       f"add {remote_path}")
        else:
            hub.commit(repo, [{"path": remote_path,
                               "content": base64.b64encode(payload).decode(),
                               "encoding": "base64"}], f"add {remote_path}")
        uploaded += 1
        print(f"uploaded {remote_path} ({len(payload)/1e6:.2f} MB, {mode})", flush=True)
    hub.commit(repo, [{"path": "manifest.json",
                       "content": json.dumps(bundle, indent=2, sort_keys=True) + "\n",
                       "encoding": "utf-8"}], "manifest for " + bundle["name"])
    return uploaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source-root", type=Path, default=REPO_ROOT.parent / "datasets",
                        help="directory holding the curated inputs (default: ../datasets)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--bundle", action="append", default=[], choices=sorted(BUNDLES))
    parser.add_argument("--repo", default=os.environ.get("POSTTRAIN_DATASET_REPO", ""),
                        help="Hugging Face dataset repository, e.g. <user>/posttrain-datasets")
    parser.add_argument("--upload", action="store_true", help="publish to the Hub (default: manifest only)")
    parser.add_argument("--public", action="store_true", help="mark bundles public and create new repositories as public; does not change existing visibility")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args(argv)

    if args.bundle:
        names = args.bundle
    else:
        names = [name for name in sorted(BUNDLES) if (args.source_root / BUNDLES[name][0]).is_dir()]
        skipped = [name for name in sorted(BUNDLES) if name not in names]
        if not names:
            raise SystemExit(
                f"no known bundle directories found under {args.source_root} "
                f"(expected at least one of: {', '.join(sorted(BUNDLES))})"
            )
        if skipped:
            print(f"skipping absent optional bundle(s): {', '.join(skipped)}", file=sys.stderr)
    bundles = [collect(args.source_root, name, BUNDLES[name][0]) for name in names]
    if args.public:
        for bundle in bundles:
            bundle["source"] = "public"
    manifest = {
        "schema_version": 1,
        "generated_by": "tools/publish_datasets.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo": args.repo or "<set --repo or POSTTRAIN_DATASET_REPO>",
        "private": not args.public,
        "bundles": bundles,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    total = sum(entry["bytes"] for bundle in bundles for entry in bundle["files"])
    print(f"wrote {args.manifest} ({len(bundles)} bundle(s), {total/1e6:.1f} MB)")

    if not args.upload:
        print("not uploading (pass --upload to publish)")
        return 0
    if not args.repo:
        raise SystemExit("--repo is required to upload, e.g. --repo <user>/posttrain-datasets")
    if not args.token:
        print("HF_TOKEN is not set; create a write token at "
              "https://huggingface.co/settings/tokens", file=sys.stderr)
        return 3
    hub = Hub(args.token)
    hub.ensure_repo(args.repo, private=not args.public)
    uploaded = 0
    for bundle in bundles:
        uploaded += upload_bundle(hub, args.repo, args.source_root, bundle)
    print(f"published {uploaded} file(s) to https://huggingface.co/datasets/{args.repo}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except HubError as error:
        print(f"hugging face: {error}", file=sys.stderr)
        sys.exit(2)
